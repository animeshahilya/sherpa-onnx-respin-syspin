#!/usr/bin/env python3
"""Smaller files for tiny-voca models, on top of build_small.quantize and fast_tinyvoca.fast.

  python small_tinyvoca.py IN.onnx OUT.onnx

1. Tables that are another one turned over or times a number (the way back of a Fourier transform, the second head's)
   are written as that: the runtime works them out while it loads, so neither sound nor speed changes. 0.3-2 MB.
2. Weights kept once per voice in one tensor (voice first, as in joserui's Portuguese model) get INT8 like the rest,
   one scale per voice and output channel.
"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

import build_small

SAME = 1e-6  # of the largest value: the last bit of a float


def share_tables(model, least=16384):
    g = model.graph
    kept, nodes = [], []
    tables = [t for t in g.initializer if t.data_type == TensorProto.FLOAT and len(t.dims) == 2
              and np.prod(t.dims) * 4 >= least]
    for t in sorted(tables, key=lambda t: -np.prod(t.dims)):
        a = numpy_helper.to_array(t)
        for name, b in kept:
            for turned in (False, True):
                c = b.T if turned else b
                if c.shape != a.shape:
                    continue
                times = np.float32(2.0 ** np.rint(np.log2(max(np.vdot(a, c) / np.vdot(c, c), 1e-9))))
                if np.abs(a - times * c).max() > SAME * np.abs(a).max():
                    continue
                x = name
                if turned:
                    nodes.append(helper.make_node("Transpose", [x], [t.name + "/turned" if times != 1 else t.name],
                                                  perm=[1, 0], name=t.name + "/turn"))
                    x = t.name + "/turned"
                if times != 1:
                    g.initializer.append(numpy_helper.from_array(times, t.name + "/times"))
                    nodes.append(helper.make_node("Mul", [x, t.name + "/times"], [t.name], name=t.name + "/scale"))
                elif not turned:
                    nodes.append(helper.make_node("Identity", [x], [t.name], name=t.name + "/same"))
                g.initializer.remove(t)
                break
            else:
                continue
            break
        else:
            kept.append((t.name, a))
    old = list(g.node)
    del g.node[:]
    g.node.extend(nodes + old)
    return len(nodes)


def quantize_per_voice(model, least=65536):
    """Constant (fp16, widened, or float) -> Gather by voice: [voices, outputs, ...]."""
    g = model.graph
    users = {}
    for n in g.node:
        for i in n.input:
            users.setdefault(i, []).append(n)
    done = 0
    for n in list(g.node):
        if n.op_type != "Constant" or n.attribute[0].name != "value":
            continue
        a, use = numpy_helper.to_array(n.attribute[0].t), users.get(n.output[0], [])
        cast = use[0] if len(use) == 1 and use[0].op_type == "Cast" else None
        out = cast.output[0] if cast else n.output[0]
        if a.dtype not in (np.float16, np.float32) or a.ndim < 3 or a.size < least or not all(
                u.op_type == "Gather" and u.input[0] == out for u in users.get(out, [None])):
            continue
        a = a.astype(np.float32)
        rows = a.reshape(a.shape[0] * a.shape[1], -1)
        clip = build_small._best_clip(rows, np.abs(rows).max(axis=1))
        scale = np.where(clip > 0, clip / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.rint(rows / scale[:, None]), -127, 127).astype(np.int8)
        g.initializer.extend([numpy_helper.from_array(q, out + "_q"), numpy_helper.from_array(scale, out + "_s"),
                              numpy_helper.from_array(np.zeros(scale.shape, np.int8), out + "_z"),
                              numpy_helper.from_array(np.array(a.shape, np.int64), out + "_shape")])
        at = list(g.node).index(n)
        g.node.remove(n)
        if cast:
            g.node.remove(cast)
        g.node.insert(at, helper.make_node("Reshape", [out + "_rows", out + "_shape"], [out], name=out + "_voices"))
        g.node.insert(at, helper.make_node("DequantizeLinear", [out + "_q", out + "_s", out + "_z"], [out + "_rows"], axis=0,
                                           name=out + "_dq"))
        done += 1
    return done


def small(src, dst):
    m = onnx.load(src)
    voices, tables = quantize_per_voice(m), share_tables(m)
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    return voices, tables


if __name__ == "__main__":
    print(*small(*sys.argv[1:3]))
