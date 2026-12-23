#!/usr/bin/env python3
"""Makes the other engines' published ONNX graphs faster without changing their sound.

  python fast_engines.py paradee|kitten IN.onnx OUT.onnx
  python fast_engines.py upsample IN.onnx OUT.onnx     (experiment: any HiFi-GAN)

paradee: its head is tiny-voca's kind (600-point transforms as convolutions -> folded, see
  fast_tinyvoca.py), and its voiced source adds up to 64 sines per sample, all of one phase and
  one strength: sum of sin(k t), k = 1..K, is sin((K+1)t/2) sin(K t/2) / sin(t/2).
kitten: each AdaIN + snake step is a dozen passes over the whole signal. Its scales and shifts
  merge into one, the snake reads it in its own units (u + sin(u)^2, u = a x), and the closing
  1/a goes into the next convolution's weights. The nine noise channels are only ever mixed into
  one, and a weighted sum of independent normal noise is one normal noise of the summed variance.
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

import fast_tinyvoca as ft


def cut(g, out_name, nodes):
    """nodes take over the output ``out_name``."""
    g.replace(g.by_out[out_name], nodes)


def only(g, name, kind):
    u = g.users.get(name, [])
    return u[0] if len(u) == 1 and u[0].op_type == kind else None


def scalar(g, name):
    v = g.value(name)
    return float(v.reshape(-1)[0]) if v is not None and v.size == 1 else None


# --- Paradee -----------------------------------------------------------------------------------

def sines(g):
    """ReduceSum(Sin(2 pi k * phase) * (k f0 < limit) * voiced) over k."""
    done = 0
    for n in list(g.g.node):
        if n.op_type != "ReduceSum":
            continue
        m = g.by_out.get(n.input[0])
        if m is None or m.op_type != "Mul" or g.by_out[m.input[0]].op_type != "Sin":
            continue
        arg = g.by_out[g.by_out[m.input[0]].input[0]]                       # 2 pi k * phase
        k2pi = g.value(arg.input[0])
        phase = g.by_out[arg.input[1]].input[0]                             # Unsqueeze(phase)
        gate = g.by_out[m.input[1]]                                         # Cast(k f0 < limit) * voiced
        less, voiced = g.by_out[g.by_out[gate.input[0]].input[0]], g.by_out[gate.input[1]].input[0]
        freq, limit = g.by_out[less.input[0]], less.input[1]
        up = g.by_out[g.by_out[freq.input[0]].input[0]]                     # Gather(f0 per frame, frame of sample)
        k = g.value(freq.input[1]).reshape(-1)
        assert less.op_type == "Less" and up.op_type == "Gather" and ft.attr(up, "axis") == 1
        # the published file keeps 2 pi k as rounded by fp16 (6.28125): the tones are meant to be exact
        assert np.allclose(k, np.arange(1, len(k) + 1)) and np.allclose(k2pi.reshape(-1), 2 * np.pi * k, rtol=2e-3)
        out = []
        c = g.const
        op = lambda kind, *i, **a: g.op(out, kind, list(i), **a)
        f = op("Mul", op("Unsqueeze", up.input[0], c(ft.ints(1), np.int64)), c(k.reshape(1, -1, 1)))
        count = op("ReduceSum", op("Cast", op("Less", f, limit), to=1), c(ft.ints(1), np.int64), keepdims=0)
        K = op("Mul", op("Gather", count, up.input[1], axis=1), voiced)
        q = op("Sub", phase, op("Floor", op("Add", phase, c(.5))))          # -1/2..1/2: exact where the quotient is 0/0
        h = op("Mul", q, c(np.pi))
        top = op("Mul", op("Sin", op("Mul", h, op("Add", K, c(1.)))), op("Sin", op("Mul", h, K)))
        zero = op("Cast", op("Equal", q, c(0.)), to=1)
        op("Div", top, op("Add", op("Sin", h), zero))
        g.replace(n, out)
        done += 1
    return done


def paradee(g):
    ft.SIZES.add(600)
    g.kernel_error = lambda name: 1e-3  # its kernels went through fp16
    g.windows = {600: .5 - .5 * np.cos(2 * np.pi * np.arange(600) / 600)}
    s = sines(g)
    # the kernels are worked out when the model loads: get them as numbers, to check and replace them
    import onnxruntime as ort
    names = sorted({n.input[1] for n in g.g.node if n.op_type in ("Conv", "ConvTranspose")
                    and g.by_out.get(n.input[1]) is not None and "_gen_" in "".join(g.by_out[n.input[1]].input)})
    probe = onnx.ModelProto()
    probe.CopyFrom(g.m)
    probe.graph.output.extend(onnx.ValueInfoProto(name=x) for x in names)
    values = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        names, next(ft.feeds(g.m, (7,), 60)))
    values, plain = {n: v for n, v in zip(names, values) if v.shape[2] == 600}, g.value
    g.value = lambda name: values[name] if name in values else plain(name)
    return f"{s} sine bank, {ft.fourier(g, 60)} transforms"


# --- Kitten ------------------------------------------------------------------------------------

def adain(g):
    norms = snakes = 0
    for d in [n for n in g.g.node if n.op_type == "Div"]:
        sub, root = g.by_out.get(d.input[0]), g.by_out.get(d.input[1])
        if sub is None or root is None or sub.op_type != "Sub" or root.op_type != "Sqrt":
            continue
        eps = g.by_out[root.input[0]]
        var = g.by_out[eps.input[0]]
        square = g.by_out[var.input[0]]
        assert (eps.op_type, var.op_type, square.op_type) == ("Add", "ReduceMean", "Pow") and scalar(g, square.input[1]) == 2
        m1 = only(g, d.output[0], "Mul")
        a1 = only(g, m1.output[0], "Add") if m1 is not None else None
        if a1 is None or g.value(m1.input[1]) is None:
            continue  # the prosody part's norms: short signals, other layouts
        m2 = only(g, a1.output[0], "Mul")
        a2 = only(g, m2.output[0], "Add")
        w, b = g.value(m1.input[1]), g.value(a1.input[1])
        gain, shift = m2.input[0], a2.input[1]
        assert w is not None and b is not None and m2.input[1] == a1.output[0]
        out = []
        op = lambda kind, *i, **a: g.op(out, kind, list(i), **a)
        dev = op("Sub", *sub.input)
        std = op("Sqrt", op("Add", op("ReduceMean", op("Mul", dev, dev), axes=[-1], keepdims=1), eps.input[1]))
        # snake: x + sin(a x)^2 / a
        users = g.users[a2.output[0]]
        times = next((u for u in users if u.op_type == "Mul" and g.value(u.input[0]) is not None), None)
        end = next((u for u in users if u.op_type == "Add"), None)
        conv = only(g, end.output[0], "Conv") if end is not None else None
        if len(users) == 2 and times is not None and conv is not None and ft.attr(conv, "group", 1) == 1:
            sin = only(g, times.output[0], "Sin")
            p = only(g, sin.output[0], "Pow")
            over = only(g, p.output[0], "Mul")
            assert scalar(g, p.input[1]) == 2 and over.output[0] == end.input[1]
            inv = g.by_out[over.input[0]]
            assert inv.op_type == "Reciprocal" and inv.input[0] == times.input[0]
            a = g.value(times.input[0])
            scale = op("Div", op("Mul", gain, g.const(w * a)), std)
            u = op("Add", op("Mul", dev, scale), op("Add", op("Mul", gain, g.const(b * a)), op("Mul", shift, g.const(a))))
            s = op("Sin", u)
            y = op("Add", u, op("Mul", s, s))
            g.replace(end, out)
            weight = []
            g.op(weight, "Mul", [conv.input[1], g.const(1 / a)])            # [out, in, taps] * [1, in, 1]
            at = next(i for i, n in enumerate(g.g.node) if n is conv or n.output[:] == conv.output[:])
            g.g.node.insert(at, weight[0])
            g.g.node[at + 1].input[1] = weight[0].output[0]
            snakes += 1
        else:
            scale = op("Div", op("Mul", gain, g.const(w)), std)
            op("Add", op("Mul", dev, scale), op("Add", op("Mul", gain, g.const(b)), shift))
            g.replace(a2, out)
            norms += 1
        ft.prune(g)
        g.index()
    return norms, snakes


def noise(g):
    """MatMul(sines * voiced + level * noise, w), the noise independent in every channel."""
    for n in [n for n in g.g.node if n.op_type == "RandomNormalLike"]:
        lev = only(g, n.output[0], "Mul")
        mix = only(g, lev.output[0], "Add") if lev is not None else None
        mat = only(g, mix.output[0], "MatMul") if mix is not None else None
        if mat is None or g.value(mat.input[1]) is None or g.value(mat.input[1]).shape[1] != 1:
            continue
        w = g.value(mat.input[1]).astype(np.float64)
        voiced = g.by_out[mix.input[0]]
        tone = g.by_out[voiced.input[0]]
        assert voiced.op_type == tone.op_type == "Mul" and mix.input[1] == lev.output[0]
        out = []
        op = lambda kind, *i, **a: g.op(out, kind, list(i), **a)
        a = op("Mul", op("MatMul", tone.input[0], g.const(w * scalar(g, tone.input[1]))), voiced.input[1])
        level = lev.input[0]
        r = op("RandomNormalLike", level, dtype=1, mean=ft.attr(n, "mean", 0.0),
               scale=ft.attr(n, "scale", 1.0) * float(np.sqrt((w ** 2).sum())))
        op("Add", a, op("Mul", level, r))
        g.replace(mat, out)
        ft.prune(g)
        g.index()
        return 1
    return 0


def kitten(g):
    n, s = adain(g)
    return f"{n} norms, {s} norm + snake steps, {noise(g)} noise mix"


# --- upsampling --------------------------------------------------------------------------------

def upsample(g):
    """ConvTranspose -> Conv making all of a frame's samples at once, laid out in order."""
    done = 0
    for n in [n for n in g.g.node if n.op_type == "ConvTranspose"]:
        w = g.value(n.input[1])
        dq = g.by_out.get(n.input[1])
        if w is None and dq is not None and dq.op_type == "DequantizeLinear":
            q, s = g.value(dq.input[0]).astype(np.float32), g.value(dq.input[1])
            z = g.value(dq.input[2]).astype(np.float32) if len(dq.input) > 2 else np.zeros_like(s)
            sh = [1] * q.ndim
            if s.ndim:
                sh[ft.attr(dq, "axis", 1)] = -1
            w = (q - z.reshape(sh)) * s.reshape(sh)
        st, pads = ft.attr(n, "strides")[0], list(ft.attr(n, "pads", [0, 0]))
        if w is None or ft.attr(n, "group", 1) != 1 or w.shape[2] % st or w.shape[1] == 1 or ft.attr(n, "output_padding", [0])[0]:
            continue
        cin, cout, k = w.shape
        taps = k // st
        # sample st*f + j of the untrimmed output = sum over m of x[f - m] w[m*st + j]
        v = w.reshape(cin, cout, taps, st)[:, :, ::-1].transpose(1, 3, 0, 2).reshape(cout * st, cin, taps)
        out = []
        op = lambda kind, *i, **a: g.op(out, kind, list(i), **a)
        y = op("Conv", n.input[0], g.const(v), kernel_shape=[taps], pads=[taps - 1] * 2, strides=[1], dilations=[1], group=1)
        y = op("Reshape", y, g.const(ft.ints(1, cout, st, -1), np.int64))
        y = op("Transpose", y, perm=[0, 1, 3, 2])
        y = op("Reshape", y, g.const(ft.ints(1, cout, -1), np.int64))
        if len(n.input) > 2:
            y = op("Add", y, g.const(g.value(n.input[2]).reshape(1, -1, 1)))
        op("Slice", y, g.const(ft.ints(pads[0]), np.int64), g.const(ft.ints(-pads[1] or np.iinfo(np.int64).max), np.int64),
           g.const(ft.ints(2), np.int64))
        g.replace(n, out)
        done += 1
    return f"{done} upsampling steps"


def main(kind, src, dst):
    m = onnx.load(src)
    g = ft.Graph(m)
    before = len(m.graph.node)
    what = {"paradee": paradee, "kitten": kitten, "upsample": upsample}[kind](g)
    ft.prune(g)
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print(f"{what}; {before} -> {len(m.graph.node)} nodes")


if __name__ == "__main__":
    main(*sys.argv[1:])
