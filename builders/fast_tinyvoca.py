#!/usr/bin/env python3
"""Makes a published tiny-voca ONNX graph faster without changing its sound.

  python fast_tinyvoca.py IN.onnx OUT.onnx

Works on the graph, so forks with their own excitation keep it (Spanish and French mixed
excitation, the Russian one's extras, joserui's wave heads). Three rewrites, all the same maths:

1. The source-filter head's short-time Fourier transforms are convolutions with whole DFT
   matrices (N/2+1 kernels of N samples, twice, and back). Folding the frames in half, FOLDS
   times, splits off the odd bins and leaves a transform half as long. A full fast transform
   has fewer multiplications still, but on a phone its reshuffling cost more than it saved.
   The windows are read from the kernels and every kernel is checked against them.
2. Masks that are all true whatever the input (one utterance has no padding), found by which
   tensors depend on shapes only and are all ones, all zeros or all true at two lengths; with
   them goes the NaN guard after each Softmax, which only an all-masked row could trip.
3. Each frame's token, by comparing every frame with every token end -> a running count.
"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

SIZES = {128, 256, 512, 1024, 2048}
FOLDS = int(os.environ.get("FOLDS", 2))


class Graph:
    def __init__(self, model):
        self.m, self.g, self.n, self.consts = model, model.graph, 0, {}
        self.index()

    def index(self):
        self.by_out = {o: n for n in self.g.node for o in n.output}
        self.users = {}
        for n in self.g.node:
            for i in n.input:
                self.users.setdefault(i, []).append(n)
        self.init = {t.name: t for t in self.g.initializer}

    def value(self, name):
        if name in self.init:
            return numpy_helper.to_array(self.init[name])
        n = self.by_out.get(name)
        if n is not None and n.op_type == "Constant":
            return numpy_helper.to_array(n.attribute[0].t)
        if n is not None and n.op_type == "Identity":
            return self.value(n.input[0])
        if n is not None and n.op_type == "Cast":  # weights stored as fp16
            v = self.value(n.input[0])
            return None if v is None else v.astype(helper.tensor_dtype_to_np_dtype(attr(n, "to")))
        return None

    def kernel_error(self, name):
        """How far a stored DFT kernel may be from the exact one."""
        n = self.by_out.get(name)
        return 1e-3 if n is not None and n.op_type == "Cast" else 1e-5

    def const(self, a, dtype=np.float32):
        a = np.asarray(a, dtype)
        key = (a.dtype.str, a.shape, a.tobytes())
        if key not in self.consts:  # the same tables serve every transform
            self.n += 1
            self.consts[key] = numpy_helper.from_array(a, f"fast/c{self.n}")
        t = self.consts[key]
        if t.name not in self.init:
            self.g.initializer.append(t)
            self.init[t.name] = t
        return t.name

    def op(self, out, kind, inputs, **attrs):
        self.n += 1
        name = f"fast/{kind}{self.n}"
        out.append(helper.make_node(kind, inputs, [name], name=name, **attrs))
        return name

    def replace(self, old, nodes):
        """nodes take the place of the node ``old``; the last one writes its output."""
        nodes[-1].output[0] = old.output[0]
        at = next(i for i, n in enumerate(self.g.node) if n is old or n.output[:] == old.output[:])
        keep = list(self.g.node)
        keep[at:at + 1] = nodes
        del self.g.node[:]
        self.g.node.extend(keep)
        self.index()


def attr(n, name, default=None):
    return next((helper.get_attribute_value(a) for a in n.attribute if a.name == name), default)


def ints(*v):
    return np.array(v, np.int64)


# --- 1. Fourier transforms ---------------------------------------------------------------------

def forward(g, out, x, N, folds):
    """x [N, T] -> rows of its real DFT, and each row's meaning: bin b's real part is b, its
    imaginary part b + 1j. Even bins are the DFT of x[:N/2] + x[N/2:], half as long; odd bins
    read x[:N/2] - x[N/2:]. A fold only adds and copies whole rows."""
    if folds == 0:
        bins = np.arange(N // 2 + 1)
        w = np.exp(-2j * np.pi * np.outer(bins, np.arange(N)) / N)
        return [g.op(out, "MatMul", [g.const(np.concatenate([w.real, w.imag])), x])], [*bins, *(bins + 1j)]
    H = N // 2
    a, b = halves(g, out, x, H)
    even, rows = forward(g, out, g.op(out, "Add", [a, b]), H, folds - 1)
    bins = np.arange(1, H, 2)
    w = np.exp(-2j * np.pi * np.outer(bins, np.arange(H)) / N)
    odd = g.op(out, "MatMul", [g.const(np.concatenate([w.real, w.imag])), g.op(out, "Sub", [a, b])])
    return even + [odd], [r.real * 2 + 1j * r.imag for r in np.array(rows, complex)] + [*bins, *(bins + 1j)]


def inverse(g, out, take, N, folds, scale=1.0):
    """take(rows) gives spectrum rows named as in forward -> [N, T], the inverse real DFT."""
    if folds == 0:
        bins = np.arange(N // 2 + 1)
        w = np.concatenate([np.fft.irfft(np.eye(len(bins)), n=N), np.fft.irfft(np.eye(len(bins)) * 1j, n=N)])
        return g.op(out, "MatMul", [g.const(scale * w.T), take([*bins, *(bins + 1j)])])
    H = N // 2
    even = inverse(g, out, lambda rows: take([r.real * 2 + 1j * r.imag for r in np.array(rows, complex)]), H, folds - 1, scale / 2)
    bins = np.arange(1, H, 2)
    w = 2 / N * np.exp(2j * np.pi * np.outer(np.arange(H), bins) / N)
    odd = g.op(out, "MatMul", [g.const(scale * np.concatenate([w.real, -w.imag], 1)), take([*bins, *(bins + 1j)])])
    return g.op(out, "Concat", [g.op(out, "Add", [even, odd]), g.op(out, "Sub", [even, odd])], axis=0)


def halves(g, out, x, H):
    rows = lambda a, b: g.op(out, "Slice", [x, g.const(ints(a), np.int64), g.const(ints(b), np.int64), g.const(ints(0), np.int64)])
    return rows(0, H), rows(H, 2 * H)


def pick(g, out, x, rows):
    return g.op(out, "Gather", [x, g.const(np.array(rows, np.int64), np.int64)], axis=0)


def frames_of(g, out, signal, N, hop, batch):
    """[batch, 1, samples] -> [N, batch * T], T = (samples - N) // hop + 1."""
    x = g.op(out, "Reshape", [signal, g.const(ints(-1, hop), np.int64)])                 # samples is a multiple of hop
    x = g.op(out, "Transpose", [x], perm=[1, 0])                                         # [hop, batch * S]
    if batch > 1:
        x = g.op(out, "Reshape", [x, g.const(ints(hop, batch, -1), np.int64)])
    r, last = N // hop, 1 if batch == 1 else 2
    parts = []
    for i in range(r):
        end = -(r - 1 - i) if i < r - 1 else np.iinfo(np.int64).max
        parts.append(g.op(out, "Slice", [x, g.const(ints(i), np.int64), g.const(ints(end), np.int64), g.const(ints(last), np.int64)]))
    x = g.op(out, "Concat", parts, axis=0)
    return x if batch == 1 else g.op(out, "Reshape", [x, g.const(ints(N, -1), np.int64)])


def overlap_add(g, out, frames, N, hop, batch):
    """[N, batch * T] -> [batch, 1, (T-1)*hop + N]."""
    r = N // hop
    if batch > 1:
        frames = g.op(out, "Reshape", [frames, g.const(ints(N, batch, -1), np.int64)])
    parts = g.op(out, "Split", [frames, g.const(np.full(r, hop), np.int64)], axis=0)
    node = out[-1]
    del node.output[:]
    node.output.extend(f"{parts}_{i}" for i in range(r))
    total, none = None, [0] * (1 if batch == 1 else 2)
    for i in range(r):
        p = g.op(out, "Pad", [f"{parts}_{i}", g.const(ints(*none, i, *none, r - 1 - i), np.int64)])
        total = p if total is None else g.op(out, "Add", [total, p])
    if batch > 1:
        total = g.op(out, "Reshape", [total, g.const(ints(hop, -1), np.int64)])
    total = g.op(out, "Transpose", [total], perm=[1, 0])
    return g.op(out, "Reshape", [total, g.const(ints(batch, 1, -1), np.int64)])


def batches(g, vocab, names):
    """First dimension of each tensor: mixed excitation filters its pulses and noise as a batch of two."""
    import onnxruntime as ort
    probe = onnx.ModelProto()
    probe.CopyFrom(g.m)
    probe.graph.output.extend(onnx.ValueInfoProto(name=o) for o in names)
    o = ort.SessionOptions()
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    o.log_severity_level = 3
    s = ort.InferenceSession(probe.SerializeToString(), o, providers=["CPUExecutionProvider"])
    return {n: v.shape[0] for n, v in zip(names, s.run(names, next(feeds(g.m, (7,), vocab))))}


def fourier(g, vocab):
    done = 0
    convs = [n for n in g.g.node if n.op_type == "Conv" and g.value(n.input[1]) is not None
             and g.value(n.input[1]).ndim == 3 and g.value(n.input[1]).shape[1] == 1
             and g.value(n.input[1]).shape[2] in SIZES and attr(n, "group", 1) == 1
             and g.value(n.input[1]).shape[0] in (g.value(n.input[1]).shape[2] // 2 + 1, g.value(n.input[1]).shape[2] + 2)]
    shared = {}
    batch = batches(g, vocab, sorted({n.input[0] for n in g.g.node if n.op_type in ("Conv", "ConvTranspose")
                                      and g.value(n.input[1]) is not None}))
    for n in convs:
        k = g.value(n.input[1]).astype(np.float64)
        N, hop = k.shape[2], attr(n, "strides")[0]
        B = N // 2 + 1
        window = shared.get(("w", N))
        if window is None:
            window = next((g.value(c.input[1])[0, 0].astype(np.float64) for c in convs
                           if g.value(c.input[1]).shape[2] == N and np.abs(g.value(c.input[1])[0, 0]).max() > .9))
            exact = getattr(g, "windows", {}).get(N)
            if exact is not None and np.abs(exact - window).max() < g.kernel_error(n.input[1]):
                window = exact
            shared[("w", N)] = window
        full = np.exp(-2j * np.pi * np.outer(np.arange(B), np.arange(N)) / N) * window
        parts = {"re": full.real, "im": full.imag, "both": np.concatenate([full.real, full.imag])}
        part = next((p for p, v in parts.items() if v.shape == k[:, 0].shape and np.abs(v - k[:, 0]).max() < g.kernel_error(n.input[1])), None)
        assert part and list(attr(n, "pads", [0, 0])) == [0, 0] and N % hop == 0, f"{n.name}: not a windowed DFT"
        out, source = [], n.input[0]
        spec = shared.get((source, N, hop))
        if spec is None:
            x = g.op(out, "Mul", [frames_of(g, out, source, N, hop, batch[source]), g.const(window[:, None])])
            parts_, rows = forward(g, out, x, N, FOLDS)
            at = {complex(r): i for i, r in enumerate(rows)}
            spec = pick(g, out, g.op(out, "Concat", parts_, axis=0) if len(parts_) > 1 else parts_[0],
                        [at[b + 1j * im] for im in (0, 1) for b in range(B)])
            shared[(source, N, hop)] = spec
        y = spec
        if part != "both":
            a = 0 if part == "re" else B
            y = g.op(out, "Slice", [spec, g.const(ints(a), np.int64), g.const(ints(a + B), np.int64), g.const(ints(0), np.int64)])
        if batch[source] == 1:
            g.op(out, "Unsqueeze", [y, g.const(ints(0), np.int64)])
        else:
            y = g.op(out, "Reshape", [y, g.const(ints(k.shape[0], batch[source], -1), np.int64)])
            g.op(out, "Transpose", [y], perm=[1, 0, 2])
        g.replace(n, out)
        done += 1
    for n in [n for n in g.g.node if n.op_type == "ConvTranspose" and g.value(n.input[1]) is not None]:
        k = g.value(n.input[1]).astype(np.float64)
        N, hop = k.shape[2], attr(n, "strides")[0]
        if k.shape[1] != 1 or N not in SIZES or attr(n, "group", 1) != 1:
            continue
        B, out = N // 2 + 1, []
        if ("w", N) not in shared and k.shape[0] != 1:  # a Vocos-like head only goes back: row 0 is window / N
            shared[("w", N)] = k[0, 0] * N
        if ("w", N) not in shared:
            continue
        window = shared[("w", N)]
        pads = list(attr(n, "pads", [0, 0]))
        b = batch[n.input[0]]
        if k.shape[0] == 1:  # the overlap-added squared window, from all ones
            assert np.abs(k[0, 0] - window ** 2).max() < 1e-3, n.name
            x = g.op(out, "Reshape", [n.input[0], g.const(ints(1, -1), np.int64)])
            x = g.op(out, "Mul", [x, g.const(k[0].T)])
        else:
            unit = np.concatenate([np.fft.irfft(np.eye(B), n=N), np.fft.irfft(np.eye(B) * 1j, n=N)]) * window
            assert k.shape[0] == 2 * B and np.abs(unit - k[:, 0]).max() < g.kernel_error(n.input[1]), f"{n.name}: not a windowed inverse DFT"
            x = n.input[0] if b == 1 else g.op(out, "Transpose", [n.input[0]], perm=[1, 0, 2])
            x = g.op(out, "Reshape", [x, g.const(ints(2 * B, -1), np.int64)])
            x = inverse(g, out, lambda rows, x=x: pick(g, out, x, [int(r.real + B * r.imag) for r in np.array(rows, complex)]),
                        N, FOLDS)
            x = g.op(out, "Mul", [x, g.const(window[:, None])])
        x = overlap_add(g, out, x, N, hop, b)
        if pads != [0, 0]:
            g.op(out, "Slice", [x, g.const(ints(pads[0]), np.int64), g.const(ints(-pads[1]), np.int64), g.const(ints(2), np.int64)])
        g.replace(n, out)
        done += 1
    return done


# --- 2. masks ----------------------------------------------------------------------------------

def feeds(m, lengths, vocab):
    rng = np.random.default_rng(3)
    for n in lengths:
        t = np.concatenate([[1], rng.integers(vocab // 3, vocab, n), [6, 2]]).astype(np.int64)[None]
        f = {"tokens": t, "stress": rng.integers(0, 3, t.shape).astype(np.int64), "voice": np.zeros(1, np.int64),
             "speed": np.ones(1, np.float32), "pitch_shift": np.zeros(1, np.float32), "pitch_range": np.ones(1, np.float32)}
        for i in m.graph.input:  # other forks' inputs
            t_ = i.type.tensor_type
            dims = [d.dim_value or (len(t[0]) if k else 1) for k, d in enumerate(t_.shape.dim)]
            f.setdefault(i.name, np.zeros(dims, helper.tensor_dtype_to_np_dtype(t_.elem_type)))
        yield {i.name: f[i.name] for i in m.graph.input}


def masks(g, vocab):
    import onnxruntime as ort
    # tensors that know only shapes: everything they come from passes through Shape or is constant
    shape_only = {t.name for t in g.g.initializer}
    for n in g.g.node:
        if n.op_type in ("Shape", "Constant") or (not n.op_type.startswith("Random") and n.input
                                                  and all(i in shape_only or not i for i in n.input)):
            shape_only.update(n.output)
        elif n.op_type == "Less" and (v := g.value(n.input[0])) is not None and v.dtype.kind == "f" and v.max() < -1e37:
            shape_only.update(n.output)  # x > lowest float: Tiny Vanya's length mask, true for every number
    want = [o for n in g.g.node for o in n.output if o in shape_only and n.op_type not in ("Shape", "Constant")]
    probe = onnx.ModelProto()
    probe.CopyFrom(g.m)
    probe.graph.output.extend(onnx.ValueInfoProto(name=o) for o in want)
    # both operands' shapes tell whether the mask only broadcasts
    pairs = [n for n in g.g.node if n.op_type in ("Mul", "Add", "And", "Where")]
    need = {i for n in pairs for i in list(n.input) + list(n.output)} - set(want) - {o.name for o in probe.graph.output}
    need -= {i.name for i in g.g.input} | set(g.init) | {o for n in g.g.node if n.op_type == "Constant" for o in n.output}
    probe.graph.output.extend(onnx.ValueInfoProto(name=o) for o in sorted(need))
    o = ort.SessionOptions()
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    o.log_severity_level = 3
    s = ort.InferenceSession(probe.SerializeToString(), o, providers=["CPUExecutionProvider"])
    names = [x.name for x in s.get_outputs()]
    runs = [dict(zip(names, s.run(None, f))) for f in feeds(g.m, (7, 23), vocab)]

    def same(name, v):
        return name in shape_only and name in runs[0] and all(r[name].size and (r[name] == v).all() for r in runs)

    def shape(r, name):
        v = r[name] if name in r else g.value(name)
        return None if v is None else v.shape
    bypass = {}
    for n in pairs:
        neutral = {"Mul": 1, "Add": 0, "And": True}.get(n.op_type)
        keep = None
        if n.op_type == "Where":
            keep = n.input[1] if same(n.input[0], True) else n.input[2] if same(n.input[0], False) else None
        else:
            for a, b in ((0, 1), (1, 0)):
                if same(n.input[a], neutral) and n.input[b] not in shape_only:
                    keep = n.input[b]
        if keep and all(shape(r, keep) == shape(r, n.output[0]) for r in runs):
            bypass[n.output[0]] = keep
    for n in g.g.node:  # Where(IsNaN(softmax), 0, softmax)
        if n.op_type == "Where":
            t = g.by_out.get(n.input[0])
            soft = g.by_out.get(n.input[2])
            if t is not None and t.op_type == "Not":  # IsNaN as build_tinyvoca.py wrote it
                t = g.by_out.get(t.input[0])
                t = t if t is not None and t.op_type == "Equal" and t.input[0] == t.input[1] else None
            if t is not None and t.op_type in ("IsNaN", "Equal") and t.input[0] == n.input[2] and soft is not None \
                    and soft.op_type == "Softmax":
                add = g.by_out.get(soft.input[0])
                if soft.input[0] in bypass or add is None or add.op_type != "Add":
                    bypass[n.output[0]] = n.input[2]

    def end(x):
        while x in bypass:
            x = bypass[x]
        return x
    for n in g.g.node:
        for i, x in enumerate(n.input):
            n.input[i] = end(x)
    g.index()
    return len(bypass)


# --- 3. frame owners ---------------------------------------------------------------------------

def owners(g):
    done = 0
    for n in list(g.g.node):
        if n.op_type != "ReduceSum":
            continue
        cast = g.by_out.get(n.input[0])
        cmp_ = g.by_out.get(cast.input[0]) if cast is not None and cast.op_type == "Cast" else None
        if cmp_ is not None and cmp_.op_type == "Less" and g.value(cmp_.input[0]) is not None:
            # build_tinyvoca.py's LessOrEqual: 0.5 < float(a < b) + float(a == b)
            add = g.by_out.get(cmp_.input[1])
            parts = [g.by_out.get(g.by_out[x].input[0]) for x in add.input if x in g.by_out] \
                if add is not None and add.op_type == "Add" else []
            cmp_ = parts[0] if [p is not None and p.op_type for p in parts] == ["Less", "Equal"] else None
        elif cmp_ is not None and cmp_.op_type != "LessOrEqual":
            cmp_ = None
        if cmp_ is None:
            continue
        a, b = (g.by_out.get(x) for x in cmp_.input)
        if a is None or b is None or a.op_type != "Unsqueeze" or b.op_type != "Unsqueeze":
            continue
        if (g.value(a.input[1]).tolist(), g.value(b.input[1]).tolist()) != ([1], [2]):
            continue
        ends, frame, out = a.input[0], b.input[0], []
        c = lambda *v: g.const(ints(*v), np.int64)
        zeros = lambda x, v: g.op(out, "ConstantOfShape", [g.op(out, "Shape", [x])],
                                  value=helper.make_tensor("v", TensorProto.INT64, [1], [v]))
        count = g.op(out, "Concat", [zeros(frame, 0), g.const([[0]], np.int64)], axis=1)
        count = g.op(out, "ScatterElements", [count, ends, zeros(ends, 1)], axis=1, reduction="add")
        count = g.op(out, "CumSum", [count, g.const(1, np.int64)])
        g.op(out, "Slice", [count, c(0), c(-1), c(1)])
        g.replace(n, out)
        done += 1
    return done


def prune(g):
    """Drops what nothing reads."""
    outputs = {o.name for o in g.g.output}
    while True:
        used = {i for n in g.g.node for i in n.input} | outputs
        keep = [n for n in g.g.node if any(o in used for o in n.output)]
        if len(keep) == len(g.g.node):
            break
        del g.g.node[:]
        g.g.node.extend(keep)
    keep = [t for t in g.g.initializer if t.name in used]
    del g.g.initializer[:]
    g.g.initializer.extend(keep)
    del g.g.value_info[:]


def fast(src, dst):
    m = onnx.load(src)
    g = Graph(m)
    rows = next(numpy_helper.to_array(t).shape[0] for t in m.graph.initializer if t.name.endswith(("tokens.weight", "tokens.weight_q", "tokens.weight_fp16_q", "phoneme_emb.weight", "phoneme_emb.weight_q")))
    for t in m.graph.initializer:  # build_tinyvoca.py's shape kept Gelu apart; the runtime has BiasGelu now
        if t.name.endswith(".expand.bias") and list(t.dims[:2]) == [1, 1]:
            t.dims[:] = [t.dims[2]]
    before = len(m.graph.node)
    k = masks(g, rows)
    o = owners(g)
    f = fourier(g, rows)
    prune(g)
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print(f"{f} transforms, {k} mask steps, {o} frame owner search; {before} -> {len(m.graph.node)} nodes")


if __name__ == "__main__":
    fast(sys.argv[1], sys.argv[2])
