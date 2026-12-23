#!/usr/bin/env python3
"""Tiny Vanya (region23/tiny-vanya @4c2bd5cc, v0.4.14; code Apache-2.0, weights Dialogs OpenRAIL)
for the espeak-ng app.

  python build_tinyvanya.py MODEL_DIR    (onnx/{f1,m1}.onnx + .json from Hugging Face)

A tiny-voca descendant (36M parameters with its vocoder, 24 kHz), one graph per voice. It
learned eSpeak NG 1.52's own Russian phonemes (split at phoneme boundaries, word_phones +
FALLBACK in its text.py) with a stress stream (1 primary, 2 secondary on the vowel), plus
tiny-voca's American English set. The app hands eSpeak's IPA without separators, so
`tokenize` matches the symbols greedily, longest first, after the config's replace map
(FALLBACK's multi-letter keys). v0.4 graphs take the pitch through `pitch_offset` (per
token, log F0; the card's default is three semitones down, -0.173) with `pitch_shift` 0.
"""
import json
import os
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

import build_small
import build_tinyvoca
from build_tinyvoca import const, node

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work/tinyvanya-v1")
VOICES = {"F1": "ru_RU-tiny_vanya_f-medium", "M1": "ru_RU-tiny_vanya_m-medium"}
# text.py FALLBACK (eSpeak units the model has no symbol for) and the tie bars.
REPLACE = {"t͡s": "ts", "t͡ʃ": "tʃ", "t͡ɕ": "tɕ", "d͡ʒ": "dʒ", "͡": "", "ɕː": "ɕ", "lʲ": "ɭʲ",
           "zʲ": "z", "ɫ": "ɭ", "g": "ɡ", "jɑ": "ja", "oː": "o", "aː": "ɑː", "eː": "e", "ᵻ": "ɪ"}
PITCH_OFFSET = -0.173
LANGUAGE = {"code": "ru_RU", "family": "ru", "region": "RU", "name_native": "Русский",
            "name_english": "Russian", "country_english": "Russia"}
VOWEL_CHARS = "aeiouæɐɑɒɔəɚɛɜɨɪʊʌᵻøœyɵ"


RELEASE = "tinyvanya-v1"


def rewrite(n, consts):
    """build_tinyvoca's exact rewrites plus the three ops this graph adds."""
    nodes, base, out = [], n.name or n.output[0], n.output[0]
    i = list(n.input)
    if n.op_type == "AveragePool":
        # kernel k, stride 1, pads (k-1)/2 both sides, zeros counted (count_include_pad 1),
        # on [B, 1, L]: zero-pad, sum the k shifted slices, divide by k
        a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
        k = a["kernel_shape"][0]
        assert a.get("strides", [1]) == [1] and a["pads"] == [k // 2, k // 2] and a["count_include_pad"] == 1, a
        padded = node(nodes, "Pad", [i[0], const(nodes, [0, 0, k // 2, 0, 0, k // 2], np.int64)], base)
        ax = const(nodes, [2], np.int64)
        total = None
        for s in range(k):
            e = s - (k - 1)
            part = node(nodes, "Slice", [padded, const(nodes, [s], np.int64),
                                         const(nodes, [e if e < 0 else np.iinfo(np.int64).max], np.int64), ax], base)
            total = part if total is None else node(nodes, "Add", [total, part], base)
        nodes.append(helper.make_node("Div", [total, const(nodes, float(k), np.float32)], [out], name=base))
        return nodes
    if n.op_type == "InstanceNormalization":
        # [N, C, L] with C == 1 here: (x - mean) / sqrt(var + eps) * scale + bias over L
        eps = helper.get_attribute_value(n.attribute[0])
        scale, bias = consts[i[1]], consts[i[2]]
        assert scale.shape == (1,) and bias.shape == (1,)
        mean = node(nodes, "ReduceMean", [i[0]], base, axes=[2], keepdims=1)
        d = node(nodes, "Sub", [i[0], mean], base)
        var = node(nodes, "ReduceMean", [node(nodes, "Mul", [d, d], base)], base, axes=[2], keepdims=1)
        std = node(nodes, "Sqrt", [node(nodes, "Add", [var, const(nodes, eps, np.float32)], base)], base)
        y = node(nodes, "Mul", [node(nodes, "Div", [d, std], base), const(nodes, scale.reshape(1, 1, 1), np.float32)], base)
        nodes.append(helper.make_node("Add", [y, const(nodes, bias.reshape(1, 1, 1), np.float32)], [out], name=base))
        return nodes
    if n.op_type == "ScatterND":
        # constant data, one constant row index ([[0]] or [[-1]]): Concat around the row
        data, idx = consts[i[0]], consts[i[1]]
        assert idx.shape == (1, 1) and data.ndim == 2, (data.shape, idx)
        r = int(idx[0, 0]) % data.shape[0]
        row = node(nodes, "Reshape", [i[2], const(nodes, [1, data.shape[1]], np.int64)], base)
        parts = []
        src = i[0]
        if r > 0:
            parts.append(node(nodes, "Slice", [src, const(nodes, [0], np.int64), const(nodes, [r], np.int64),
                                                const(nodes, [0], np.int64)], base))
        parts.append(row)
        if r < data.shape[0] - 1:
            parts.append(node(nodes, "Slice", [src, const(nodes, [r + 1], np.int64),
                                                const(nodes, [data.shape[0]], np.int64), const(nodes, [0], np.int64)], base))
        nodes.append(helper.make_node("Concat", parts, [out], name=base, axis=0))
        return nodes
    return build_tinyvoca.rewrite(n)


def convert(src, dst):
    m = onnx.load(src)
    consts = {nd.output[0]: numpy_helper.to_array(nd.attribute[0].t) for nd in m.graph.node if nd.op_type == "Constant"}
    # ScatterND chains: the second one's data is the first's output, not a constant; give it
    # the first's data (only row 0 differs, and the second writes the last row)
    made = {o: nd for nd in m.graph.node for o in nd.output}
    for nd in m.graph.node:
        if nd.op_type == "ScatterND" and nd.input[0] not in consts:
            consts[nd.input[0]] = consts[made[nd.input[0]].input[0]]
    out_nodes, changed = [], 0
    for n in m.graph.node:
        new = rewrite(n, consts)
        out_nodes.extend(new if new is not None else [n])
        changed += new is not None
    del m.graph.node[:]
    m.graph.node.extend(out_nodes)
    # ONNX Runtime fuses MatMul + 1-D bias Add + Gelu (erf form) into BiasGelu, which the slim
    # runtime lacks; the bias as [1, 1, C] keeps plain Gelu (build_tinyindic's fix)
    made = {o: nd for nd in m.graph.node for o in nd.output}
    gelu_in = {made[made[nd.input[0]].input[0]].output[0] for nd in m.graph.node if nd.op_type == "Erf"
               and made.get(nd.input[0]) is not None and made[nd.input[0]].op_type == "Div"
               and made[nd.input[0]].input[0] in made}
    inits = {t.name: t for t in m.graph.initializer}
    users = {}
    for nd in m.graph.node:
        for x in nd.input:
            users[x] = users.get(x, 0) + 1
    reshaped = 0
    for nd in m.graph.node:
        if nd.op_type == "Add" and nd.output[0] in gelu_in:
            for x in nd.input:
                t = inits.get(x)
                if t is not None and len(t.dims) == 1 and users[x] == 1:
                    t.dims[:] = [1, 1, t.dims[0]]
                    reshaped += 1
    print(f"{reshaped} Gelu biases as [1, 1, C]")
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print(f"{changed} nodes rewritten")


def feeds(n_tokens=(3, 9, 40, 120, 300), seed=1, vocab=116):
    rng = np.random.default_rng(seed)
    for n in n_tokens:
        t = rng.integers(17, vocab, size=(1, n)).astype(np.int64)
        t[0, 0], t[0, -1] = 1, 2
        yield {"tokens": t, "stress": rng.integers(0, 3, size=(1, n)).astype(np.int64),
               "voice": np.array([n % 2], np.int64), "speed": np.array([1.0], np.float32),
               "pitch_shift": np.array([0.0], np.float32), "pitch_range": np.array([1.0], np.float32),
               "pitch_offset": np.full((1, n), PITCH_OFFSET, np.float32)}


def compare(src, dst):
    import onnxruntime as ort
    a = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
    worst = 0.0
    for f in feeds():
        x, y = a.run(None, f), b.run(None, f)
        assert (x[1] == y[1]).all(), "durations differ"
        worst = max(worst, float(np.abs(x[0] - y[0]).max()))
    print(f"rewritten vs original: durations equal, audio max difference {worst:.2e}")


def phones(src):
    c = json.load(open(src, encoding="utf-8"))
    return [s for s in c["symbols"] if not s.startswith("<")]


def config(src, voice, replace=None):
    c = json.load(open(src, encoding="utf-8"))
    ids = {s: [i] for i, s in enumerate(c["symbols"])}
    ids.update({"_": [ids["<pad>"][0]], "^": [ids["<bos>"][0]], "$": [ids["<eos>"][0]]})
    return {"audio": {"sample_rate": c["sample_rate"], "quality": "medium"},
            "espeak": {"voice": "ru"}, "language": LANGUAGE, "dataset": "tiny_vanya",
            "phoneme_type": "tiny_voca", "phoneme_id_map": ids, "num_symbols": len(c["symbols"]),
            "num_speakers": 1, "speaker_id_map": {}, "default_speaker_id": c["voices"].index(voice),
            "hop_length": c["hop"], "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
            "tiny_voca": {"source": "region23/tiny-vanya", "voice": voice,
                          "replace": dict(REPLACE if replace is None else replace), "fallback": {},
                          "stress": True, "pitch_offset": PITCH_OFFSET}}


def is_vowel(k):
    return k == "n̩" or any(ch in VOWEL_CHARS for ch in k)


def tokenize(ipa, cfg):
    """TinyVoca.ids for a config with a "tiny_voca" block: (tokens, stress)."""
    tv = cfg["tiny_voca"]
    rep = sorted(tv["replace"].items(), key=lambda kv: -len(kv[0]))
    s, out, i = ipa.strip(), [], 0
    while i < len(s):
        for a, b in rep:
            if s.startswith(a, i):
                out.append(b)
                i += len(a)
                break
        else:
            out.append(s[i])
            i += 1
    s = "".join(out)
    m = cfg["phoneme_id_map"]
    keys = sorted((k for k in m if not k.startswith("<") and k not in "_^$"), key=len, reverse=True)
    ids, stress, in_word, pending, i = [m["^"][0]], [0], False, 0, 0
    while i < len(s):
        c = s[i]
        if c in "ˈˌ":
            pending = 0 if not tv["stress"] else 1 if c == "ˈ" else 2
            i += 1
            continue
        if c.isspace():
            if in_word:
                ids.append(m["<sp>"][0])
                stress.append(0)
            in_word, i = False, i + 1
            continue
        k = next((k for k in keys if s.startswith(k, i)), None)
        n = len(k) if k else 1
        if k is None:
            k = tv["fallback"].get(c)
            if k is None or k not in m:
                i += 1
                continue
        mark = k in ",.?!;:"
        in_word = not mark or in_word
        st = 0
        if pending and is_vowel(k):
            st, pending = pending, 0
        ids.append(m[k][0])
        stress.append(st)
        i += n
    if ids[-1] == m["<sp>"][0]:
        ids.pop()
        stress.pop()
    if not any(m.get(p, [None])[0] == ids[-1] for p in ",.?!;:"):
        ids.append(m["."][0])
        stress.append(0)
    ids.append(m["$"][0])
    stress.append(0)
    return ids, stress


if __name__ == "__main__":
    model_dir = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    for voice in VOICES:
        src = os.path.join(model_dir, "onnx", voice.lower() + ".onnx")
        rewritten = os.path.join(OUT, voice.lower() + ".rewritten.onnx")
        out = os.path.join(OUT, f"tiny-vanya-{voice.lower()}.onnx")
        if not os.path.exists(out):
            convert(src, rewritten)
            compare(src, rewritten)
            build_tinyvoca.check_ops(rewritten)
            build_small.quantize(rewritten, out, matmul=True)
            build_tinyvoca.check_ops(out)
            print("wrote", out, os.path.getsize(out))
    for voice, key in VOICES.items():
        path = os.path.join(OUT, key + ".onnx.json")
        src = os.path.join(model_dir, "onnx", voice.lower() + ".json")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(config(src, voice), f, ensure_ascii=False, indent=1)
            f.write("\n")
        print("wrote", path)
