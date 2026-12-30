#!/usr/bin/env python3
"""Ninada v5.1.2 (gnumanth/ninada, CC BY 4.0; trained on AI4Bharat Rasa), five voices for the
espeak-ng app and its NVDA add-on: Odia man and woman, Sanskrit woman, Gujarati and Punjabi man.

  python build_ninada.py DOWNLOAD_DIR     (vocabs.json, onnx_mobile/ from Hugging Face)

VITS letter voices (phoneme_type "text", 24 kHz, a blank between all letters). Their files store INT8
weights already, so nothing is quantized again; only the graph's edges change, the sound does not
(checked below, with the noise off):
- inputs input_ids, scales [length, noise, noise_w] -> Piper's input, input_lengths, scales [noise, length, noise_w];
- an INT8 weight is one DequantizeLinear, not Cast + Mul, so PiperSplit can cut encoder from decoder;
- "output" comes straight from the decoder's Tanh (an If in between hid it), durations are the float
  frames per letter (Ceil's output), as in the other voices; the graph still gives the last blank its
  8 frames or more after that, which only the total shows.
The author's mobile files (iSTFT decoder): on this PC 3 to 4 times as fast as the full ones (HiFi-GAN,
1.1 to 1.7 times real time with two threads, too slow for a screen reader) and graded about the same.
"final_stop": lone words are said better with a full stop after them; the letters have no danda.
"""
import ast
import json
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

RELEASE = "ninada-v1"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work", RELEASE)
LANGUAGES = {
    "or": ("ଓଡ଼ିଆ", "Odia"), "sa": ("संस्कृतम्", "Sanskrit"), "gu": ("ગુજરાતી", "Gujarati"), "pa": ("ਪੰਜਾਬੀ", "Punjabi")}
# key -> language, its file
VOICES = {
    "or_IN-ninada_m-medium": ("or", "or.onnx"),
    "or_IN-ninada_f-medium": ("or", "or_female.onnx"),
    "sa_IN-ninada_f-medium": ("sa", "sa_female.onnx"),
    "gu_IN-ninada_m-medium": ("gu", "gu.onnx"),
    "pa_IN-ninada_m-medium": ("pa", "pa.onnx")}


def convert(src, dst):
    m = onnx.load(src)
    g = m.graph
    inits = {t.name: t for t in g.initializer}
    by = {o: n for n in g.node for o in n.output}

    def value(name):
        """An initializer, also through the Cast that widens it."""
        n = by.get(name)
        if n is not None and n.op_type == "Cast" and n.input[0] in inits:
            name = n.input[0]
        return numpy_helper.to_array(inits[name]) if name in inits else None

    nodes, extra, folded = [], [], 0
    for n in g.node:
        if n.op_type == "Mul":
            q, s = value(n.input[0]), value(n.input[1])
            if q is not None and s is not None and q.dtype == np.int8:
                axes = [i for i, d in enumerate(s.shape) if d > 1]
                assert len(axes) <= 1, (n.name, s.shape)
                axis = axes[0] + q.ndim - s.ndim if axes else 0
                scale = s.astype(np.float32).reshape(-1)
                if not axes:
                    scale = np.repeat(scale, q.shape[0])
                w = n.output[0]
                extra += [numpy_helper.from_array(q, w + "_q"), numpy_helper.from_array(scale, w + "_s"),
                          numpy_helper.from_array(np.zeros(len(scale), np.int8), w + "_z")]
                nodes.append(helper.make_node("DequantizeLinear", [w + "_q", w + "_s", w + "_z"], [w], axis=axis, name=w + "_dq"))
                folded += 1
                continue
        nodes.append(n)
    tanh = [n for n in nodes if n.op_type == "Tanh" and n.name == "/waveform_decoder/Tanh"]
    ceil = [n for n in nodes if n.op_type == "Ceil"]
    assert len(tanh) == len(ceil) == 1
    nodes = [n for n in nodes if "waveform" not in n.output]
    # The other If drops the durations' middle dimension when it is 1, as it always is: the app's slim
    # ONNX Runtime has no If for opset 16 and up
    middle = numpy_helper.from_array(np.array([1], np.int64), "durations_middle")
    for k, n in enumerate(nodes):
        if n.op_type == "If":
            squeezed = next(q for a in n.attribute for q in a.g.node if q.op_type == "Squeeze").input[0]
            nodes[k] = helper.make_node("Squeeze", [squeezed, "durations_middle"], list(n.output), name="/Squeeze_durations")
    tanh[0].output[0] = "output"
    order = numpy_helper.from_array(np.array([1, 0, 2], np.int64), "scales_order")
    nodes.insert(0, helper.make_node("Gather", ["scales", "scales_order"], ["scales_ninada"], axis=0, name="/scales"))
    for n in nodes[1:]:
        for i, x in enumerate(n.input):
            n.input[i] = {"input_ids": "input", "scales": "scales_ninada"}.get(x, x)
    del g.initializer[:]
    g.initializer.extend(list(inits.values()) + extra + [order, middle])
    outputs = ["output", ceil[0].output[0]]
    by = {o: n for n in nodes for o in n.output}
    used, todo = set(), list(outputs)
    while todo:
        n = by.get(todo.pop())
        if n is None or id(n) in used:
            continue
        used.add(id(n))
        todo += list(n.input) + [i for a in n.attribute for k in a.g.node for i in k.input]
    nodes = [n for n in nodes if id(n) in used]
    read = {i for n in nodes for i in n.input} | {i for n in nodes for a in n.attribute for k in a.g.node for i in k.input}
    keep = [t for t in g.initializer if t.name in read]
    del g.initializer[:]
    g.initializer.extend(keep)
    del g.node[:]
    g.node.extend(nodes)
    del g.input[:]
    g.input.extend([helper.make_tensor_value_info("input", TensorProto.INT64, [1, "letters"]),
                    helper.make_tensor_value_info("input_lengths", TensorProto.INT64, [1]),
                    helper.make_tensor_value_info("scales", TensorProto.FLOAT, [3])])
    del g.output[:]
    g.output.extend([helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, "samples"]),
                     helper.make_tensor_value_info(outputs[1], TensorProto.FLOAT, [1, 1, "letters"])])
    del g.value_info[:]
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    return folded


def config(key, vocab):
    lang = key[:2]
    ids = vocab["char_to_id"]
    ids = ids if isinstance(ids, dict) else ast.literal_eval(ids)
    blank = int(vocab["blank_id"])
    native, english = LANGUAGES[lang]
    # Piper's layout is ^ _ letter _ ... $; this voice wants blank letter blank ... blank
    letters = {c: [i] for c, i in ids.items() if len(c) == 1}
    return {"dataset": "ninada", "audio": {"sample_rate": 24000, "quality": "medium"}, "phoneme_type": "text",
            "language": {"code": lang + "_IN", "family": lang, "region": "IN", "name_native": native,
                         "name_english": english, "country_english": "India"},
            "espeak": {"voice": lang}, "inference": {"noise_scale": 0.4, "length_scale": 1.0, "noise_w": 0.0},
            "text_fold": {"।": ".", "॥": "."}, "final_stop": True, "num_symbols": int(vocab["num_chars"]), "num_speakers": 1, "speaker_id_map": {}, "hop_length": 256,
            "phoneme_id_map": {"_": [blank], **letters}}


def check(src, dst, ids):
    import onnxruntime as ort
    rng = np.random.default_rng(1)
    a, b = (ort.InferenceSession(p, providers=["CPUExecutionProvider"]) for p in (src, dst))
    worst = 0
    for n in (3, 21, 61):
        x = rng.choice(ids, (1, n)).astype(np.int64)
        w, d = a.run(["waveform", "durations"], {"input_ids": x, "scales": np.array([1.1, 0, 0], np.float32)})
        w2, d2 = b.run(None, {"input": x, "input_lengths": np.array([n], np.int64), "scales": np.array([0, 1.1, 0], np.float32)})
        assert w.size == w2.size and np.array_equal(d.reshape(-1)[:-1], d2.reshape(-1)[:-1].astype(np.int64)), (n, w.shape, w2.shape)
        worst = max(worst, float(np.abs(w.reshape(-1) - w2.reshape(-1)).max()))
    return worst


if __name__ == "__main__":
    root = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    vocabs = json.load(open(os.path.join(root, "vocabs.json"), encoding="utf-8"))["languages"]
    for key, (lang, name) in VOICES.items():
        src = os.path.join(root, "onnx_mobile", name)
        dst = os.path.join(OUT, key + ".onnx")
        folded = convert(src, dst)
        c = config(key, vocabs[lang])
        with open(dst + ".json", "w", encoding="utf-8", newline="\n") as f:
            json.dump(c, f, ensure_ascii=False, indent=1)
            f.write("\n")
        worst = check(src, dst, [v[0] for v in c["phoneme_id_map"].values()])
        print(key, folded, "weights,", os.path.getsize(dst) // 1024, "KB, largest difference", worst, flush=True)
