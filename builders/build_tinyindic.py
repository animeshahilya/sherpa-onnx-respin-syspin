#!/usr/bin/env python3
"""RL10x/tiny-voca-indic-30m (CC BY 4.0, trained on AI4Bharat Rasa) for the espeak-ng app.

One shared model for 14 Indian languages (one female voice each), exported to ONNX by
export_tinyindic.py, made runnable on the app's slim ONNX Runtime the way build_tinyvoca.py
does tiny-voca (its exact rewrites), plus two more the Indic graph needs:

  TopK(x, k = its whole axis, smallest first), values only (the indices are unused):
      rank_i = #{j: x_j < x_i} + #{j < i: x_j == x_i}; sorted_r = the x_i whose rank is r
      (a selection, so bit-identical; the graph sorts pitch values to take a percentile)
  AveragePool(kernel 3, stride 1, no pads) on [B, C, L]:
      (x[..., :-2] + x[..., 1:-1] + x[..., 2:]) / 3

Then INT8 weights (build_small.quantize, MatMul/Gemm too), the operator check at the model's
opset, and one config per voice (phoneme_type "tiny_voca", a "tiny_indic" block carrying the
model's own front-end tables: TinyIndic.java and tokenize() below read eSpeak's IPA with them).

  python build_tinyindic.py <indic.onnx> <rl10x repo checkout> [langs]   -> work/tinyindic-v1/
"""
import json
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

import build_small
import build_tinyvoca
from build_tinyvoca import const, node

RELEASE = "tinyindic-v1"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work/tinyindic-v1")
MODEL = "tiny-voca-indic.onnx"
SOURCE = "RL10x/tiny-voca-indic-30m"
# Model voice order (the checkpoint's) and the app's language for each
VOICES = ["hi", "bn", "ur", "or", "ta", "kn", "te", "ml", "sa", "sd", "mni", "pa", "mr", "gu"]
LANGUAGE = {
    "hi": ("hi_IN", "हिन्दी", "Hindi"), "bn": ("bn_IN", "বাংলা", "Bengali"), "ta": ("ta_IN", "தமிழ்", "Tamil"),
    "kn": ("kn_IN", "ಕನ್ನಡ", "Kannada"), "te": ("te_IN", "తెలుగు", "Telugu"), "ml": ("ml_IN", "മലയാളം", "Malayalam"),
    "pa": ("pa_IN", "ਪੰਜਾਬੀ", "Punjabi"), "mr": ("mr_IN", "मराठी", "Marathi"), "gu": ("gu_IN", "ગુજરાતી", "Gujarati"),
    "or": ("or_IN", "ଓଡ଼ିଆ", "Odia"), "sa": ("sa_IN", "संस्कृतम्", "Sanskrit"), "ur": ("ur_PK", "اردو", "Urdu"),
    "sd": ("sd_IN", "سنڌي", "Sindhi"), "mni": ("mni_IN", "ꯃꯤꯇꯩꯂꯣꯟ", "Manipuri"),
}
# Manipuri's six vowels in the phones the model learnt it with (Hindi's reading of the same vowel signs)
VOWELS = {"mni": {"canon": {"a": "aː", "e": "eː", "o": "oː"},
                  "split": {"əɪ": ["ɛː"], "əʊ": ["ɔː"], "aɪ": ["aː", "ɪ"], "aʊ": ["aː", "ʊ"]}},
          # Sindhi: eSpeak shortens a final long vowel, and says [r]
          "sd": {"canon": {"i": "iː", "u": "uː", "r": "ɾ", "a": "ə", "ʌ": "ə", "e": "eː", "o": "oː", "ɛ": "ɛː", "ɔ": "ɔː"}, "split": {}}}
ESPEAK = {"sa": "hi"}   # no Sanskrit eSpeak voice: Hindi's rules, as the model's own front end
MARKS = "ʰʱːˑʲʼ"         # plus combining marks U+0300..036F: attach to the phone before them


def fe(repo):
    import importlib
    import types
    os.environ["TINY_VOCA_FRONTEND"] = "m22"
    # The package's __init__ imports the torch model; the front end needs none of it
    pkg = types.ModuleType("tiny_voca")
    pkg.__path__ = [os.path.join(repo, "tiny_voca")]
    sys.modules["tiny_voca"] = pkg
    importlib.import_module("tiny_voca.text")  # it loads text_m22 last; importing that first is circular
    return importlib.import_module("tiny_voca.text_m22")


TYPES = {}   # tensor name -> element type, from shape inference (convert)


def rewrite(n):
    nodes, base, out = [], n.name or n.output[0], n.output[0]
    i = list(n.input)
    if n.op_type in ("Floor", "Round") and TYPES.get(i[0]) not in (None, TensorProto.FLOAT):
        # build_tinyvoca's rewrites are float32; this graph has a Floor on doubles
        assert n.op_type == "Floor" and TYPES[i[0]] == TensorProto.DOUBLE, (n.name, TYPES.get(i[0]))
        t = node(nodes, "Cast", [node(nodes, "Cast", [i[0]], base, to=TensorProto.INT64)], base, to=TensorProto.DOUBLE)
        below = node(nodes, "Cast", [node(nodes, "Less", [i[0], t], base)], base, to=TensorProto.DOUBLE)
        nodes.append(helper.make_node("Sub", [t, below], [out], name=base))
        return nodes
    if n.op_type == "TopK":
        a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
        assert a.get("axis") == 1 and a.get("largest") == 0, a
        x = i[0]
        length = node(nodes, "Gather", [node(nodes, "Shape", [x], base), const(nodes, 1, np.int64)], base)
        idx = node(nodes, "Range", [const(nodes, 0, np.int64), length, const(nodes, 1, np.int64)], base)
        xi = node(nodes, "Unsqueeze", [x, const(nodes, [2], np.int64)], base)      # [B, L(i), 1]
        xj = node(nodes, "Unsqueeze", [x, const(nodes, [1], np.int64)], base)      # [B, 1, L(j)]
        before = node(nodes, "Less", [node(nodes, "Unsqueeze", [idx, const(nodes, [0], np.int64)], base),
                                      node(nodes, "Unsqueeze", [idx, const(nodes, [1], np.int64)], base)], base)  # j < i
        tie = node(nodes, "And", [node(nodes, "Equal", [xj, xi], base), before], base)
        smaller = node(nodes, "Cast", [node(nodes, "Less", [xj, xi], base)], base, to=TensorProto.FLOAT)
        rank = node(nodes, "ReduceSum", [node(nodes, "Add", [smaller, node(nodes, "Cast", [tie], base, to=TensorProto.FLOAT)], base),
                                         const(nodes, [2], np.int64)], base, keepdims=0)            # [B, L(i)]
        r = node(nodes, "Unsqueeze", [node(nodes, "Cast", [idx], base, to=TensorProto.FLOAT), const(nodes, [0, 2], np.int64)], base)
        hit = node(nodes, "Equal", [node(nodes, "Unsqueeze", [rank, const(nodes, [1], np.int64)], base), r], base)  # [B, L(r), L(i)]
        picked = node(nodes, "Where", [hit, xj, const(nodes, 0.0, np.float32)], base)
        nodes.append(helper.make_node("ReduceSum", [picked, const(nodes, [2], np.int64)], [out], name=base, keepdims=0))
        return nodes
    if n.op_type == "AveragePool":
        a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
        assert a["kernel_shape"] == [3] and a.get("strides", [1]) == [1] and not any(a.get("pads", [0])), a
        x = i[0]
        ax = const(nodes, [2], np.int64)
        parts = [node(nodes, "Slice", [x, const(nodes, [s], np.int64), const(nodes, [e], np.int64), ax], base)
                 for s, e in ((0, -2), (1, -1), (2, np.iinfo(np.int64).max))]
        total = node(nodes, "Add", [node(nodes, "Add", parts[:2], base), parts[2]], base)
        nodes.append(helper.make_node("Div", [total, const(nodes, 3.0, np.float32)], [out], name=base))
        return nodes
    return build_tinyvoca.rewrite(n)


def convert(src, dst):
    m = onnx.load(src)
    inferred = onnx.shape_inference.infer_shapes(m)
    for v in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output):
        TYPES[v.name] = v.type.tensor_type.elem_type
    out_nodes, changed = [], 0
    for n in m.graph.node:
        new = rewrite(n)
        out_nodes.extend(new if new is not None else [n])
        changed += new is not None
    del m.graph.node[:]
    m.graph.node.extend(out_nodes)
    # ONNX Runtime fuses MatMul + 1-D bias Add + Gelu into BiasGelu (com.microsoft), which the
    # slim runtime lacks; the bias as [1, 1, C] (same broadcast over [B, T, C]) keeps plain Gelu
    # (exported as the erf form: x * 0.5 * (1 + Erf(x / sqrt 2)); x is what to look for)
    made = {o: n for n in m.graph.node for o in n.output}
    gelu_in = {made[made[n.input[0]].input[0]].output[0] for n in m.graph.node if n.op_type == "Erf"
               and made.get(n.input[0]) is not None and made[n.input[0]].op_type == "Div"
               and made[n.input[0]].input[0] in made}
    inits = {t.name: t for t in m.graph.initializer}
    users = {}
    for n in m.graph.node:
        for x in n.input:
            users[x] = users.get(x, 0) + 1
    reshaped = 0
    for n in m.graph.node:
        if n.op_type == "Add" and n.output[0] in gelu_in:
            for x in n.input:
                t = inits.get(x)
                if t is not None and len(t.dims) == 1 and users[x] == 1:
                    t.dims[:] = [1, 1, t.dims[0]]
                    reshaped += 1
    print(f"{reshaped} Gelu biases as [1, 1, C]")
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print(f"{changed} nodes rewritten")


def feeds(n_tokens=(3, 9, 40, 120, 300), seed=1):
    rng = np.random.default_rng(seed)
    for n in n_tokens:
        for voice in (0, 5, 13):
            for speed in (0.7, 1.0, 2.0):
                t = np.concatenate([[1], rng.integers(5, 80, n), [6, 2]]).astype(np.int64)[None]
                yield {"tokens": t, "nasal": (rng.random(t.shape) < 0.1).astype(np.int64),
                       "langs": np.full(t.shape, voice, np.int64), "voice": np.array([voice], np.int64),
                       "style": np.array([0], np.int64), "speed": np.array(speed, np.float32),
                       "pitch_shift": np.array(0.0, np.float32), "pitch_range": np.array(1.0, np.float32)}


def compare(src, dst, exact=True):
    import onnxruntime as ort
    a = ort.InferenceSession(build_tinyvoca.seeded(src, dst + ".a.tmp"), providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(build_tinyvoca.seeded(dst, dst + ".b.tmp"), providers=["CPUExecutionProvider"])
    worst, runs = 0.0, 0
    for f in feeds():
        ya, yb = a.run(None, f), b.run(None, f)
        assert ya[0].shape == yb[0].shape, (f["tokens"].shape, ya[0].shape, yb[0].shape)
        worst = max(worst, float(np.abs(ya[0] - yb[0]).max()))
        runs += 1
    os.remove(dst + ".a.tmp")
    os.remove(dst + ".b.tmp")
    print(f"{runs} runs, audio max difference {worst:.2e}")
    if exact:
        assert worst == 0.0
    return worst


def frontend(f, lang):
    """The model's eSpeak front end as data: the tables TinyIndic.java reads."""
    join = sorted({"tʃ", "dʒ", "ts", "dz"} | set(f.INDIC_SPLIT) | set(f.ENGLISH_SPLIT)
                  | {k for k in f.ENGLISH_CANON if len(k) > 1}, key=len, reverse=True)
    own = VOWELS.get(lang, {"canon": {}, "split": {}})
    join = sorted(join + [k for k in own["split"] if k not in join], key=len, reverse=True)
    return {"language": f.LANG_TO_ID[lang], "first_phone": len(f.SPECIALS) + len(f.PUNCTUATION), "join": join, "canon": {**f.INDIC_CANON, **own["canon"]},
            "split": {**{k: list(v) for k, v in f.INDIC_SPLIT.items()}, **own["split"]}, "map": f.PHONE_MAP,
            "fix": f.LANG_FIX.get(lang, {})}


def id_map(f):
    special = {f.PAD: "_", f.BOS: "^", f.EOS: "$"}
    return {special.get(s, s): [i] for s, i in f.SYMBOL_TO_ID.items()}


def key(lang):
    return f"{LANGUAGE[lang][0]}-tiny_voca_indic-medium"


def config(f, lang):
    code, native, english = LANGUAGE[lang]
    return {
        "audio": {"sample_rate": 24000, "quality": "medium"},
        "espeak": {"voice": ESPEAK.get(lang, lang)},
        "inference": {"noise_scale": 0.667, "length_scale": 1, "noise_w": 0.8},
        "phoneme_type": "tiny_voca",
        "phoneme_map": {},
        "phoneme_id_map": id_map(f),
        "num_symbols": len(f.SYMBOL_TO_ID),
        "num_speakers": 1,
        "speaker_id_map": {},
        "default_speaker_id": VOICES.index(lang),
        "piper_version": "1.0.0",
        "language": {"code": code, "family": lang, "region": code.split("_")[1], "name_native": native,
                     "name_english": english, "country_english": "Pakistan" if code.endswith("PK") else "India"},
        "dataset": "tiny_voca_indic",
        "tiny_voca": {"stress": False, "indic": frontend(f, lang)},
    }


def split_phones(word, join):
    out, i = [], 0
    while i < len(word):
        k = next((k for k in join if word.startswith(k, i)), None)
        tok = k if k else word[i]
        i += len(tok)
        while i < len(word) and (word[i] in MARKS or 0x300 <= ord(word[i]) < 0x370):
            tok += word[i]
            i += 1
        out.append(tok)
    return out


def tokenize(ipa, cfg, f):
    """TinyIndic.ids as (ids, nasal): a chunk's eSpeak IPA -> the model's phones. Punctuation
    eSpeak leaves at a word's end is kept as the model's mark; the chunk closes with one."""
    ind = cfg["tiny_voca"]["indic"]
    f.INDIC_CANON, f.INDIC_SPLIT = ind["canon"], {k: tuple(v) for k, v in ind["split"].items()}   # Manipuri and Sindhi have their own
    sym_ids = {k: v[0] for k, v in cfg["phoneme_id_map"].items()}
    fix = ind["fix"]
    sym, nas = ["^"], [0]
    for word in ipa.split():
        core = word.strip(",.?!;:\"'()—…")
        tail = [c for c in word[len(word.rstrip(",.?!;:")):] if c in ",.?!;:"]
        phones = f.canon_espeak(split_phones(core, ind["join"])) if core else []
        phones = [(fix.get(p, p), n) for p, n in phones]
        if phones:
            if sym[-1] in f.PHONE_SET or sym[-1] == "<unk>":   # as the model's front end: no gap after a mark
                sym.append("<sp>"); nas.append(0)
            for p, n in phones:
                sym.append(p if p in f.PHONE_SET else "<unk>"); nas.append(int(bool(n)))
        if tail and sym[-1] not in ("^", tail[0]):
            sym.append(tail[0]); nas.append(0)
    if sym[-1] not in (",", ".", "?", "!", ";", ":"):
        sym.append("."); nas.append(0)
    sym.append("$"); nas.append(0)
    return [sym_ids[s] for s in sym], nas


def configs(repo, langs, out):
    f = fe(repo)
    os.makedirs(out, exist_ok=True)
    for lang in langs:
        with open(os.path.join(out, key(lang) + ".onnx.json"), "w", encoding="utf-8", newline="\n") as fh:
            json.dump(config(f, lang), fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        print("config", key(lang))


def main(src, repo, langs):
    f = fe(repo)
    os.makedirs(OUT, exist_ok=True)
    rewritten = os.path.join(OUT, "rewritten.tmp.onnx")
    out = os.path.join(OUT, MODEL)
    convert(src, rewritten)
    compare(src, rewritten, exact=True)
    build_small.quantize(rewritten, out, matmul=True)
    os.remove(rewritten)
    build_tinyvoca.check_ops(out)
    print(f"{MODEL}: {os.path.getsize(src) // 1024} -> {os.path.getsize(out) // 1024} KB")
    configs(repo, langs, OUT)


if __name__ == "__main__":
    if sys.argv[1] == "--configs":   # languages added to the released model: REPO [langs] -> work/tinyindic-v2/
        configs(sys.argv[2], sys.argv[3:] or ["or", "sd", "mni"], OUT.replace("tinyindic-v1", "tinyindic-v2"))
        sys.exit()
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or ["hi", "te", "ta", "kn", "ml", "gu", "mr", "pa"])
