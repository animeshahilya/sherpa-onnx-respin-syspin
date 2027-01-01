#!/usr/bin/env python3
"""Stages release community-v4: clean-license, eSpeak-compatible tiny-voca voices from TinyVocaAndroid (v1.7.0).

  python build_community4.py SOURCES [MODEL...]    # -> work/community-v4/, work/community-v4-catalog_patch.json

Every model uses tiny-voca's standard 6 inputs (tokens, stress, voice, speed, pitch_shift, pitch_range)
and outputs (audio, durations), reads this fork's own eSpeak NG IPA, has missing slim-ORT operators
rewritten exactly (verified seeded against the original), INT8 weights, fast DFT folding, shared
Fourier tables, and passes check_ops against android/tools/ort-voices/voices_ops.config.
"""
import hashlib
import json
import os
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort

import build_community as c1
import build_community2 as c2
import build_small
import build_tinyru
import build_tinyvoca
import fast_tinyvoca
import short_pause
import small_tinyvoca
from build_tinyvoca import const, node

RELEASE = "community-v4"
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "work", RELEASE)
OPS = os.path.join(HERE, "..", "espeak-ng", "android", "tools", "ort-voices", "voices_ops.config")
URL = c1.URL

LANG = {
    "en_US": ("English", "English", "United States"),
    "ru_RU": ("Русский", "Russian", "Russia"),
    "pl_PL": ("Polski", "Polish", "Poland"),
    "nl_NL": ("Nederlands", "Dutch", "Netherlands"),
    "fi_FI": ("Suomi", "Finnish", "Finland"),
    "es_ES": ("Español", "Spanish", "Spain"),
    "es_US": ("Español", "Spanish", "United States"),
    "es_MX": ("Español", "Spanish", "Mexico"),
    "tr_TR": ("Türkçe", "Turkish", "Turkey"),
    "uz_UZ": ("Oʻzbekcha", "Uzbek", "Uzbekistan"),
}

EN_FALLBACK = {"r": "ɹ", "x": "k", "ç": "k", "ɬ": "l", "ʲ": "j", "ɑ": "ɑː", "e": "eɪ", "u": "uː"}

PL_REPLACE = {
    "tʃ": "tʂ", "dʒ": "dʐ", "ʃ": "ʂ", "ʒ": "ʐ", "ɡ": "ɡ", "g": "ɡ",
    "pʲ": "pj", "bʲ": "bj", "fʲ": "fj", "vʲ": "vj", "mʲ": "mj",
    "kʲ": "c", "ɡʲ": "ɟ", "gʲ": "ɟ", "nʲ": "ɲ", "sʲ": "ɕ", "zʲ": "ʑ",
    "ʲ": "j", "e": "ɛ", "o": "ɔ", "ɪ": "i", "ʊ": "u", "ɑ": "a", "æ": "ɛ",
    "ə": "ɨ", "ɐ": "a", "ɾ": "r", "ɹ": "r", "ɫ": "w", "ˌ": "", "ː": "",
}

NL_FALLBACK = {
    "r": "r", "ɻ": "r", "ʁ": "r", "ɹ": "r", "ɾ": "r", "ç": "x", "g": "ɣ", "ɲ": "n",
    "e": "eː", "o": "oː", "a": "ɑ", "œ": "øː", "θ": "s", "ð": "z",
    "ɒ": "ɔ", "ʌ": "ɵ", "æ": "ɛ", "ʊ": "u", "ː": "",
}

NL_REPLACE = {
    "ɑu": "ʌʊ", "ou": "ʌʊ", "ɛi": "ɛɪ", "eə": "ɛːr", "ɜː": "øː",
    "aɪə": "aɪə", "aʊə": "aʊə", "əl": "əl", "n̩": "ən", "ɚ": "ər",
    "ɔːɹ": "ɔːr", "ɑːɹ": "aːr", "tʲ": "tj", "dʲ": "dj", "nʲ": "nj",
    "sʲ": "sj", "lʲ": "lj", "kʲ": "kj", "pʲ": "pj", "bʲ": "bj", "mʲ": "mj",
    "ts": "ts", "dz": "dz", "ˌ": "",
}

FI_REPLACE = {
    "ai": "ai", "ei": "ei", "oi": "oi", "ui": "ui", "yi": "yi",
    "æi": "æi", "øi": "øi", "au": "au", "eu": "eu", "iu": "iu",
    "ou": "ou", "ey": "ey", "iy": "iy", "æy": "æy", "øy": "øy",
    "ie": "ie", "uo": "uo", "yø": "yø",
    "ɑ̃": "aː", "ɔ̃": "oː", "ɛ̃": "eː", "ɛː": "eː", "œː": "øː",
    "bː": "b", "dː": "d", "ɡː": "ɡ", "gː": "ɡ",
    "sː": "ss", "lː": "ll", "mː": "mm", "nː": "nn", "rː": "rr", "ŋː": "ŋŋ",
    "fː": "ff", "vː": "vv", "hː": "hh", "jː": "jj",
    "tʃː": "tːʃ", "əʊ": "ou", "eə": "ea", "ɪə": "ia", "ʊə": "ua",
}
FI_FALLBACK = {
    "ɑ": "a", "ɒ": "o", "œ": "ø", "ɜ": "ø", "ʉ": "y", "ʏ": "y",
    "g": "ɡ", "q": "k", "x": "k", "ç": "h", "β": "v", "ʋ": "v", "ɣ": "ɡ",
    "ɻ": "r", "ʁ": "r", "ɬ": "l", "ɫ": "l", "ɲ": "n", "ʎ": "l",
}

ES_419_REPLACE = {
    "g": "ɡ", "t͡ʃ": "tʃ", "d͡ʒ": "dʒ", "t͡s": "ts",
    "pː": "p", "tː": "t", "kː": "k", "bː": "b", "dː": "d",
    "nː": "n", "mː": "m", "lː": "l", "sː": "s",
    "oɪ": "oɪ", "ɪ": "i", "ˌ": "", "ː": "",
}
ES_MX_REPLACE = {"ɡ": "ɡ", "g": "ɡ", "ɪ": "i", "ˌ": ""}
ES_ES_REPLACE = {"g": "ɡ", "ɪ": "i", "ʊ": "u", "dʒ": "tʃ", "z": "s", "ˌ": "", "ː": ""}

TR_ZERRE_REPLACE = {
    "ɡ": "g", "ɯɯɯ": "ɯː", "ɯɯ": "ɯː",
    "ɛ": "e", "æ": "e", "ɪ": "i", "ɔ": "o", "ʊ": "u",
    "ə": "a", "ʌ": "a", "ɐ": "a", "ɜ": "e", "ɨ": "ɯ",
    "ʏ": "y", "ɑ": "a", "ɒ": "a", "ɵ": "œ",
    "ɹ": "ɾ", "ʀ": "ɾ", "θ": "t", "ð": "d", "ɣ": "g", "x": "h", "q": "k",
    "β": "v", "ʋ": "v", "ɸ": "f", "ʂ": "ʃ", "ʐ": "ʒ",
    "pʰ": "p", "tʰ": "t", "kʰ": "k", "cʰ": "c", "tʃʰ": "tʃ",
    "ʎ": "lj", "ɬ": "l", "ts": "ts", "dz": "dz",
}

UZ_REPLACE = dict(c2.UZ)

# out_model_name -> spec
MODELS = {
    # English (exact 76-symbol en-us inventory; en-fiato adds 3 unused emotion tokens)
    "en-fiato": dict(
        src="en-fiato", locale="en_US", espeak="en-us",
        source="cfahlgren1/fiato", license="Apache-2.0",
        replace={}, fallback=EN_FALLBACK, stress=True,
        voices=[("F1", "tiny_voca_fiato_f"), ("M1", "tiny_voca_fiato_m")],
    ),
    "en-parlando": dict(
        src="en-parlando", locale="en_US", espeak="en-us",
        source="DanielSuncost/parlando-5m (neutral style)", license="Apache-2.0",
        replace={}, fallback=EN_FALLBACK, stress=True,
        voices=[("EN_F1", "tiny_voca_parlando_f1"), ("EN_F2", "tiny_voca_parlando_f2"), ("EN_M1", "tiny_voca_parlando_m1")],
    ),
    "en-heart": dict(
        src="en-heart", locale="en_US", espeak="en-us",
        source="feworker/tiny-voca", license="Apache-2.0",
        replace={}, fallback=EN_FALLBACK, stress=True,
        voices=[("AF_HEART", "tiny_voca_heart")],
    ),
    "en-fenrir": dict(
        src="en-fenrir", locale="en_US", espeak="en-us",
        source="feworker/tiny-voca", license="Apache-2.0",
        replace={}, fallback=EN_FALLBACK, stress=True,
        voices=[("AM_FENRIR", "tiny_voca_fenrir")],
    ),
    "en-lj": dict(
        src="en-lj", locale="en_US", espeak="en-us",
        source="narendrati-ml/awaaz-lite (LJ Speech, public domain)", license="Apache-2.0",
        replace={}, fallback=EN_FALLBACK, stress=True,
        voices=[("LJ", "tiny_voca_lj")],
    ),
    "en-mx1": dict(
        src="en-mx1", locale="en_US", espeak="en-us",
        source="larsboesen-prog/tiny-speech (designed voice)", license="Apache-2.0",
        replace={}, fallback=EN_FALLBACK, stress=True,
        voices=[("MX1", "tiny_voca_mx1")],
    ),
    "en-sarah": dict(
        src="en-sarah", locale="en_US", espeak="en-us",
        source="RustyDrops/esp32s3-tts", license="Apache-2.0",
        replace={}, fallback=EN_FALLBACK, stress=True,
        voices=[("sarah", "tiny_voca_sarah")],
    ),
    # Russian (exact 61-symbol tiny-voca-ru inventory)
    "ru-elena-soboleva": dict(
        src="ru-elena-soboleva", locale="ru_RU", espeak="ru",
        source="Smit-TV/TinyVocaAndroid (RHVoice recordings with permission)", license="GPL-3.0",
        replace=dict(build_tinyru.REPLACE), fallback={}, stress=True,
        voices=[("elena-soboleva", "tiny_voca_elena_soboleva")],
    ),
    # Polish (0 tiny-voca voices before!)
    "pl-glosy2": dict(
        src="pl-glosy2", locale="pl_PL", espeak="pl",
        source="Damaon/slyszeglosy-v2", license="Apache-2.0",
        replace=PL_REPLACE, fallback={}, stress=True,
        voices=[("MC", "tiny_voca_mc")],
    ),
    "pl-glosy2-cv": dict(
        src="pl-glosy2-cv", locale="pl_PL", espeak="pl",
        source="Damaon/slyszeglosy-v2-glosy (Mozilla Common Voice, CC0)", license="Apache-2.0",
        replace=PL_REPLACE, fallback={}, stress=True,
        voices=[
            ("agata", "tiny_voca_agata"), ("bogna", "tiny_voca_bogna"),
            ("celina", "tiny_voca_celina"), ("daria", "tiny_voca_daria"),
            ("ewa", "tiny_voca_ewa"), ("fela", "tiny_voca_fela"),
            ("gosia", "tiny_voca_gosia"), ("zosia", "tiny_voca_zosia"),
            ("iza", "tiny_voca_iza"), ("jola", "tiny_voca_jola"),
        ],
    ),
    "pl-mikolai": dict(
        src="pl-mikolai", locale="pl_PL", espeak="pl",
        source="cpral/MikolAI-Tyci-Tyci-4.53M-0.3-Polish-PL-TTS", license="OpenMDW-1.1",
        replace=PL_REPLACE, fallback={}, stress=True,
        voices=[("poziomka, male", "tiny_voca_poziomka")],
    ),
    # Dutch (0 tiny-voca voices before!)
    "nl-dennis": dict(
        src="nl-dennis", locale="nl_NL", espeak="nl",
        source="dennismaij/tiny-voca-multilingual", license="Apache-2.0",
        replace=NL_REPLACE, fallback=NL_FALLBACK, stress=True,
        voices=[("F2", "tiny_voca_f"), ("M2", "tiny_voca_m")],
    ),
    # Finnish (0 tiny-voca voices before!)
    "fi-tinyvoca": dict(
        src="fi-tinyvoca-neural", locale="fi_FI", espeak="fi",
        source="Zokker1/tiny-voca-fi-v4", license="Apache-2.0",
        replace=FI_REPLACE, fallback=FI_FALLBACK, stress=True,
        voices=[("M2", "tiny_voca_m")],  # F2 is hoarse, in the maker's file too
    ),
    # Spanish
    "es-minivoz": dict(
        src="es-minivoz", locale="es_ES", espeak="es",
        source="ElMariones/mini-voz", license="Apache-2.0",
        replace=ES_ES_REPLACE, fallback={}, stress=True,
        voices=[("F1", "tiny_voca_mv_f1"), ("F2", "tiny_voca_mv_f2"), ("M1", "tiny_voca_mv_m1"), ("M2", "tiny_voca_mv_m2")],
    ),
    "es-419": dict(
        src="es-419", locale="es_US", espeak="es-419",
        source="EmmanuelRiveros/tiny-voca-es-419", license="Apache-2.0",
        replace=ES_419_REPLACE, fallback={}, stress=True,
        voices=[("F2", "tiny_voca_latam_f")],
    ),
    "es-mx1": dict(
        src="es-mx1", locale="es_MX", espeak="es-419",
        source="larsboesen-prog/tiny-speech (designed voice)", license="Apache-2.0",
        replace=ES_MX_REPLACE, fallback=EN_FALLBACK, stress=True,
        voices=[("MX1", "tiny_voca_mx1")],
    ),
    # Turkish
    "tr-zerre": dict(
        src="tr-zerre", locale="tr_TR", espeak="tr",
        source="erkint/zerre-tts", license="Apache-2.0",
        replace=TR_ZERRE_REPLACE, fallback={}, stress=True,
        voices=[("MK", "tiny_voca_zerre_a"), ("NK", "tiny_voca_zerre_b")],
    ),
    # Uzbek
    "uz-lumo": dict(
        src="uz-lumo", locale="uz_UZ", espeak="uz",
        source="repli-ai/lumo-uzbek-tts (Basyra Agent)", license="Apache-2.0",
        replace=UZ_REPLACE, fallback={}, stress=True,
        voices=[("jasur", "tiny_voca_lumo_jasur"), ("nilufar", "tiny_voca_lumo_nilufar"),
                ("madina", "tiny_voca_lumo_madina"), ("bekzod", "tiny_voca_lumo_bekzod")],
    ),
    "uz-navoiy": dict(
        src="uz-tinyvoca", locale="uz_UZ", espeak="uz",
        source="Inomjonov/tiny-voca-uzbek-navoiy", license="Apache-2.0",
        replace=UZ_REPLACE, fallback={}, stress=True,
        voices=[("M2", "tiny_voca_navoiy_m")],
    ),
}


def rewrite_node(n):
    if n.op_type == "ScatterElements":
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        assert attrs.get("axis", 0) == 1 and attrs.get("reduction", b"none") == b"add", attrs
        nodes, base, out = [], n.name or n.output[0], n.output[0]
        data, indices, updates = n.input[0], n.input[1], n.input[2]
        shape_d = node(nodes, "Shape", [data], base)
        length = node(nodes, "Gather", [shape_d, const(nodes, 1, np.int64)], base, axis=0)
        rng = node(nodes, "Range", [const(nodes, 0, np.int64), length, const(nodes, 1, np.int64)], base)
        grid = node(nodes, "Unsqueeze", [rng, const(nodes, [0, 2], np.int64)], base)
        idx_u = node(nodes, "Unsqueeze", [indices, const(nodes, [1], np.int64)], base)
        upd_u = node(nodes, "Unsqueeze", [updates, const(nodes, [1], np.int64)], base)
        eq = node(nodes, "Cast", [node(nodes, "Equal", [grid, idx_u], base)], base, to=TensorProto.INT64)
        scaled = node(nodes, "Mul", [eq, upd_u], base)
        red = node(nodes, "ReduceSum", [scaled, const(nodes, [2], np.int64)], base, keepdims=0)
        nodes.append(helper.make_node("Add", [data, red], [out], name=base))
        return nodes
    if n.op_type == "ReduceMin":
        # Exact: min(x) == -max(-x); slim ORT has ReduceMax, not ReduceMin.
        nodes, base, out = [], n.name or n.output[0], n.output[0]
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        neg_x = node(nodes, "Neg", [n.input[0]], base)
        rm = node(nodes, "ReduceMax", [neg_x, *n.input[1:]], base, **attrs)
        nodes.append(helper.make_node("Neg", [rm], [out], name=base))
        return nodes
    if n.op_type == "AveragePool":
        a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
        k = a["kernel_shape"][0]
        pads = a.get("pads", [0, 0])
        assert a.get("strides", [1]) == [1], a
        nodes, base, out = [], n.name or n.output[0], n.output[0]
        x = n.input[0]
        ax = const(nodes, [2], np.int64)
        if any(pads):
            assert pads == [k // 2, k // 2] and a.get("count_include_pad", 0) == 1, a
            src_x = node(nodes, "Pad", [x, const(nodes, [0, 0, k // 2, 0, 0, k // 2], np.int64)], base)
        else:
            src_x = x
        total = None
        for s in range(k):
            e = s - (k - 1)
            end_val = e if e < 0 else np.iinfo(np.int64).max
            part = node(nodes, "Slice", [src_x, const(nodes, [s], np.int64), const(nodes, [end_val], np.int64), ax], base)
            total = part if total is None else node(nodes, "Add", [total, part], base)
        nodes.append(helper.make_node("Div", [total, const(nodes, float(k), np.float32)], [out], name=base))
        return nodes
    return build_tinyvoca.rewrite(n)


def rewrite_model(src, dst):
    m = onnx.load(src)
    # Fold fp16 weight upcasts if present (e.g. en-parlando)
    build_small._fold_upcasts(m)
    out_nodes, changed = [], 0
    for n in m.graph.node:
        repl = rewrite_node(n)
        out_nodes.extend(repl if repl is not None else [n])
        changed += repl is not None
    del m.graph.node[:]
    m.graph.node.extend(out_nodes)

    made = {o: nd for nd in m.graph.node for o in nd.output}
    gelu_in = {
        made[made[nd.input[0]].input[0]].output[0]
        for nd in m.graph.node
        if nd.op_type == "Erf"
        and made.get(nd.input[0]) is not None
        and made[nd.input[0]].op_type == "Div"
        and made[nd.input[0]].input[0] in made
    }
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
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    return changed, reshaped


def verify_equiv(orig_path, rew_path, vocab_size, num_speakers):
    with tempfile.TemporaryDirectory() as td:
        for tag, src in (("orig", orig_path), ("rew", rew_path)):
            m = onnx.load(src)
            for n in m.graph.node:
                if n.op_type == "RandomNormalLike" and not any(a.name == "seed" for a in n.attribute):
                    n.attribute.append(helper.make_attribute("seed", 1.0))
            onnx.save(m, os.path.join(td, tag + ".onnx"))
        a = ort.InferenceSession(os.path.join(td, "orig.onnx"), providers=["CPUExecutionProvider"])
        b = ort.InferenceSession(os.path.join(td, "rew.onnx"), providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(11)
        worst = 0.0
        for n in (5, 18, 60):
            t = rng.integers(5, vocab_size, size=(1, n)).astype(np.int64)
            t[0, 0], t[0, -1] = 1, 2
            feeds = {
                "tokens": t,
                "stress": rng.integers(0, 3, size=(1, n)).astype(np.int64),
                "voice": np.array([n % num_speakers], np.int64),
                "speed": np.array([1.0], np.float32),
                "pitch_shift": np.array([0.0], np.float32),
                "pitch_range": np.array([1.0], np.float32),
            }
            xa, da = a.run(None, feeds)
            xb, db = b.run(None, feeds)
            assert (da == db).all() and xa.shape == xb.shape, (n, da.shape, db.shape, xa.shape, xb.shape)
            worst = max(worst, float(np.abs(xa - xb).max()))
        assert worst < 5e-4, f"max diff too large: {worst}"
        return worst


def md5_entry(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return {"size_bytes": os.path.getsize(path), "md5_digest": h.hexdigest()}


def make_notice():
    lines = [
        "community-v4: clean-license, eSpeak-compatible tiny-voca voices from TinyVocaAndroid v1.7.0",
        "(weights stored as INT8, missing slim-ORT operators rewritten, Fourier tables shared).",
        "",
    ]
    for name, spec in MODELS.items():
        lines.append(f"{name + '.onnx':26s} {spec['source']} ({spec['license']})")
    lines.append("")
    lines.append("All are based on tiny-voca (https://github.com/n4ze3m/tiny-voca, Apache-2.0).")
    lines.append("Voices are synthetic: label generated speech where required.")
    return "\n".join(lines) + "\n"


def main(src_root, only):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "NOTICE.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(make_notice())
    patch_path = os.path.join(HERE, "work", f"{RELEASE}-catalog_patch.json")
    patch = json.load(open(patch_path, encoding="utf-8")) if only and os.path.exists(patch_path) else {}

    for mname, spec in MODELS.items():
        if only and mname not in only:
            continue
        folder = os.path.join(src_root, spec["src"])
        raw = os.path.join(folder, "model.onnx")
        cfg_src = os.path.join(folder, "model.json")
        meta = json.load(open(cfg_src, encoding="utf-8"))
        symbols = meta.get("symbols") or sorted(meta["vocab"], key=meta["vocab"].get)
        voices_meta = meta.get("voices") or meta.get("speakers")
        out_onnx = os.path.join(OUT, f"{mname}.onnx")

        if not os.path.exists(out_onnx):
            with tempfile.TemporaryDirectory() as td:
                rew = os.path.join(td, "rew.onnx")
                short = os.path.join(td, "short.onnx")
                q = os.path.join(td, "q.onnx")
                fast_p = os.path.join(td, "fast.onnx")
                changed, reshaped = rewrite_model(raw, rew)
                worst = verify_equiv(raw, rew, len(symbols), len(voices_meta))
                m = onnx.load(rew)
                short_pause.shorten(m.graph, "durations", 4, 4)
                onnx.save(m, short)
                build_small.quantize(short, q, matmul=True)
                try:
                    fast_tinyvoca.fast(q, fast_p)
                    small_tinyvoca.small(fast_p, out_onnx)
                    opt_tag = "fast+small"
                except Exception as e:
                    try:
                        small_tinyvoca.small(q, out_onnx)
                        opt_tag = f"small (no fast: {e})"
                    except Exception as e2:
                        import shutil
                        shutil.copyfile(q, out_onnx)
                        opt_tag = f"quant-only ({e2})"
                build_tinyvoca.check_ops(out_onnx, OPS)
                print(
                    f"OK {mname:20s} | {os.path.getsize(raw)/1048576:4.1f} -> {os.path.getsize(out_onnx)/1048576:4.1f} MB "
                    f"| rew={changed} gelu={reshaped} diff={worst:.1e} | {opt_tag}",
                    flush=True,
                )
        else:
            print(f"SKIP {mname} (already built)", flush=True)

        ids = {s: [i] for i, s in reversed(list(enumerate(symbols)))}
        ids.update({"_": [ids["<pad>"][0]], "^": [ids["<bos>"][0]], "$": [ids["<eos>"][0]]})
        ids = dict(sorted(ids.items(), key=lambda kv: kv[1]))
        locale = spec["locale"]
        native, english, country = LANG[locale]
        model_info = md5_entry(out_onnx)

        for v_raw, short_name in spec["voices"]:
            idx = voices_meta.index(v_raw)
            key = f"{locale}-{short_name}-medium"
            cfg = {
                "audio": {"sample_rate": meta["sample_rate"], "quality": "medium"},
                "espeak": {"voice": spec["espeak"]},
                "language": {
                    "code": locale, "family": locale[:2], "region": locale[3:],
                    "name_native": native, "name_english": english, "country_english": country,
                },
                "dataset": short_name,
                "phoneme_type": "tiny_voca",
                "phoneme_id_map": ids,
                "num_symbols": len(symbols),
                "num_speakers": 1,
                "speaker_id_map": {},
                "default_speaker_id": idx,
                "hop_length": meta.get("hop") or meta.get("hop_length") or 256,
                "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
                "tiny_voca": {
                    "source": spec["source"].split(" (")[0],
                    "voice": v_raw,
                    "replace": spec["replace"],
                    "fallback": spec["fallback"],
                    "stress": spec["stress"],
                },
            }
            cfg_path = os.path.join(OUT, f"{key}.onnx.json")
            with open(cfg_path, "w", encoding="utf-8", newline="\n") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=1)
                f.write("\n")
            patch[key] = {
                "key": key,
                "name": short_name,
                "language": cfg["language"],
                "quality": "medium",
                "num_speakers": 1,
                "base_url": URL,
                "source": spec["source"],
                "license": spec["license"],
                "files": {
                    f"{RELEASE}/{mname}.onnx": model_info,
                    f"{RELEASE}/{key}.onnx.json": md5_entry(cfg_path),
                },
            }

    with open(patch_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(patch, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"Wrote {len(patch)} catalog entries to {patch_path}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
