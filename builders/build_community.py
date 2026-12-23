#!/usr/bin/env python3
"""Stages release community-v1: tiny-voca voices for Persian, Italian, Vietnamese and Japanese (2026-12-23).

  python build_community.py SOURCES      # -> work/community-v1/, and catalog_patch.json beside it

SOURCES holds the pinned downloads: fa/ (cyberali32112/tiny-ava), it/ (OfficinePixel/vocina v1.0)
vi/ (datmt24/pocket-voices) and gja/ (gachimoto/tiny-voca-ja). Weights INT8, graphs through fast_tinyvoca.py where it applies.
The first three read the app's own eSpeak IPA; Japanese reads with work/ja-v1/japanese.dic
(build_japanese_dict.py), which travels beside its voices. Vietnamese adds a "tones" table to its config: the
second value per token is tone * 4 + place in the syllable (0 onset, 1 vowel, 2 coda, 3 none),
and vietnamese() gives its graph tiny-voca's inputs, so the app runs it like any other.
"""
import hashlib
import json
import os
import shutil
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

import build_small
import build_tinyvoca
import fast_tinyvoca

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "work", "community-v1")
RELEASE = "community-v1"
DICT = os.path.join(HERE, "work", "ja-v1", "japanese.dic")
URL = "https://github.com/animeshahilya/sherpa-onnx-respin-syspin/releases/download/"
OPS = os.path.join(HERE, "..", "espeak-ng", "android", "tools", "ort-voices", "voices_ops.config")
LANG = {"fa_IR": ("فارسی", "Farsi", "Iran"), "it_IT": ("Italiano", "Italian", "Italy"),
        "vi_VN": ("Tiếng Việt", "Vietnamese", "Vietnam"), "ja_JP": ("日本語", "Japanese", "Japan")}

FA = {"ɑː": "ɑ", "iː": "i", "uː": "u", "aː": "ɑ", "æ": "a", "ɛ": "e", "ɔ": "o", "ɹ": "r", "ɾ": "r", "ɢ": "q", "χ": "x",
      "w": "v", "1": ""}


def italian():
    """The model writes long consonants twice, ɲ ʎ ʃ ts long between vowels, glides as j and w."""
    r = {"ɪ": "i", "ʊ": "u", "ɾ": "r", "̪": "", "tːʃ": "tʃtʃ", "tʃː": "tʃtʃ", "dːʒ": "dʒdʒ", "dʒː": "dʒdʒ", "tsː": "tsts",
         "tːs": "tsts", "dzː": "dzdz", "dːz": "dzdz", "nk": "ŋk", "nɡ": "ŋɡ", "nˈk": "ŋˈk", "nˈɡ": "ŋˈɡ"}
    r.update({c + "ː": c + c for c in "pbtdkɡfvszlmnrɲʎʃ"})
    norm = {"ɪ": "i", "ʊ": "u"}
    for v in "aeɛioɔuɪʊ":
        for c in "ɲʎʃ":
            for s in ("", "ˈ", "ˌ"):
                r[v + s + c] = r[v + s + c + "ː"] = r[v + s + c + c] = norm.get(v, v) + s + c + c
        if v not in "iɪ":
            r["i" + "ˈ" + v] = r["ɪˈ" + v] = "jˈ" + norm.get(v, v)
        if v not in "uʊ":
            r["ʊˈ" + v] = r["uˈ" + v] = "wˈ" + norm.get(v, v)
        for w in "oa":
            r[v + "tsiˈ" + w] = r[v + "tsɪˈ" + w] = norm.get(v, v) + "tstsjˈ" + w
    return r


VI_TONES = {"1": 1, "2": 2, "ɜ": 3, "4": 4, "5": 5, "6": 6, "7": 1}
VI = {"t̪": "t", "tʃ": "tɕ", "t": "tʰ", "ɗ": "d", "e-": "ɛ", "iɛ": "iə", "yə": "ɯə", "y": "ɯ", "əɪ": "əj", "əː": "ɤ", "ʊ": "u",
      "iɛc": "iək", "yəc": "ɯək", "uəc": "uək", "uc": "uk", "yc": "ɯk", "yɔ": "ɯw", "aːc": "aːk", "ac": "ak", "əc": "ək", "ɛc": "ɛk",
      "uo": "uə", "wiaː": "wiə",
      # English words and letter names
      "ɜː": "ɤ", "iː": "i", "uː": "u", "ɔː": "ɔ", "ɑː": "aː", "aɪ": "aːj", "aʊ": "aːw", "eɪ": "ej", "oʊ": "əw", "əʊ": "əw",
      "ɔɪ": "ɔj", "ɪ": "i", "æ": "ɛ", "ʌ": "ə", "ɐ": "ə", "ɑ": "aː", "ɒ": "ɔ", "ʃ": "s", "ʒ": "z", "dʒ": "z", "ʐ": "z", "ð": "z",
      "θ": "tʰ", "ɹ": "z", "r": "z", "ɡ": "ɣ", "ɾ": "t", "ɚ": "ɤ"}
VI_SYMBOLS = ["<pad>", "<bos>", "<eos>", "<sp>", ",", ".", "?", "!", ";", ":", "—", "b", "m", "f", "v", "t", "tʰ", "d", "n", "l",
              "s", "z", "tɕ", "ɲ", "k", "x", "ɣ", "ŋ", "h", "p", "i", "e", "ɛ", "ɯ", "ɤ", "ə", "aː", "a", "u", "o", "ɔ", "iə", "ɯə",
              "uə", "w", "j", "c"]
# model -> (file, symbols file, eSpeak voice, source, licence, replace, {voice in the model: (index, name in the app)})
MODELS = {
    "tiny-ava-fa": ("fa/onnx/tiny-ava-v2.onnx", "fa/onnx/tiny-ava-v2.json", "fa", "cyberali32112/tiny-ava v2", "CC BY 4.0", FA,
                    {"mana": (2, "fa_IR-tiny_ava_mana"), "parisa": (0, "fa_IR-tiny_ava_parisa")}),
    "vocina-it": ("it/vocina.onnx", "it/vocina.json", "it", "OfficinePixel/vocina (trained on synthetic speech)", "Apache-2.0", italian(),
                  {"I1": (0, "it_IT-tiny_voca_f"), "I2": (1, "it_IT-tiny_voca_m")}),
    "tiny-voca-vi": ("vi/onnx/vi/tiny-voca-vi-v0.2.4-hnvocos-fp16.onnx", None, "vi", "datmt24/pocket-voices v0.2.4 (trained on synthetic speech)",
                     "Apache-2.0", VI, {"female": (1, "vi_VN-tiny_voca_f"), "male": (0, "vi_VN-tiny_voca_m")}),
    "tiny-voca-vi-quynh-anh": ("vi/onnx/vi/tiny-voca-vi-v0.2.1-hnvocos-fp16.onnx", None, "vi",
                               "datmt24/pocket-voices v0.2.1 (trained on synthetic speech)", "Apache-2.0", VI,
                               {"quynh_anh": (1, "vi_VN-tiny_voca_quynh_anh")}),
    "tiny-voca-ja": ("gja/onnx/model.onnx", "gja/config.json", "ja", "gachimoto/tiny-voca-ja (trained on synthetic speech)", "Apache-2.0", {},
                     {"F2": (0, "ja_JP-tiny_voca_f"), "M2": (1, "ja_JP-tiny_voca_m")}),
}


def vietnamese(src, dst):
    """tone_ids and syl_pos out of one packed input; no foreign-word stress and normal pauses."""
    m = onnx.load(src)
    build_small._fold_upcasts(m)
    g = m.graph
    had = {i.name: i for i in g.input}
    names = {"phoneme_ids": "tokens", "voice_id": "voice", "stress": "vi/neutral"}
    for n in g.node:
        n.input[:] = [names.get(x, x) for x in n.input]

    def const(name, value):
        g.initializer.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    const("pause", np.array([1], np.float32))
    pre = [helper.make_node("Div", ["stress", const("vi/4", np.array(4, np.int64))], ["tone_ids"]),
           helper.make_node("Mul", ["tone_ids", "vi/4"], ["vi/tone4"]), helper.make_node("Sub", ["stress", "vi/tone4"], ["syl_pos"])]
    if "stress" in had:
        pre += [helper.make_node("Shape", ["tokens"], ["vi/shape"]),
                helper.make_node("Concat", ["vi/shape", const("vi/3", np.array([3], np.int64))], ["vi/shape3"], axis=0),
                helper.make_node("Expand", [const("vi/row", np.array([[[1, 0, 0]]], np.float32)), "vi/shape3"], ["vi/neutral"])]
    nodes = pre + list(g.node)
    for i, n in enumerate(nodes):
        n.name = n.name or f"vi/{i}"
    del g.node[:]
    g.node.extend(nodes)
    ids = lambda name: helper.make_tensor_value_info(name, TensorProto.INT64, [1, "tokens"])
    ins = [ids("tokens"), ids("stress"), helper.make_tensor_value_info("voice", TensorProto.INT64, [1]), had["speed"], had["pitch_shift"],
           helper.make_tensor_value_info("pitch_range", TensorProto.FLOAT, [1])]
    del g.input[:]
    g.input.extend(ins)
    onnx.checker.check_model(m)
    onnx.save(m, dst)


MARKS = ",.?!;:"


def syllables(w, syms, rep, tones):
    """One eSpeak word -> [[(phone, place)...], tone] per syllable (the app's TinyTonal.java, natural.py)."""
    w = w.replace("ˈ", "").replace("ˌ", "").replace("ɜː", "ɤ")
    plain, at = [], []                      # sounds without tone marks; tones by the length they came after
    for ch in w:
        if ch in tones: at.append((len(plain), tones[ch]))
        else: plain.append(ch)
    plain = "".join(plain)
    rk = sorted(rep, key=len, reverse=True); keys = sorted((s for s in syms if s[0] != "<"), key=len, reverse=True)
    ph, i = [], 0
    while i < len(plain):
        k = next((k for k in rk if plain.startswith(k, i)), None)
        s = rep[k] if k else next((q for q in keys if plain.startswith(q, i)), "")
        j = 0
        while j < len(s):
            q = next((q for q in keys if s.startswith(q, j)), None)
            if q: ph.append((q, i))
            j += len(q) if q else 1
        i += len(k or s) or 1
    vowel = [p[0][0] in "ieɛɯɤəauoɔ" for p in ph]
    out, start = [], 0
    vs = [a for a, v in enumerate(vowel) if v]
    if not vs: return [[[(p, 0) for p, _ in ph], 1]] if ph else []
    for n, v in enumerate(vs):
        if n + 1 < len(vs):                 # the last consonant before the next vowel (and its w) starts that syllable
            end = vs[n + 1]
            if end - 1 > v and ph[end - 1][0] == "w": end -= 1
            if end - 1 > v: end -= 1
        else: end = len(ph)
        lo, hi = ph[v][1], ph[vs[n + 1]][1] if n + 1 < len(vs) else len(plain)
        out.append([[(ph[a][0], 1 if a == v or (a < v and ph[a][0] == "w") else 0 if a < v else 2) for a in range(start, end)],
                    next((t for x, t in at if lo < x <= hi), 1)])
        start = end
    return out


def tokenize(ipa, cfg):
    """A tone language's IPA -> tokens, and tone * 4 + place."""
    n = {k: v[0] for k, v in cfg["phoneme_id_map"].items() if k not in "_^$"}
    tv, t, b, sound, last = cfg["tiny_voca"], [1], [3], False, ""
    for w in ipa.split():
        core = w.rstrip(MARKS)
        for phones, tone in syllables(core, list(n), tv["replace"], tv["tones"]):
            if sound:
                t.append(n["<sp>"])
                b.append(3)
            for p, place in phones:
                t.append(n[p])
                b.append(tone * 4 + place)
            sound, last = True, ""
        mark = w[len(core):len(core) + 1]
        if mark and mark != last and mark in n and len(t) > 1:
            t.append(n[mark])
            b.append(3)
            sound, last = False, mark
    if sound or len(t) == 1:
        t.append(n["."])
        b.append(3)
    return t + [2], b + [3]


NOTICE = """community-v1: small community voices, repackaged for eSpeak NG Advanced
(weights stored as INT8, graphs rewritten; Vietnamese inputs repacked).

tiny-ava-fa.onnx              tiny-ava v2, https://huggingface.co/cyberali32112/tiny-ava, CC BY 4.0
                              (https://creativecommons.org/licenses/by/4.0/)
vocina-it.onnx                Vocina v1.0, https://github.com/OfficinePixel/vocina, Apache-2.0
tiny-voca-vi*.onnx            pocket-voices v0.2.4 and v0.2.1, https://huggingface.co/datmt24/pocket-voices, Apache-2.0
tiny-voca-ja.onnx             tiny-voca-ja, https://huggingface.co/gachimoto/tiny-voca-ja, Apache-2.0
All are based on tiny-voca, https://github.com/n4ze3m/tiny-voca, Apache-2.0
(https://www.apache.org/licenses/LICENSE-2.0).

The voices are synthetic: label what they say as computer-generated where that matters.

japanese.dic                  readings for the Japanese voices, made (reduced to readings, costs and phrasing
                              tables) from the dictionary of pyopenjtalk-plus 0.4.1.post11,
                              https://github.com/tsukumijima/pyopenjtalk-plus: naist-jdic with UniDic words,
                              and kanji readings of the Unihan database. Their licences:

"""


def notices(src):
    """The licence texts japanese.dic must travel with, from the package it was made from."""
    site = os.path.join(src, "..", "v", "Lib", "site-packages")  # the venv build_japanese_dict.py ran in
    info = next(d for d in os.listdir(site) if d.startswith("pyopenjtalk_plus") and d.endswith(".dist-info"))
    files = [os.path.join(site, info, "licenses", "LICENSE.md"), os.path.join(site, "pyopenjtalk", "dictionary", "COPYING")]
    unihan = ("Kanji readings: Unihan Database, Copyright (c) 1991-2025 Unicode, Inc., under the Unicode License v3,\n"
              "https://www.unicode.org/license.txt\n")
    texts = [open(f, encoding="utf-8").read().replace("\n/bAmFru).", "").strip() for f in files]  # a stray line in LICENSE.md
    return NOTICE + "\n\n".join(texts) + "\n\n" + unihan


def companion(name):
    return {"path": f"{RELEASE}/{name}", **entry(name)}


def entry(name):
    b = open(os.path.join(OUT, name), "rb").read()
    return {"size_bytes": len(b), "md5_digest": hashlib.md5(b).hexdigest()}


def main(src):
    os.makedirs(OUT, exist_ok=True)
    patch = {}
    with open(os.path.join(OUT, "NOTICE.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(notices(src))
    shutil.copyfile(DICT, os.path.join(OUT, "japanese.dic"))
    for model, (path, spec, espeak, source, licence, replace, voices) in MODELS.items():
        dst, raw, q = os.path.join(OUT, model + ".onnx"), os.path.join(src, path), os.path.join(src, model + ".q.onnx")
        if not os.path.exists(dst):  # delete a file to build it again
            if spec is None:
                vietnamese(raw, os.path.join(src, model + ".onnx"))
                raw = os.path.join(src, model + ".onnx")
            build_small.quantize(raw, q, matmul=True)
            fast_tinyvoca.fast(q, dst)
            build_tinyvoca.check_ops(dst, OPS)
        symbols = VI_SYMBOLS
        if spec:
            told = json.load(open(os.path.join(src, spec), encoding="utf-8"))
            symbols = told.get("symbols") or sorted(told["vocab"], key=told["vocab"].get)
        ids = {s: [i] for i, s in enumerate(symbols)}
        ids.update({"_": [0], "^": [1], "$": [2]})
        for voice, (index, short) in voices.items():
            key, locale = short + "-medium", short[:5]
            native, english, country = LANG[locale]
            cfg = {"audio": {"sample_rate": 24000, "quality": "medium"}, "espeak": {"voice": espeak},
                   "language": {"code": locale, "family": locale[:2], "region": locale[3:], "name_native": native,
                                "name_english": english, "country_english": country},
                   "dataset": short[6:], "phoneme_type": "tiny_voca", "phoneme_id_map": ids, "num_symbols": len(symbols),
                   "num_speakers": 1, "speaker_id_map": {}, "default_speaker_id": index, "hop_length": 256,
                   "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
                   "tiny_voca": {"source": source.split(" (")[0], "voice": voice, "replace": replace, "fallback": {}, "stress": True,
                                 **({"tones": VI_TONES} if espeak == "vi" else {}),
                                 **({"files": {"japanese.dic": companion("japanese.dic")}} if espeak == "ja" else {})}}
            with open(os.path.join(OUT, key + ".onnx.json"), "w", encoding="utf-8", newline="\n") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=1)
                f.write("\n")
            patch[key] = {"key": key, "name": short[6:], "language": cfg["language"], "quality": "medium", "num_speakers": 1,
                          "base_url": URL, "source": source, "license": licence,
                          "files": {f"{RELEASE}/{n}": entry(n) for n in (model + ".onnx", key + ".onnx.json")},
                          **({"extra_files": {"japanese.dic": entry("japanese.dic")}} if espeak == "ja" else {})}
        print(model, os.path.getsize(raw), "->", os.path.getsize(dst), flush=True)
    with open(os.path.join(src, "catalog_patch.json"), "w", encoding="utf-8") as f:
        json.dump(patch, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main(sys.argv[1])
