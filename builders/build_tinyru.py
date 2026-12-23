#!/usr/bin/env python3
"""tiny-voca-ru (egnch/tiny-voca-ru @40653881, Apache-2.0; vlapky/tiny-voca-ru is a byte-identical copy) for the espeak-ng app.

  python build_tinyru.py MODEL_DIR    (onnx/model.onnx + onnx/model.json from Hugging Face)

Writes work/tinyru-v1/: tiny-voca-ru.onnx (build_tinyvoca's exact operator
rewrites) and one config per voice (F, M). The model learned its own rule-based Russian
IPA (61 symbols: hard/soft pairs, ʂ ʐ ɕ tɕ ts, vowels a o e i u ɨ ɐ ə, stress 1 on the
stressed vowel, never 2). The config's "tiny_voca" block respells eSpeak's Russian IPA
that way ("replace": ɑ -> a, y -> ɨ, ʃ ʒ -> ʂ ʐ, ʑ -> zʲ, ɭ -> l, reduced ɪ -> i, ʌ -> ɐ (M: ə),
and secondary stress dropped). `tokenize` mirrors TinyVoca.ids with that block.
"""
import json
import os
import sys

import build_tinyvoca

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work/tinyru-v1")
VOICES = {"F": "ru_RU-tiny_voca_f-medium", "M": "ru_RU-tiny_voca_m-medium"}
REPLACE = {"tʃʲ": "tɕ", "tʃ": "tɕ", "ʃʲ": "ɕ", "ʃ": "ʂ", "ʒʲ": "zʲ", "ʒ": "ʐ", "ʑ": "zʲ",
           "ɭ": "l", "ɹ": "r", "ɑ": "a", "y": "ɨ", "ɵ": "o", "ɔ": "o", "ɛ": "e",
           "ɪ": "i", "ʊ": "u", "ʌ": "ɐ", "ˌ": "", "ː": ""}
# eSpeak writes every reduced a/o as ʌ; the model has ɐ (first pretonic) and ə (others).
# Graded per voice (scratch/voice-eval grade_tinyru.py, two rounds): F reads better with ɐ,
# M with ə (words 21.6 -> 12.9% and 31.3 -> 27.3%).
REPLACE_M = dict(REPLACE, **{"ʌ": "ə"})
VOWELS = "aeiouɐəɨ"
LANGUAGE = {"code": "ru_RU", "family": "ru", "region": "RU", "name_native": "Русский",
            "name_english": "Russian", "country_english": "Russia"}


def config(src, voice, replace=REPLACE):
    c = json.load(open(src, encoding="utf-8"))
    ids = {s: [i] for i, s in enumerate(c["symbols"])}
    ids.update({"_": [ids["<pad>"][0]], "^": [ids["<bos>"][0]], "$": [ids["<eos>"][0]]})
    return {"audio": {"sample_rate": c["sample_rate"], "quality": "medium"},
            "espeak": {"voice": "ru"}, "language": LANGUAGE, "dataset": "tiny_voca_ru",
            "phoneme_type": "tiny_voca", "phoneme_id_map": ids, "num_symbols": len(c["symbols"]),
            "num_speakers": 1, "speaker_id_map": {}, "default_speaker_id": c["voices"].index(voice),
            "hop_length": c["hop"], "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
            "tiny_voca": {"source": "egnch/tiny-voca-ru", "voice": voice,
                          "replace": replace, "fallback": {}, "stress": True}}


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
        if pending and any(v in k for v in VOWELS):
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


def main(model_dir):
    os.makedirs(OUT, exist_ok=True)
    onnx_out = os.path.join(OUT, "tiny-voca-ru.onnx")
    if not os.path.exists(onnx_out):
        build_tinyvoca.convert(os.path.join(model_dir, "onnx", "model.onnx"), onnx_out)
        build_tinyvoca.check(os.path.join(model_dir, "onnx", "model.onnx"), onnx_out, vocab=61)
        build_tinyvoca.check_ops(onnx_out)
    for voice, key in VOICES.items():
        path = os.path.join(OUT, key + ".onnx.json")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(config(os.path.join(model_dir, "onnx", "model.json"), voice, REPLACE_M if voice == "M" else REPLACE), f, ensure_ascii=False, indent=1)
            f.write("\n")
        print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1])
