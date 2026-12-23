#!/usr/bin/env python3
"""tiny-urdu-tts (zafar205, tiny-voca fine-tuned on Roman Urdu) for the espeak-ng app.

  python build_tinyurdu.py MODEL_DIR    (model.onnx + config.json from Hugging Face)

Writes work/tinyurdu-v1/: tiny-urdu-tts.onnx (build_tinyvoca's exact operator
rewrites, run with ONNX Runtime 1.30) and ur_PK-tiny_urdu-medium.onnx.json. The model
was trained on its own Roman Urdu front end, which writes short a as "a", r as "r", v/w
as "ʋ" and never marks stress; the config's "tiny_voca" block tells the app's TinyVoca
to respell eSpeak's Urdu IPA that way ("replace"), what stands in for a sound it has no
token for ("fallback": an aspiration (eSpeak writes the breathy ones ʱ) with no aspirated token is "h", as its front end
does) and to send no stress. `tokenize` mirrors TinyVoca.ids with that block.
"""
import json
import os
import sys

import build_tinyvoca

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work/tinyurdu-v1")
KEY = "ur_PK-tiny_urdu-medium"
REPLACE = {"ʌ": "a", "ə": "a", "ɐ": "a", "ɑ": "a", "ɾ": "r", "ɹ": "r", "w": "ʋ", "v": "ʋ",
           "ɪ̃": "ĩ", "ʊ̃": "ũ",
           "ʱ": "ʰ"}
FALLBACK = {"ʰ": "h"}
LANGUAGE = {"code": "ur_PK", "family": "ur", "region": "PK", "name_native": "اردو",
            "name_english": "Urdu", "country_english": "Pakistan"}


def config(src):
    c = json.load(open(src, encoding="utf-8"))
    ids = {s: [i] for i, s in enumerate(c["symbols"])}
    ids.update({"_": [ids["<pad>"][0]], "^": [ids["<bos>"][0]], "$": [ids["<eos>"][0]]})
    return {"audio": {"sample_rate": c["sample_rate"], "quality": "medium"},
            "espeak": {"voice": "ur"}, "language": LANGUAGE, "dataset": "tiny_urdu",
            "phoneme_type": "tiny_voca", "phoneme_id_map": ids, "num_symbols": len(c["symbols"]),
            "num_speakers": 1, "speaker_id_map": {}, "default_speaker_id": c["voices"].index("M2"),
            "hop_length": c["hop"], "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
            "tiny_voca": {"source": "zafar205/tiny-urdu-tts-4.5-million-parameters", "voice": "M2",
                          "replace": REPLACE, "fallback": FALLBACK, "stress": False}}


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
    ids, in_word, i = [m["^"][0]], False, 0
    while i < len(s):
        c = s[i]
        if c in "ˈˌ":
            i += 1
            continue
        if c.isspace():
            if in_word:
                ids.append(m["<sp>"][0])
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
        ids.append(m[k][0])
        i += n
    if ids[-1] == m["<sp>"][0]:
        ids.pop()
    if not any(m.get(p, [None])[0] == ids[-1] for p in ",.?!;:"):
        ids.append(m["."][0])
    ids.append(m["$"][0])
    return ids, [0] * len(ids)


def main(model_dir):
    os.makedirs(OUT, exist_ok=True)
    onnx_out = os.path.join(OUT, "tiny-urdu-tts.onnx")
    if not os.path.exists(onnx_out):
        build_tinyvoca.convert(os.path.join(model_dir, "model.onnx"), onnx_out)
        build_tinyvoca.check(os.path.join(model_dir, "model.onnx"), onnx_out)
        build_tinyvoca.check_ops(onnx_out)
    path = os.path.join(OUT, KEY + ".onnx.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(config(os.path.join(model_dir, "config.json")), f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1])
