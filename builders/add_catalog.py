#!/usr/bin/env python3
"""Adds staged voices to the app's bundled catalog (extra_voices.json) and ranking (kept_voices.json).

  python add_catalog.py <espeak-ng checkout> tinyvanya|ckb

Sizes and MD5s are read from the staged release folder, so the catalog pins exactly the bytes
that get uploaded. An existing entry is replaced in place; kept_voices gets the language's new
order given below (its first voice is the recommended one).
"""
import hashlib
import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RELEASES = "https://github.com/animeshahilya/sherpa-onnx-respin-syspin/releases/download/"
RU = {"code": "ru_RU", "family": "ru", "region": "RU", "name_native": "Русский",
      "name_english": "Russian", "country_english": "Russia"}

SETS = {
    "tinyvanya": {
        "release": "tinyvanya-v1", "dir": "work/tinyvanya-v1",
        "voices": [("ru_RU-tiny_vanya_f-medium", "tiny_vanya_f", RU, "tiny-vanya-f1.onnx"),
                   ("ru_RU-tiny_vanya_m-medium", "tiny_vanya_m", RU, "tiny-vanya-m1.onnx")],
        "source": "region23/tiny-vanya (trained on Qwen3-TTS speech)",
        "license": "OpenRAIL (Dialogs; use restrictions apply), code Apache-2.0",
        # graded best in both rounds -> first; M after the voices it did not clearly beat
        "kept": {"ru": ["ru_RU-tiny_vanya_f-medium", "ru_RU-irina-medium", "ru_RU-ruslan-medium",
                        "ru_RU-tiny_voca_f-medium", "ru_RU-tiny_voca_m-medium", "ru_RU-tiny_vanya_m-medium"]},
    },
    "ckb": {
        "release": "ckb-v1", "dir": "work/ckb-v1",
        "voices": [("ckb_IQ-vekol-medium", "vekol", None, "vekol-ckb.onnx")],
        "source": "RevgeAI/vekol-tts-ckb-edge (Vekol, by Revge)",
        "license": "CC BY-NC 4.0",
        "kept": {"ckb": ["ckb_IQ-vekol-medium"]},
    },
}


def info(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return {"size_bytes": os.path.getsize(path), "md5_digest": h.hexdigest()}


def main(checkout, name):
    s = SETS[name]
    piper = os.path.join(checkout, "android", "assets", "piper")
    extra_p, kept_p = os.path.join(piper, "extra_voices.json"), os.path.join(piper, "kept_voices.json")
    extra = json.load(open(extra_p, encoding="utf-8"))
    kept = json.load(open(kept_p, encoding="utf-8"))
    d = os.path.join(BASE, s["dir"])
    for key, short, lang, model in s["voices"]:
        cfg_name = key + ".onnx.json"
        cfg = json.load(open(os.path.join(d, cfg_name), encoding="utf-8"))
        extra[key] = {"key": key, "name": short, "language": lang or cfg["language"], "quality": "medium",
                      "num_speakers": 1, "base_url": RELEASES, "source": s["source"], "license": s["license"],
                      "files": {f"{s['release']}/{model}": info(os.path.join(d, model)),
                                f"{s['release']}/{cfg_name}": info(os.path.join(d, cfg_name))}}
    for lang, order in s["kept"].items():
        missing = [k for k in kept.get(lang, []) if k not in order]
        assert not missing, f"{lang}: the new order drops {missing}"
        kept[lang] = order
    kept = dict(sorted(kept.items()))
    with open(extra_p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(extra, f, ensure_ascii=False, indent=2)
        f.write("\n")
    with open(kept_p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(kept, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("updated", extra_p, kept_p)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
