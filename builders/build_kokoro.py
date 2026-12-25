#!/usr/bin/env python3
"""Kokoro for the app: kirillvh/Kokoro-Turbo (Kokoro-82M with a faster waveform generator, Apache-2.0),
the English voices for long reading.

One model for all its voices, read by the app's Kitten engine (build_kitten.py says how): a config and a
style pack (style.bin) per voice. export_kokoro.py makes the model. No end token ("$" is 0), and a pack
counts rows without the two blanks, so it is stored two rows down. American voices are fed misaki's
American folds, British its British ones. Not offered: Kokoro's other languages (Turbo is English only, and
the user found its Hindi bad) and Kokoro-7M-Distill (no better than Paradee, by ear).

  python build_kokoro.py <kokoro-turbo.onnx> <folder of voices/*.bin> <out dir> <release> [<espeak-ng checkout>]

With a checkout, its catalog (extra_voices.json, kept_voices.json) gets the voices too, after the quicker
ones, so what the lists recommend stays the same.
"""
import json
import os
import shutil
import sys

import numpy as np

from build_kitten import BASE, E2M_EN, LANGS, md5

E2M_GB = {k: v for k, v in E2M_EN.items() if k not in ("ː", "ɜːɹ", "ɝ", "o^ʊ")}
E2M_GB.update({"e^ə": "ɛː", "ə^ʊ": "Q"})


# eSpeak names British English "en"; "en-gb" is not a voice name it takes, and the voice would be silent
LANGS = {"en": LANGS["en"], "gb": {"espeak": "en", "replace": E2M_GB, "language": {
    "code": "en_GB", "family": "en", "region": "GB", "name_native": "English",
    "name_english": "English", "country_english": "Great Britain"}}}
MODEL = "kokoro-turbo.onnx"
SOURCE = "kirillvh/Kokoro-Turbo, on hexgrad/Kokoro-82M"
VOICES = [("en", "af_heart"), ("en", "af_bella"), ("en", "am_michael"), ("en", "am_fenrir"),
          ("gb", "bf_emma"), ("gb", "bm_fable")]
VOCAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kokoro_vocab.json")


def info(path):
    return {"size_bytes": os.path.getsize(path), "md5_digest": md5(path)}


def dump(path, value, indent):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=indent)
        f.write("\n")


def main():
    model, packs, out, release = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    with open(VOCAB, encoding="utf-8") as f:
        ids = {k: [v] for k, v in json.load(f).items()}
    ids.update({"_": [0], "^": [0], "$": [0]})
    shutil.copyfile(model, os.path.join(out, MODEL))
    model = info(os.path.join(out, MODEL))
    catalog = {}
    for code, voice in VOICES:
        spec = LANGS[code]
        name = "kokoro_" + voice.split("_")[1]
        key = f"{spec['language']['code']}-{name}-medium"
        table = np.fromfile(os.path.join(packs, voice + ".bin"), "<f4").reshape(510, 256)
        style = os.path.join(out, key + ".style.bin")
        np.concatenate([table[:1], table[:1], table[:-2]]).astype("<f4").tofile(style)
        pack = info(style)
        kitten = {"source": SOURCE, "voice": voice, "rows": 510, "dim": 256,
                  "replace": dict(sorted(spec["replace"].items(), key=lambda kv: -len(kv[0]))),
                  "files": {"style.bin": {"path": f"{release}/{key}.style.bin", **pack}}}
        config = os.path.join(out, key + ".onnx.json")
        dump(config, {
            "audio": {"sample_rate": 24000, "quality": "medium"}, "espeak": {"voice": spec["espeak"]},
            "language": spec["language"], "dataset": name, "phoneme_type": "kitten", "phoneme_id_map": ids,
            "num_symbols": 178, "num_speakers": 1, "speaker_id_map": {}, "hop_length": 600,
            "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8}, "kitten": kitten}, 1)
        catalog[key] = {
            "key": key, "name": name, "language": spec["language"], "quality": "medium", "num_speakers": 1,
            "base_url": BASE, "source": SOURCE, "license": "Apache-2.0",
            "files": {f"{release}/{MODEL}": model, f"{release}/{key}.onnx.json": info(config)},
            "extra_files": {"style.bin": pack}}
    dump(os.path.join(out, "catalog_entries.json"), catalog, 1)
    print(len(catalog), "voices:", *catalog)
    if len(sys.argv) > 5:
        piper = os.path.join(sys.argv[5], "android", "assets", "piper")
        for name, indent in (("extra_voices.json", 2), ("kept_voices.json", 1)):
            path = os.path.join(piper, name)
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if name == "extra_voices.json":
                data.update(catalog)
            else:
                for key, v in catalog.items():
                    kept = data[v["language"]["family"]]
                    if key not in kept:
                        kept.append(key)
            dump(path, data, indent)


if __name__ == "__main__":
    main()
