#!/usr/bin/env python3
"""KittenTTS 2 Nano Hindi (KittenML/kitten-tts-2-nano, Apache-2.0) for the espeak-ng app.

The model is used as published (int8 weights, 17 MB): the app's ONNX Runtime
gained the kernels it needs (LSTM, Resize, Atan, Floor, Greater, Round,
LessOrEqual at opset 17; android/tools/ort-voices/voices_ops.config) rather
than rewriting it. Each voice is its own app voice over the one shared model,
as the Rasa speakers and tiny-voca: a config (phoneme_type "kitten") and its
style pack, KittenML's voices_hi.npz row table (510 x 256 float32, the row
picked by token count), stored raw (little-endian) as a companion file.

The app feeds it its own eSpeak NG Hindi IPA (graded that way: CER 3.5-5.7%,
scratch/voice-eval grade_kitten2.py): ids are [0] + one per IPA character +
[10, 0] (kittenml 0.9.8 kittentts2_tiny). Hindi output has no tied pairs, so
nothing is joined. Durations are frames of 600 samples.

  python build_kitten.py <kitten-tts-2-nano dir> <out dir>
"""
import hashlib
import json
import os
import shutil
import sys

import numpy as np

RELEASE = "kitten-v1"
MODEL = "kitten-2-nano-hi.onnx"
VOICES = ["priya", "ananya", "arjun", "vikram"]
NAMES = {"priya": "Female 1", "ananya": "Female 2", "arjun": "Male 1", "vikram": "Male 2"}
LANGUAGE = {"code": "hi_IN", "family": "hi", "region": "IN", "name_native": "हिन्दी",
            "name_english": "Hindi", "country_english": "India"}
HOP = 600


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    model = os.path.join(out, MODEL)
    shutil.copyfile(os.path.join(src, "kitten_tts_2_nano_hi.onnx"), model)
    vocab = json.load(open(os.path.join(src, "vocab.json"), encoding="utf-8"))
    ids = {k: [v] for k, v in vocab.items()}
    # Piper's pad/start/end names: id 0 both ends, 10 closes (kittenml END_TOKEN)
    ids.update({"_": [0], "^": [0], "$": [10]})
    packs = np.load(os.path.join(src, "voices_hi.npz"))
    catalog = {}
    for voice in VOICES:
        key = f"hi_IN-kitten_{voice}-medium"
        style = os.path.join(out, f"{key}.style.bin")
        table = packs[voice].astype("<f4")
        assert table.shape == (510, 256), table.shape
        table.tofile(style)
        cfg = {"audio": {"sample_rate": 24000, "quality": "medium"},
               "espeak": {"voice": "hi"}, "language": LANGUAGE, "dataset": f"kitten_{voice}",
               "phoneme_type": "kitten", "phoneme_id_map": ids, "num_symbols": 178,
               "num_speakers": 1, "speaker_id_map": {}, "hop_length": HOP,
               "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
               "kitten": {"source": "KittenML/kitten-tts-2-nano", "voice": voice, "name": NAMES[voice],
                          "rows": 510, "dim": 256,
                          "files": {"style.bin": {"path": f"{RELEASE}/{key}.style.bin",
                                                  "size_bytes": os.path.getsize(style),
                                                  "md5_digest": md5(style)}}}}
        path = os.path.join(out, key + ".onnx.json")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=1)
            f.write("\n")
        catalog[key] = {
            "key": key, "name": f"kitten_{voice}", "language": LANGUAGE, "quality": "medium",
            "num_speakers": 1,
            "base_url": "https://github.com/animeshahilya/sherpa-onnx-respin-syspin/releases/download/",
            "source": "KittenML/kitten-tts-2-nano", "license": "Apache-2.0",
            "files": {f"{RELEASE}/{MODEL}": {"size_bytes": os.path.getsize(model), "md5_digest": md5(model)},
                      f"{RELEASE}/{key}.onnx.json": {"size_bytes": os.path.getsize(path), "md5_digest": md5(path)}},
            "extra_files": {"style.bin": {"size_bytes": os.path.getsize(style),
                                                            "md5_digest": md5(style)}}}
        print("wrote", path)
    with open(os.path.join(out, "catalog_entries.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=1)
    shutil.copyfile(os.path.join(src, "README.md"), os.path.join(out, "KITTEN-README.md")) if os.path.exists(
        os.path.join(src, "README.md")) else None


if __name__ == "__main__":
    main()
