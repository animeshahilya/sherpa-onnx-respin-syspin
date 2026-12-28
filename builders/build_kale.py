#!/usr/bin/env python3
"""Kale TTS 1 Tiny for the app: ten studio voices (KaleComputer/kale-tts-1-tiny, Apache-2.0).

The voices were designed from descriptions with Maya-1, so none is a copy of a person. One model for all of
them, made by export_kale.py, read by the app's Kitten engine as Kokoro is (build_kokoro.py: no end token, the
style pack two rows down); its symbols are a part of Kokoro's.

  python build_kale.py <kale model from export_kale.py> <kale-tts-1-tiny folder> <out dir> <release> [<espeak-ng checkout>]
"""
import json
import os
import sys

import numpy as np

from build_kokoro import build

MODEL = "kale-tiny.onnx"
SOURCE = "KaleComputer/kale-tts-1-tiny"
# What each one is like, said in its name: a list of ten first names tells nothing
LIKE = {"Kenzie": "lively", "Simone": "deep", "Amy": "news", "Frankie": "detective", "Darlene": "rough",
        "Owen": "host", "Toby": "playful", "Jack": "news", "Earl": "jazz", "Magnus": "trailer"}


def main():
    model, folder, out, release = sys.argv[1:5]
    with open(os.path.join(folder, "voices.json"), encoding="utf-8") as f:
        found = json.load(f)["voices"]
    with open(os.path.join(folder, "tokenizer.json"), encoding="utf-8") as f:
        ids = json.load(f)["model"]["vocab"]
    voices = [("gb" if v["accent"] == "en-gb" else "en", f"{v['name'].lower()}_{LIKE[v['name']]}", v["id"],
               np.fromfile(os.path.join(folder, "voices", v["id"] + ".bin"), "<f4").reshape(510, 256)) for v in found]
    build("kale", model, MODEL, SOURCE, ids, voices, out, release, *sys.argv[5:6])


if __name__ == "__main__":
    main()
