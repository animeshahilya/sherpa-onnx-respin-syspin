#!/usr/bin/env python3
"""Vekol (RevgeAI/vekol-tts-ckb-edge @64037ebd, CC BY-NC 4.0), Central Kurdish (Sorani),
for the espeak-ng app.

  python build_vekol.py MODEL_DIR [SPEAKER]   (model.onnx + model.onnx.json from Hugging Face)

A Piper (VITS) letter voice: it reads Sorani letters, not eSpeak phonemes (phoneme_type
"text", 48 symbols, 22.05 kHz). Its own config says espeak en-us, has no language block
and two speakers with only "Berfin": 0 named, so the app gets its own config: language ckb,
one speaker (the one graded best, default_speaker_id), and "text_fold" for the letters
Sorani writers type from an Arabic keyboard (ك ي ى ة ھ), which the voice has no symbol for
and would drop; "lead_in": false, as it says lone words better without the SYSPIN lead-in
(INT8 speaker 0, Sorani Whisper judge: 22.4/18.6% -> 14.3/15.0% CER; speaker 1 27.7/26.8%,
eSpeak 28.7/29.2%; scratch/voice-eval grade_ckb.py). The model gets INT8 weights (build_small.quantize, 73 -> ~20 MB).
"""
import json
import os
import sys

import build_small

RELEASE = "ckb-v1"
KEY = "ckb_IQ-vekol-medium"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work/ckb-v1")
MODEL = "vekol-ckb.onnx"
LANGUAGE = {"code": "ckb_IQ", "family": "ckb", "region": "IQ", "name_native": "کوردیی ناوەندی",
            "name_english": "Central Kurdish", "country_english": "Iraq"}
# Arabic-keyboard forms -> the Sorani letters the voice was trained on
FOLD = {"ك": "ک", "ي": "ی", "ى": "ی", "ة": "ە", "ھ": "ه", "ۀ": "ە", "ہ": "ه"}


def config(src, speaker):
    c = json.load(open(src, encoding="utf-8"))
    return {"dataset": "vekol", "audio": {"sample_rate": c["audio"]["sample_rate"], "quality": "medium"},
            "phoneme_type": "text", "language": LANGUAGE, "espeak": {"voice": "ckb"},
            "inference": c["inference"], "num_symbols": c["num_symbols"],
            "num_speakers": 1, "speaker_id_map": {}, "default_speaker_id": speaker,
            "hop_length": c.get("hop_length", 256), "piper_version": c.get("piper_version"),
            "text_fold": FOLD, "lead_in": False, "phoneme_id_map": c["phoneme_id_map"]}


if __name__ == "__main__":
    model_dir = sys.argv[1]
    speaker = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, MODEL)
    if not os.path.exists(out):
        build_small.quantize(os.path.join(model_dir, "model.onnx"), out)
        print("wrote", out, os.path.getsize(out))
    path = os.path.join(OUT, KEY + ".onnx.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(config(os.path.join(model_dir, "model.onnx.json"), speaker), f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("wrote", path)
