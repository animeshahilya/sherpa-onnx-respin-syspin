#!/usr/bin/env python3
"""The espeak-ng app's Pocket TTS voices (releases pocket-v1 and pocket-v2) from release_assets_pocket/.

pocket-v2 (2026-12-01) holds what changed for the streaming decoder (build_pocket_stream.py):
the decoder that carries its state, pocket.json naming that state, and the configs pointing at
them. Everything else stays on pocket-v1, never replaced: its MD5s are pinned by earlier configs.

  python build_pocket_catalog.py APP_ASSETS_PIPER_DIR [--fp32]

Writes one config per voice (en_US-pocket_<voice>-medium.onnx.json, phoneme_type
"pocket", its companion files in a "pocket" block as Supertonic's and Phonon's)
and the app's assets/piper/pocket_voices.json. The model is the flow graph
(INT8 weights unless --fp32), shared by every voice; each voice adds its
~2 MB state.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "release_assets_pocket"
TAG = "pocket-v2"
V1 = "pocket-v1"  # files unchanged since the first release
BASE_URL = "https://github.com/animeshahilya/sherpa-onnx-respin-syspin/releases/download/"
LANGUAGE = {"code": "en_US", "family": "en", "region": "US", "name_native": "English",
            "name_english": "English", "country_english": "United States"}
# Kyutai's voice catalog (kyutai/tts-voices README, pocket_tts/utils/utils.py origins)
VOICE_LICENCE = {
    **{v: "CC BY 4.0 (VCTK)" for v in ["anna", "vera", "fantine", "charles", "paul", "eponine", "azelma",
                                        "george", "mary", "jane", "michael", "eve"]},
    "alba": "CC BY 4.0 (Alba MacKenna)",
    **{v: "CC0 (Unmute voice donations)" for v in ["marius", "javert"]},
    **{v: "CC0 (Voice-Zero, LibriVox)" for v in ["bill_boerst", "peter_yearsley", "stuart_bell", "caro_davy"]},
    "cosette": "CC BY-NC 4.0 (Expresso)",
    "jean": "CC BY-NC 4.0 (EARS)",
}


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def entry(path):
    tag = TAG if path.name.startswith(("pocket-decoder-stream", "pocket.json", "en_US-pocket_")) else V1
    return {"path": f"{tag}/{path.name}", "size_bytes": path.stat().st_size, "md5_digest": md5(path)}


def main(assets, fp32):
    suffix = "" if fp32 else ".int8"
    meta = json.loads((SRC / "pocket.json").read_text(encoding="utf-8"))
    model = SRC / f"pocket-flow{suffix}.onnx"
    shared = {"decoder.onnx": entry(SRC / f"pocket-decoder-stream{suffix}.onnx"),
              "tokenizer.json": entry(SRC / "pocket-tokenizer.json"),
              "pocket.json": entry(SRC / "pocket.json")}
    catalog = {}
    for voice in meta["voices"]:
        key = f"en_US-pocket_{voice}-medium"
        files = dict(shared, **{"voice.bin": entry(SRC / f"pocket-voice-{voice}.bin")})
        cfg = {"audio": {"sample_rate": meta["sample_rate"], "quality": "medium"}, "language": LANGUAGE,
               "dataset": f"pocket_{voice}", "phoneme_type": "pocket", "num_speakers": 1, "speaker_id_map": {},
               "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
               "pocket": {"voice": voice, "model": meta["language"], "files": files}}
        cfg_path = SRC / f"{key}.onnx.json"
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        catalog[key] = {
            "key": key, "name": f"pocket_{voice}", "language": LANGUAGE, "quality": "medium", "num_speakers": 1,
            "base_url": BASE_URL, "source": "Kyutai Pocket TTS 18M (english_18m_refl_2026-10)",
            "license": f"model CC BY 4.0; voice {VOICE_LICENCE[voice]}",
            "files": {f"{V1}/{model.name}": {"size_bytes": model.stat().st_size, "md5_digest": md5(model)},
                      f"{TAG}/{cfg_path.name}": {"size_bytes": cfg_path.stat().st_size, "md5_digest": md5(cfg_path)}},
            "extra_files": {name: {"size_bytes": f["size_bytes"], "md5_digest": f["md5_digest"]}
                            for name, f in files.items()},
        }
    out = Path(assets) / "pocket_voices.json"
    out.write_text(json.dumps(catalog, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(len(catalog), "voices ->", out)


if __name__ == "__main__":
    main(sys.argv[1], "--fp32" in sys.argv)
