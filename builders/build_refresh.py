#!/usr/bin/env python3
"""int8-v4: the kept rhasspy voices that Piper retrained upstream (November 2026).

Compares each kept rhasspy voice's cached original (work/originals/piper/) with the model
Hugging Face serves now. Changed ones are fetched into work/originals/piper-2026-11/ (the old
originals stay, for A/B grading) and shrunk with build_small.quantize into
work/int8-v4/ under the same file names, configs copied unchanged.

  python build_refresh.py ESPEAK_NG/android/assets/piper
"""
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

import build_small

BASE = Path(__file__).resolve().parent.parent
SRC = BASE / "work/originals/piper-2026-11"
OUT = BASE / "work/int8-v4"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(assets):
    extras = json.load(open(Path(assets) / "extra_voices.json", encoding="utf-8"))
    hf = json.load(urllib.request.urlopen(build_small.RHASSPY + "voices.json"))
    SRC.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    changed = []
    for key, v in sorted(extras.items()):
        if "rhasspy" not in v.get("source", "") or key not in hf:
            continue
        files = hf[key]["files"]
        model = next(p for p in files if p.endswith(".onnx"))
        config = next(p for p in files if p.endswith(".onnx.json"))
        if md5(build_small.PIPER_SRC / f"{key}.onnx") == files[model]["md5_digest"]:
            continue
        src, cfg = SRC / f"{key}.onnx", SRC / f"{key}.onnx.json"
        build_small._fetch(build_small.RHASSPY + model, src)
        build_small._fetch(build_small.RHASSPY + config, cfg)
        assert md5(src) == files[model]["md5_digest"], key
        shutil.copyfile(cfg, OUT / cfg.name)
        if not (OUT / src.name).is_file():
            build_small.quantize(src, OUT / src.name)
        changed.append(key)
        print(f"{key}: {src.stat().st_size / 1e6:.1f} -> {(OUT / src.name).stat().st_size / 1e6:.1f} MB", flush=True)
    (OUT / "changed.json").write_text(json.dumps(changed, indent=1))
    print(len(changed), "voices")


if __name__ == "__main__":
    main(sys.argv[1])
