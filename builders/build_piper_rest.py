#!/usr/bin/env python3
"""int8-v9: INT8 weights for Piper's own voices the app still listed at full size, where the
licence allows a changed copy.

  python build_piper_rest.py fetch                 originals into work/originals/piper-rest/
  python build_piper_rest.py build PART PARTS      work/int8-v9/<key>.onnx and its config, unchanged
  python build_piper_rest.py list                  the built ones into the app's extra_voices.json

Left at Hugging Face: NOT_OURS (why beside each), and voices with a phonemizer of their own
(Thai, Hebrew, Japanese, Chinese pinyin, Sesotho, Setswana, Xhosa), which the app cannot read
anyway. Nor does it list pt_PT-tugão: a key is ASCII there.
"""
import hashlib
import json
import os
import re
import shutil
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import build_small

BASE = Path(__file__).resolve().parent.parent
SRC = BASE / "work/originals/piper-rest"
OUT = BASE / "work/int8-v9"
ASSETS = BASE.parent / "espeak-ng/android/assets/piper"

NOT_OURS = {
    "en_US-lessac-low": "Blizzard licence", "en_US-lessac-medium": "Blizzard licence", "en_US-lessac-high": "Blizzard licence",
    "en_GB-alan-low": "all rights reserved", "en_GB-alan-medium": "all rights reserved",
    "fa_IR-magnoliasis-medium": "no licence", "fa_IR-gyro-medium": "no licence named",
    "ar_JO-kareem-low": "no licence named", "vi_VN-25hours_single-low": "licence unknown",
    "zh_CN-huayan-x_low": "licence unknown", "zh_CN-xiao_ya-medium": "own non-commercial terms",
    "en_US-arctic-medium": "11 of its 18 speakers have no licence",
}


def md5(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def listed():
    """key -> Piper's own entry, of the voices this release covers."""
    SRC.mkdir(parents=True, exist_ok=True)
    local = SRC / "voices.json"
    if not local.is_file():
        build_small._fetch(build_small.RHASSPY + "voices.json", local)
    extras = json.loads((ASSETS / "extra_voices.json").read_text(encoding="utf-8"))
    return {k: v for k, v in json.loads(local.read_text(encoding="utf-8")).items()
            if k not in NOT_OURS and k.isascii() and ("int8-v9/" in str(extras[k]["files"]) if k in extras else True)}


def paths(entry):
    return (next(p for p in entry["files"] if p.endswith(".onnx")), next(p for p in entry["files"] if p.endswith(".onnx.json")))


def supported(key):
    c = json.loads((SRC / f"{key}.onnx.json").read_text(encoding="utf-8"))
    return c.get("phoneme_type", "espeak") in ("espeak", "text", "lithuanian")


# In INT8 alone these came out further from the original than the voices people already use (log-mel over 0.78 dB,
# or a text over 1.3, or timing over 1.5% off; voice-eval piper-all/same.py), or a recogniser
# (clear.py) read them over 1.5% worse, so their text side is fp16 instead...
HALF_TEXT = """
    de_DE-karlsson-low de_DE-mls-medium en_GB-southern_english_female-low en_US-kathleen-low en_US-kristin-medium
    en_US-libritts-high en_US-ljspeech-medium en_US-ryan-low es_MX-ald-medium fa_IR-amir-medium
    fa_IR-reza_ibrahim-medium fi_FI-harri-low fr_FR-gilles-medium fr_FR-mls-medium
    tt_RU-issai_female-medium vi_VN-vivos-x_low
""".split()
# ...or, where that was not enough, all of it: half the size, not a quarter
HALF = """
    ca_ES-upc_ona-x_low ca_ES-upc_pau-x_low de_DE-eva_k-x_low en_US-ryan-high lt_LT-ingute-medium
    nl_BE-nathalie-x_low uk_UA-lada-x_low
""".split()

# Licences a voice's MODEL_CARD only links to; the rest are read from it
LICENCE = {
    "en_US-amy-low": "CC-BY-SA-4.0", "en_US-danny-medium": "CC-BY-SA-4.0",  # MycroftAI/mimic3-voices
    "en_US-kusal-medium": "Apache-2.0",  # MycroftAI/mimic2
    "en_GB-jenny_dioco-medium": "Jenny (Dioco): free use with credit",
    "is_IS-bui-medium": "CC-BY-4.0", "is_IS-steinn-medium": "CC-BY-4.0",  # Talrómur
    "de_DE-eva_k-x_low": "M-AILABS (free use with notice)", "de_DE-karlsson-low": "M-AILABS (free use with notice)",
    "de_DE-ramona-low": "M-AILABS (free use with notice)", "it_IT-riccardo-x_low": "M-AILABS (free use with notice)",
    "lt_LT-ingute-medium": "NewGenLTU Open RAIL-D 1.0 (use restrictions apply)",
    "es_MX-ald-x_low": "Unlicense", "es_MX-ald-medium": "Unlicense", "sv_SE-alma-medium": "CC-BY-4.0",
    "en_US-bryce-medium": "Public domain",
}


def licence(key):
    if key in LICENCE:
        return LICENCE[key]
    card = next(p for p in listed()[key]["files"] if p.endswith("MODEL_CARD"))
    text = build_small._fetch(build_small.RHASSPY + card, SRC / f"{key}.MODEL_CARD").read_text(encoding="utf-8")
    line = re.search(r"Licen[sc]e:\s*(.+)", text)[1].lower().replace(" ", "-")
    version = (re.search(r"[1-4]\.0", line) or ["4.0"])[0]
    if "cc0" in line:
        return "CC0"
    if "public-domain" in line:
        return "Public domain"
    if "apache" in line:
        return "Apache-2.0"
    if "by-nc-sa" in line:
        return f"CC-BY-NC-SA-{version}"
    if "by-nc" in line:
        return f"CC-BY-NC-{version}"
    if "by-sa" in line or "sharealike" in line:
        return f"CC-BY-SA-{version}"
    if "by" in line or "attribution" in line:
        return f"CC-BY-{version}"
    raise ValueError(f"{key}: {line}")


def catalog():
    path = ASSETS / "extra_voices.json"
    extras = json.loads(path.read_text(encoding="utf-8"))
    pin = lambda p: {"size_bytes": p.stat().st_size, "md5_digest": md5(p)}
    added = 0
    for key, v in sorted(listed().items()):
        model, config = OUT / f"{key}.onnx", OUT / f"{key}.onnx.json"
        if not supported(key) or not model.is_file():
            continue
        extras[key] = {**{k: v[k] for k in ("key", "name", "language", "quality", "num_speakers")},
                       "base_url": "https://github.com/animeshahilya/sherpa-onnx-respin-syspin/releases/download/",
                       "source": "rhasspy/piper-voices (INT8: animeshahilya)", "license": licence(key),
                       "files": {f"int8-v9/{p.name}": pin(p) for p in (model, config)}}
        added += 1
    for v in extras.values():  # our own three that were still full size: config stays in its first release
        for old in ("fast-v1/tiny-urdu-tts.onnx", "community-v6/gu-hansda.onnx", "community-v6/ml-hansda.onnx"):
            new = OUT / old.split("/")[1]
            if old in v["files"] and new.is_file():
                v["files"] = {("int8-v9/" + new.name if p == old else p): (pin(new) if p == old else f) for p, f in v["files"].items()}
                added += 1
    path.write_text(json.dumps(extras, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(added, "voices from int8-v9,", len(extras), "in the list")


def fetch():
    voices = listed()
    url = lambda p: build_small.RHASSPY + p

    def config(key):
        build_small._fetch(url(paths(voices[key])[1]), SRC / f"{key}.onnx.json")

    def model(key):
        remote, local = paths(voices[key])[0], SRC / f"{key}.onnx"
        build_small._fetch(url(remote), local)
        ok = md5(local) == voices[key]["files"][remote]["md5_digest"]
        if not ok:
            local.unlink()
        print(key, "ok" if ok else "WRONG MD5", flush=True)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(config, voices))
        wanted = [k for k in voices if supported(k)]
        print(len(wanted), "voices; own phonemizer:", [k for k in voices if k not in wanted], flush=True)
        list(pool.map(model, wanted))


def build(part, parts):
    OUT.mkdir(exist_ok=True)
    for key in sorted(k for k in listed() if supported(k))[part::parts]:
        src, dst = SRC / f"{key}.onnx", OUT / f"{key}.onnx"
        shutil.copyfile(SRC / f"{key}.onnx.json", OUT / f"{key}.onnx.json")
        if not dst.is_file():
            tmp = dst.with_suffix(".part")
            build_small.quantize(src, tmp, half_text=key in HALF_TEXT, half=("",) if key in HALF else ())
            os.replace(tmp, dst)
        print(f"{key}: {src.stat().st_size / 1e6:.1f} -> {dst.stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
    {"fetch": fetch, "list": catalog, "build": build}[sys.argv[1]](*map(int, sys.argv[2:]))
