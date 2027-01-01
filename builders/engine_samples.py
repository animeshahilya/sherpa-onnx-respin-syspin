#!/usr/bin/env python3
"""Recorded samples (release samples-v1) for staged voices, spoken by the add-on's own engine, so they sound
as the voice does in the app. build_samples.py has a way per kind of voice; this needs none.

  python engine_samples.py <espeak-ng checkout> <runtime dll> <release folder in work> <voice key> ...

The checkout's add-on must be built (nvda-addon/buildEngine.py); the runtime is the ONNX Runtime the add-on downloads.
"""
import ctypes
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from build_samples import BASE, LOCAL, OUT, sample_text


def main(tree, runtime, folder, keys):
    driver = Path(tree).resolve() / "nvda-addon/addon/synthDrivers"
    sys.path.insert(0, str(driver / "espeakAdvanced"))
    import natural

    with open(Path(tree) / "android/assets/piper/extra_voices.json", encoding="utf-8") as f:
        voices = json.load(f)

    class Store:
        root = tempfile.mkdtemp()

        def __init__(self):
            self.runtime = runtime

        def optional_path(self, key, name):
            entry = voices[key]
            if name == "model.onnx":
                name = next(p for p in entry["files"] if p.endswith(".onnx"))
                tag, _, name = name.rpartition("/")
                return str(LOCAL.get(tag, BASE / "work" / tag) / name)
            for shared in entry.get("extra_files", ()):
                tag, _, file = shared.rpartition("/")
                if file == name:
                    return str(LOCAL.get(tag, BASE / "work" / tag) / name)
            path = BASE / "work" / folder / f"{key}.{name}"
            return str(path) if path.is_file() else None

        path = optional_path

        def config_path(self, key):
            return self.optional_path(key, "onnx.json")

        def ensure_runtime(self):
            raise RuntimeError("the runtime did not load")

    dll = ctypes.cdll.LoadLibrary(str(driver / "espeakAdvanced/x64/espeak-ng.dll"))
    rate = dll.espeak_Initialize(2, 300, os.fsencode(driver), 0x8000)
    dll.espeak_SetVoiceByName(b"en")
    engine = natural.Engine(dll, Store(), keep_phrases=False)
    engine.store.voices = voices
    OUT.mkdir(exist_ok=True)
    for key in keys:
        lang, out = voices[key]["language"], bytearray()
        text = sample_text(Path(tree) / "android", lang["family"], lang.get("name_native"))
        engine.speak(key, text, rate, 1.0, 1.0, 1.0, out.extend, lambda: False)
        audio = np.frombuffer(bytes(out), "<i2").astype(np.float32) / 32768
        sf.write(OUT / f"{key}.mp3", audio, rate, format="MP3")
        print(key, f"{len(audio) / rate:.1f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3], sys.argv[4:])
