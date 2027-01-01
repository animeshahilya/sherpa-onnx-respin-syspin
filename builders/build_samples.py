#!/usr/bin/env python3
"""Recorded samples for the espeak-ng app's extra voices (release samples-v1).

The app plays rhasspy's piper-samples for Piper's own voices; voices in its
bundled extra_voices.json (SYSPIN, Rasa, Compact versions, community voices)
had none. This renders each one with its own model the way the app reads it:
the app's sample sentence in the voice's language, letters for text voices,
eSpeak NG IPA (the app's own build) for the rest, the hiss treatment for the
voices the app gives it. One <key>.mp3 per catalog key.

  python build_samples.py <espeak-ng checkout> [key ...]
"""
import ctypes
import hashlib
import json
import os
import re
import subprocess
import sys
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
import scipy.signal as sg
import soundfile as sf

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "work/samples-v1"
CACHE = BASE / "work/sample-models"
LOCAL = {"syspin-v2": BASE / "work/syspin-v2", "rasa-v2": BASE / "work/rasa-v2",
         "piper-v2": BASE / "work/piper-v2", "compact-v1": BASE / "work/compact",
         "int8-v1": BASE / "work/int8-v1", "int8-v3": BASE / "work/int8-v3",
         "tinyvoca-v1": BASE / "work/tinyvoca-v1", "int8-v4": BASE / "work/int8-v4",
         "tinyurdu-v1": BASE / "work/tinyurdu-v1", "tinyru-v1": BASE / "work/tinyru-v1",
         "tinyvc-v1": BASE / "work/tinyvc-v1",
         "tinyvc-v2": BASE / "work/tinyvc-v2",
         "int8-v6": BASE / "work/int8-v6",
         "int8-v7": BASE / "work/int8-v7", "int8-v8": BASE / "work/int8-v8", "int8-v9": BASE / "work/int8-v9",
         "paradee-v1": BASE / "work/paradee-v1",
         "tinyindic-v1": BASE / "work/tinyindic-v1", "tinyindic-v2": BASE / "work/tinyindic-v2",
         "tinyvanya-v1": BASE / "work/tinyvanya-v1", "ckb-v1": BASE / "work/ckb-v1",
         "emma-v1": BASE / "work/emma-v1", "fast-v1": BASE / "work/fast-v1",
         "community-v1": BASE / "work/community-v1", "kitten-v3": BASE / "work/kitten-v3",
         "kitten-v4": BASE / "work/kitten-v4", "community-v2": BASE / "work/community-v2",
         "ninada-v1": BASE / "work/ninada-v1", "phoebe-v1": BASE / "work/phoebe-v1",
         "personal-v1": BASE / "work/personal-v1"}
# RL10x/tiny-voca-indic-30m checkout (its front end, text_m22), for the Indic voices
INDIC_REPO = os.environ.get("TINY_INDIC_REPO", "C:/tmp/rl10x-indic-87dac47")
# Mirrors PiperVoiceConfig.HISSY and PiperAudio (TrebleCut, quiet start).
HISSY = {"gu_IN-hetal-medium", "gu_IN-hetal-compact", "en_IN-priya-medium", "en_IN-priya-compact",
         "en_US-ljspeech-high", "en_US-ljspeech-compact"}

# PiperVoiceConfig.DEFAULT_SPEAKER: the best speaker, where the voice's own settings do not say
SPEAKER = {"af_ZA-google-medium": 7, "ku_TR-berfin_renas-medium": 1, "si_LK-google-medium": 1}
# The Lithuanian and Tatar voices' samples are Piper's own recordings (rhasspy.github.io/piper-samples): the first
# need their own phonemizer, and the app has no Tatar sample sentence.
# With the vowel marks the app adds (Tashkeel)
TEXT = {"ar_JO-clartts-medium": "هٰذِهِ عَيِّنَةٌ مِنَ النَّصِّ الَّذِي تَمَّ نُطْقُهُ فِي الْعَرَبِيَّةِ"}


def sample_text(app, family, native):
    """The app's R.string.sample_text for the language, as SpeechSynthesis.getSampleText fills it."""
    old = {"he": "iw", "id": "in", "no": "nb"}.get(family, family)  # Android's names
    for d in (f"values-{old}", f"values-b+{family}", "values"):
        f = app / "res" / d / "strings.xml"
        if f.is_file():
            m = re.search(r'name="sample_text"[^>]*>([^<]*)<', f.read_text(encoding="utf-8"))
            if m:
                return m.group(1).replace("\\'", "'").replace("%s", native or family)


def fetch(url, md5):
    CACHE.mkdir(exist_ok=True)
    path = CACHE / (md5 + "-" + url.rsplit("/", 1)[1])
    if not path.is_file():
        data = urllib.request.urlopen(url, timeout=600).read()
        assert hashlib.md5(data).hexdigest() == md5, url
        path.write_bytes(data)
    return path


def local_or_fetch(base, rel, info):
    tag, _, name = rel.rpartition("/")
    if tag in LOCAL:
        for d in (LOCAL[tag], LOCAL[tag] / "configs"):
            if (d / name).is_file():
                return d / name
    return fetch(base + rel, info["md5_digest"])


def ipa(espeak, voice, text):
    exe, data = espeak
    tmp = OUT / "_in.txt"
    tmp.write_text(text, encoding="utf-8")
    r = subprocess.run([str(exe), f"--path={data}", "-q", "--ipa", "-v", voice, "-f", str(tmp)],
                       capture_output=True)
    return " ".join(r.stdout.decode("utf-8").split())


def japanese(app, dictionary, text):
    """Phonemes from the voice's dictionary, by the add-on's engine (nvda-addon/buildEngine.py builds it)."""
    d = app.parent / "nvda-addon/addon/synthDrivers"
    dll = ctypes.cdll.LoadLibrary(str(d / "espeakAdvanced/x64/espeak-ng.dll"))
    dll.espeak_Initialize(2, 0, os.fsencode(d), 0x8000)  # Latin words go through eSpeak
    dll.nv_phonemize.restype = ctypes.c_char_p
    records = dll.nv_phonemize(os.fsencode(dictionary), text.encode("utf-8"), 0).decode("utf-8")
    return " ".join(r.split("\x1f")[3] for r in records.split("\x1e") if r)


def ids(cfg, text, is_text):
    m = cfg["phoneme_id_map"]
    # Ninada has no start and end marks: like the others' PAD, a blank comes first
    out = list(m.get("^", [])) + (list(m["_"]) if not is_text or "^" not in m else [])
    if is_text:
        chars = []
        fold = str.maketrans(cfg.get("text_fold") or {})  # PiperPhonemes.textTokens
        for ch in unicodedata.normalize("NFC", text).lower().translate(fold):
            chars += [ch] if ch in m else list(unicodedata.normalize("NFD", ch))
    else:
        chars = list(unicodedata.normalize("NFD", text))
    for ch in chars:
        if ch in m:
            out += m[ch] + m["_"]
    return out + m.get("$", [])


def dehiss(y, sr):
    a = 10 ** (-8 / 40); w = 2 * np.pi * min(6000, 0.45 * sr) / sr; c = np.cos(w)
    s = 2 * np.sqrt(a) * np.sin(w) / (2 * np.sqrt(0.5))
    b = [a * ((a + 1) + (a - 1) * c + s), -2 * a * ((a - 1) + (a + 1) * c), a * ((a + 1) + (a - 1) * c - s)]
    d = [(a + 1) - (a - 1) * c + s, 2 * ((a - 1) - (a + 1) * c), (a + 1) - (a - 1) * c - s]
    y = sg.lfilter(b, d, y)
    f = sr // 100
    p = np.array([np.mean(y[i * f:(i + 1) * f] ** 2) for i in range((len(y) + f - 1) // f)])
    speech = p[p >= p.max() * 1e-3].mean()
    start = int(np.argmax(p >= speech * 10 ** (-18 / 10)))
    y = y[max(0, start * f - int(0.03 * sr)):].copy()
    y[:sr // 100] *= np.linspace(0, 1, sr // 100)
    return y


def main():
    app = Path(sys.argv[1]) / "android"
    only = set(sys.argv[2:])
    espeak_build = max(
        (p for p in (Path(sys.argv[1]) / "android" / ".cxx").glob("*/*/espeak-data") if (p / "src" / "Debug" / "espeak-ng.exe").is_file()),
        key=lambda p: (p / "src" / "Debug" / "espeak-ng.exe").stat().st_mtime,
    )
    espeak = (espeak_build / "src" / "Debug" / "espeak-ng.exe", espeak_build)
    catalog = {}
    for name in ("extra_voices.json", "personal_voices.json"):
        catalog.update(json.loads((app / "assets" / "piper" / name).read_text(encoding="utf-8")))
    OUT.mkdir(exist_ok=True)
    ort.set_default_logger_severity(3)
    for key, v in catalog.items():
        if only and key not in only:
            continue
        model_rel = next(p for p in v["files"] if p.endswith(".onnx"))
        cfg_rel = next(p for p in v["files"] if p.endswith(".json"))
        model = local_or_fetch(v["base_url"], model_rel, v["files"][model_rel])
        cfg = json.loads(local_or_fetch(v["base_url"], cfg_rel, v["files"][cfg_rel]).read_text(encoding="utf-8"))
        lang = v["language"]
        text = TEXT.get(key) or sample_text(app, lang["family"], lang.get("name_native"))
        is_text = cfg.get("phoneme_type") == "text"
        sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        inf = cfg.get("inference", {})
        if cfg.get("phoneme_type") == "tiny_voca":
            files = cfg["tiny_voca"].get("files", {})
            if "japanese.dic" in files:
                f = files["japanese.dic"]
                text_ipa = japanese(app, local_or_fetch(v["base_url"], f["path"], f), text)
            else:
                text_ipa = ipa(espeak, cfg["espeak"]["voice"], text)
            if "indic" in cfg.get("tiny_voca", {}):  # RL10x Indic (TinyIndic.ids)
                import build_tinyindic
                tok, nas = build_tinyindic.tokenize(text_ipa, cfg, build_tinyindic.fe(INDIC_REPO))
                n = len(tok)
                feed = {"tokens": np.array([tok], np.int64), "nasal": np.array([nas], np.int64),
                        "langs": np.full((1, n), cfg["tiny_voca"]["indic"]["language"], np.int64),
                        "voice": np.array([cfg["default_speaker_id"]], np.int64), "style": np.array([0], np.int64),
                        "speed": np.array(1.0, np.float32), "pitch_shift": np.array(0.0, np.float32),
                        "pitch_range": np.array(1.0, np.float32)}
            elif cfg.get("dataset") == "tiny_vanya":  # Tiny Vanya: eSpeak Russian as is (TinyVoca.ids)
                import build_tinyvanya
                tok, st = build_tinyvanya.tokenize(text_ipa, cfg)
            elif "tones" in cfg.get("tiny_voca", {}):  # Vietnamese (TinyTonal.ids)
                import build_community
                tok, st = build_community.tokenize(text_ipa, cfg)
            elif "replace" in cfg.get("tiny_voca", {}):  # a model for another language (TinyVoca.ids with its block)
                import build_tinyvc
                tok, st = build_tinyvc.tokenize(text_ipa, cfg)
            else:
                import build_tinyvoca
                tok, st = build_tinyvoca.tokenize(text_ipa, cfg["phoneme_id_map"])
            if "indic" not in cfg.get("tiny_voca", {}):
                one = lambda v: np.array([v], np.float32)
                feed = {"tokens": np.array([tok], np.int64), "stress": np.array([st], np.int64),
                        "voice": np.array([cfg["default_speaker_id"]], np.int64), "speed": one(1.0),
                        "pitch_shift": one(0.0), "pitch_range": one(1.0)}
                if "pitch_offset" in [i.name for i in sess.get_inputs()]:  # Tiny Vanya
                    feed["pitch_offset"] = np.full((1, len(tok)), cfg["tiny_voca"].get("pitch_offset", 0.0), np.float32)
        elif cfg.get("phoneme_type") == "paradee":
            text_ipa = ipa(espeak, cfg["espeak"]["voice"], text)
            m = cfg["phoneme_id_map"]
            comma = m.get(",")
            tok, in_word = [0], False
            for ch in text_ipa.strip():
                if ch.isspace():
                    if in_word and " " in m:
                        tok.append(m[" "][0])
                    in_word = False
                    continue
                if ch in "_^$":
                    continue
                idv = m.get(ch) or (comma if ch in "()" else None)
                parts = [idv] if idv else [m[p] for p in unicodedata.normalize("NFD", ch) if p in m]
                if not parts:
                    continue
                in_word = in_word or ch not in ",.?!;:—…\"“”"
                tok += [p[0] for p in parts]
            if len(tok) > 1 and " " in m and tok[-1] == m[" "][0]:
                tok.pop()
            tok.append(0)
            feed = {"input_ids": np.array([tok], np.int64), "speed": np.array([1.0], np.float32)}
            if "voice" in [i.name for i in sess.get_inputs()]:
                feed["voice"] = np.array([cfg.get("default_speaker_id", 0)], np.int64)
        else:
            x = ids(cfg, text if is_text else ipa(espeak, cfg["espeak"]["voice"], text), is_text)
            feed = {"input": np.array([x], np.int64), "input_lengths": np.array([len(x)], np.int64),
                    "scales": np.array([inf.get("noise_scale", 0.667), inf.get("length_scale", 1.0),
                                        inf.get("noise_w", 0.8)], np.float32)}
            if "sid" in [i.name for i in sess.get_inputs()]:
                feed["sid"] = np.array([SPEAKER.get(key, cfg.get("default_speaker_id", 0))], np.int64)
        y = sess.run(None, feed)[0].squeeze().astype(np.float64)
        sr = cfg["audio"]["sample_rate"]
        if key in HISSY:
            y = dehiss(y, sr)
        y = y / max(1e-6, float(np.abs(y).max())) * 0.9
        sf.write(OUT / f"{key}.mp3", y.astype(np.float32), sr, format="MP3")
        print(key, f"{len(y) / sr:.1f}s", text, flush=True)


if __name__ == "__main__":
    main()
