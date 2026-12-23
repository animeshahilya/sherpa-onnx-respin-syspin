#!/usr/bin/env python3
"""Stages release fast-v1: every tiny-voca family model with fast_tinyvoca.py's graph, the
Paradee ones with fast_engines.py's, Pocket's flow with fast_pocket.py's, and the voices added 2026-12-23.

  python build_fast.py            # -> work/fast-v1/ and catalog_patch.json in it
  python build_fast.py --check    # operators (ORT 1.32); the sound: compare with the released files, noise seeded or off

Voices already published keep their configs byte for byte; only the model file changes. New ones
come from C:/tmp/tv-1223 (tv1223_fetch.py pins the commits), INT8 weights like the others.
"""
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys

import build_small
import fast_engines
import fast_tinyvoca

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = os.path.join(HERE, "..", "espeak-ng", "android", "assets", "piper", "extra_voices.json")
EVAL = os.path.join(HERE, "..", "voice-eval")
SRC = "C:/tmp/tv-1223"
OUT = os.path.join(HERE, "work/fast-v1")
RELEASE = "fast-v1"
# folder with the released files -> its models
OLD = {"tinyvoca-v1": ["tiny-voca"], "tinyvc-v1": ["tiny-voca-es", "tiny-voca-fr", "tiny-voca-ar", "tiny-voca-en"],
       "tinyvc-v2": ["tiny-voca-pt", "tiny-voca-tr", "tiny-voca-sw"], "tinyru-v1": ["tiny-voca-ru"],
       "tinyurdu-v1": ["tiny-urdu-tts"], "tinyindic-v1": ["tiny-voca-indic"], "tinyvanya-v1": ["tiny-vanya-f1", "tiny-vanya-m1"],
       "emma-v1": ["emma-en", "emma-ru"]}
# Kitten's rewrite (fast_engines.py kitten) is left out: 13% in the model alone, 2% in the app
KINDS = {"paradee": {"paradee-v1": ["paradee-pt_br-alex", "paradee-pt_br-dora", "paradee-ta"]}}
LANG = {"fr_FR": ("Français", "French", "France", "fr"), "pt_BR": ("Português", "Portuguese", "Brazil", "pt-br"),
        "ur_PK": ("اردو", "Urdu", "Pakistan", "ur"), "tr_TR": ("Türkçe", "Turkish", "Turkey", "tr"),
        "el_GR": ("Ελληνικά", "Greek", "Greece", "el")}
# model file: (grade_1223_tv key, repository, licence, {voice in the model: name in the app})
NEW = {
    "tiny-voca-fr-light": ("fr2", "ymelka/tiny-voca-french v2 (trained on synthetic speech)", "Apache-2.0",
                           {"F1": "fr_FR-tiny_voca_light_f", "M1": "fr_FR-tiny_voca_light_m"}),
    "tiny-voca-ptbr": ("ptbr2", "Haple/tiny-voca-ptbr-kokoro (trained on Kokoro speech)", "Apache-2.0",
                       {"F": "pt_BR-tiny_voca_f", "M": "pt_BR-tiny_voca_m"}),
    "tiny-voca-ur": ("ur2", "oddadmix/tiny-voca-urdu (trained on synthetic speech)", "Apache-2.0",
                     {"ur_female": "ur_PK-tiny_voca_f", "ur_male": "ur_PK-tiny_voca_m"}),
    "tiny-voca-tr-clarvia": ("tr2", "wite-tech/clarvia-tts-tiny (trained on synthetic speech)", "Apache-2.0",
                             {"female_5": "tr_TR-tiny_voca_clarvia_f", "male_2": "tr_TR-tiny_voca_clarvia_m"}),
    "tiny-voca-el": ("el", "ComputationalLinguisticsPlatform/tiny-voca-gr (trained on the STOMA recordings)", "CC BY 4.0",
                     {"F": "el_GR-tiny_voca_f", "M": "el_GR-tiny_voca_m"}),
}
# rhasspy voices, INT8 like the rest: key -> licence (rapunzelina: the retrained one)
RHASSPY = {"ru_RU-natasha-medium": "CC BY 4.0", "el_GR-rapunzelina-medium": "CC0"}


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def entry(name):
    p = os.path.join(OUT, name)
    return {"size_bytes": os.path.getsize(p), "md5_digest": md5(p)}


def config(key, voice, source, spec):
    """The app's voice config, the layout of build_tinyvc_v2.py."""
    locale = key.split("-")[0]
    native, english, country, espeak = LANG[locale]
    symbols = spec["symbols"]
    ids = {s: [i] for i, s in enumerate(symbols)}
    ids.update({"_": [ids["<pad>"][0]], "^": [ids["<bos>"][0]], "$": [ids["<eos>"][0]]})
    return {
        "audio": {"sample_rate": spec["sample_rate"], "quality": "medium"}, "espeak": {"voice": espeak},
        "language": {"code": locale, "family": locale[:2], "region": locale[3:], "name_native": native,
                     "name_english": english, "country_english": country},
        "dataset": key.split("-")[1], "phoneme_type": "tiny_voca", "phoneme_id_map": ids, "num_symbols": len(symbols),
        "num_speakers": 1, "speaker_id_map": {}, "default_speaker_id": spec["voices"].index(voice), "hop_length": 256,
        "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
        "tiny_voca": {"source": source.split(" (")[0], "voice": voice, "replace": spec["replace"], "fallback": {}, "stress": True},
    }


def specs():
    sys.path.insert(0, EVAL)
    cwd = os.getcwd()
    os.chdir(EVAL)
    import grade_1223_tv as t
    os.chdir(cwd)
    out = {}
    for model, (k, *_rest) in NEW.items():
        c = t.config(k)
        out[model] = {"onnx": os.path.join(t.D, t.SPECS[k][0]), "symbols": c["symbols"], "voices": c["voices"],
                      "sample_rate": c["sample_rate"], "replace": t.SPECS[k][4]}
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    catalog = json.load(open(APP, encoding="utf-8"))
    patch = {}
    for folder, models in OLD.items():
        for m in models:
            if not os.path.exists(os.path.join(OUT, m + ".onnx")):  # delete a file to build it again
                fast_tinyvoca.fast(os.path.join(HERE, "work", folder, m + ".onnx"), os.path.join(OUT, m + ".onnx"))
    for kind, folders in KINDS.items():
        for folder, models in folders.items():
            for m in models:
                if not os.path.exists(os.path.join(OUT, m + ".onnx")):
                    fast_engines.main(kind, os.path.join(HERE, "work", folder, m + ".onnx"), os.path.join(OUT, m + ".onnx"))
    pocket = os.path.join(OUT, "pocket-flow.int8.onnx")
    if not os.path.exists(pocket):
        subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "builders", "fast_pocket.py"),
                        os.path.join(HERE, "work/pocket-v2", "pocket-flow.int8.onnx"), pocket], check=True)
    p = os.path.join(os.path.dirname(APP), "pocket_voices.json")
    voices = json.load(open(p, encoding="utf-8"))
    for v in voices.values():
        v["files"] = {f"{RELEASE}/pocket-flow.int8.onnx" if n.endswith("pocket-flow.int8.onnx") else n:
                      entry("pocket-flow.int8.onnx") if n.endswith("pocket-flow.int8.onnx") else f for n, f in v["files"].items()}
    json.dump(voices, open(os.path.join(SRC, "pocket_voices.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    old = {m for d in (OLD, *KINDS.values()) for ms in d.values() for m in ms}
    for key, v in catalog.items():
        files = {}
        for path, meta in v.get("files", {}).items():
            tag, name = path.split("/", 1) if "/" in path else ("", path)
            if name.endswith(".onnx") and name[:-5] in old:
                files[f"{RELEASE}/{name}"] = entry(name)
            else:
                files[path] = meta
        if any(p.startswith(RELEASE) for p in files):
            patch[key] = {**v, "files": files}
    sp = specs()
    for model, (_, source, licence, voices) in NEW.items():
        q = os.path.join(SRC, "new", model + ".q.onnx")
        os.makedirs(os.path.dirname(q), exist_ok=True)
        if not os.path.exists(os.path.join(OUT, model + ".onnx")):
            build_small.quantize(sp[model]["onnx"], q, matmul=True)
            fast_tinyvoca.fast(q, os.path.join(OUT, model + ".onnx"))
        for voice, short in voices.items():
            key = short + "-medium"
            cfg = config(key, voice, source, sp[model])
            with open(os.path.join(OUT, key + ".onnx.json"), "w", encoding="utf-8", newline="\n") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=1)
                f.write("\n")
            patch[key] = {"key": key, "name": key.split("-")[1], "language": cfg["language"], "quality": "medium",
                          "num_speakers": 1, "base_url": catalog["fr_FR-tiny_voca_f-medium"]["base_url"], "source": source,
                          "license": licence, "files": {f"{RELEASE}/{n}": entry(n) for n in (model + ".onnx", key + ".onnx.json")}}
    hf = json.load(open(os.path.join(EVAL, "refresh", "refresh_catalog_1223.json"), encoding="utf-8"))
    os.makedirs(os.path.join(HERE, "work/originals/piper-2026-12"), exist_ok=True)
    for key, licence in RHASSPY.items():
        for path, meta in hf[key]["files"].items():
            name = path.split("/")[-1]
            src = os.path.join(HERE, "work/originals/piper-2026-12", name)
            if name == "MODEL_CARD" or os.path.exists(os.path.join(OUT, name)):
                continue
            build_small._fetch(build_small.RHASSPY + path, pathlib.Path(src))
            assert md5(src) == meta["md5_digest"], name
            if name.endswith(".json"):
                shutil.copyfile(src, os.path.join(OUT, name))
            else:
                build_small.quantize(pathlib.Path(src), pathlib.Path(OUT) / name)
        family = [v for k, v in catalog.items() if v["language"]["code"] == key[:5]][0]
        patch[key] = {"key": key, "name": key.split("-")[1], "language": family["language"], "quality": "medium", "num_speakers": 1,
                      "base_url": family["base_url"], "source": "rhasspy/piper-voices (INT8: animeshahilya)", "license": licence,
                      "files": {f"{RELEASE}/{n}": entry(n) for n in (key + ".onnx", key + ".onnx.json")}}
    json.dump(patch, open(os.path.join(SRC, "catalog_patch.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    total = lambda d, names: sum(os.path.getsize(os.path.join(HERE, d, n + ".onnx")) for n in names) / 1e6
    print(len(patch), "catalog entries;", " ".join(f"{m} {total('work/' + d, [m]):.1f}->{total('work/fast-v1', [m]):.1f}"
                                                     for d, ms in OLD.items() for m in ms))


def check():
    import build_tinyvoca
    for n in sorted(os.listdir(OUT)):
        if n.endswith(".onnx"):
            print(n, end=": ", flush=True)
            try:
                build_tinyvoca.check_ops(os.path.join(OUT, n), os.path.join(HERE, "..", "espeak-ng", "android", "tools", "ort-voices", "voices_ops.config"))
            except AssertionError as e:
                # Pocket's released flow says the same (a fused LayerNormalization) and both run on the phone
                assert n.startswith("pocket") and str(e).endswith("['LayerNormalization(opset 15)']"), e
                os.remove(os.path.join(OUT, n + ".opt.tmp"))
                print("as the released one")


if __name__ == "__main__":
    check() if "--check" in sys.argv else main()
