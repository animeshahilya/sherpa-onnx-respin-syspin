#!/usr/bin/env python3
"""Adds staged voices to the app's bundled catalog (extra_voices.json) and ranking (kept_voices.json).

  python add_catalog.py <espeak-ng checkout> tinyvanya|ckb|community2|studio|kartoffel|ninada

Sizes and MD5s are read from the staged release folder, so the catalog pins exactly the bytes
that get uploaded. An existing entry is replaced in place; kept_voices gets the language's new
order given below (its first voice is the recommended one).
"""
import hashlib
import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RELEASES = "https://github.com/animeshahilya/sherpa-onnx-respin-syspin/releases/download/"
RU = {"code": "ru_RU", "family": "ru", "region": "RU", "name_native": "Русский",
      "name_english": "Russian", "country_english": "Russia"}

SETS = {
    "tinyvanya": {
        "release": "tinyvanya-v1", "dir": "work/tinyvanya-v1",
        "voices": [("ru_RU-tiny_vanya_f-medium", "tiny_vanya_f", RU, "tiny-vanya-f1.onnx"),
                   ("ru_RU-tiny_vanya_m-medium", "tiny_vanya_m", RU, "tiny-vanya-m1.onnx")],
        "source": "region23/tiny-vanya (trained on Qwen3-TTS speech)",
        "license": "OpenRAIL (Dialogs; use restrictions apply), code Apache-2.0",
        # graded best in both rounds -> first; M after the voices it did not clearly beat
        "kept": {"ru": ["ru_RU-tiny_vanya_f-medium", "ru_RU-irina-medium", "ru_RU-ruslan-medium",
                        "ru_RU-tiny_voca_f-medium", "ru_RU-tiny_voca_m-medium", "ru_RU-tiny_vanya_m-medium"]},
    },
    "ckb": {
        "release": "ckb-v1", "dir": "work/ckb-v1",
        "voices": [("ckb_IQ-vekol-medium", "vekol", None, "vekol-ckb.onnx")],
        "source": "RevgeAI/vekol-tts-ckb-edge (Vekol, by Revge)",
        "license": "CC BY-NC 4.0",
        "kept": {"ckb": ["ckb_IQ-vekol-medium"]},
    },
    # build_community2.py's catalog patch, put beside the staged files
    "community2": {
        "patch": ["work/community-v2-catalog_patch.json"],
        # each graded better than the voice there was, by labels and by sentences
        "kept": {"zh": ["zh_CN-tiny_voca_f-medium", "zh_CN-tiny_voca_m-medium", "zh_CN-huayan-medium"],
                 "ko": ["ko_KR-tiny_voca_m-medium", "ko_KR-tiny_voca_f-medium", "ko_KR-kss-medium"],
                 "uz": ["uz_UZ-tiny_voca_nilufar-medium", "uz_UZ-tiny_voca_bekzod-medium", "uz_UZ-cv30fd02-medium"],
                 "id": ["id_ID-tiny_voca_m-medium", "id_ID-tiny_voca_f-medium", "id_ID-news_tts-medium"],
                 "bg": ["bg_BG-glas_m1-medium", "bg_BG-glas_m2-medium", "bg_BG-glas_f1-medium", "bg_BG-dimitar-medium"]},
    },
    # Kale (build_kale.py), Ada, German, Kazakh and the English model's other styles, 2026-12-28. By the mean of two rounds
    # (scratch/voice-eval, studio-en-2026-12-28/results.md); a language's order starts with these, the rest follow.
    "studio": {
        "patch": ["work/community-v2-catalog_patch.json", "work/kitten-v4/catalog_entries.json"],
        "first": {"en": ["en_US-tiny_voca_assistant_m-medium", "en_US-tiny_voca_assistant_f-medium",
                         "en_US-kale_earl_jazz-medium", "en_US-tiny_voca_promo_m-medium",
                         "en_US-kale_frankie_detective-medium",
                         "en_US-kale_magnus_trailer-medium", "en_US-kale_darlene_rough-medium",
                         "en_US-kale_owen_host-medium", "en_US-kale_toby_playful-medium",
                         "en_US-tiny_voca_ada-medium", "en_US-tiny_voca_story_f-medium",
                         "en_US-kitten_vincent-medium", "en_US-kale_simone_deep-medium",
                         "en_US-pocket_alba-medium", "en_US-tiny_voca_news_f-medium",
                         "en_US-tiny_voca_news_m-medium",
                         "en_US-kale_kenzie_lively-medium", "en_GB-kale_amy_news-medium",
                         "en_GB-kale_jack_news-medium"]},
        "kept": {"de": ["de_DE-kitten_lukas-medium", "de_DE-kitten_mia-medium", "de_DE-kitten_paul-medium",
                        "de_DE-tiny_voca_m-medium", "de_DE-kitten_anna-medium", "de_DE-tiny_voca_f-medium",
                        "de_DE-thorsten-high", "de_DE-thorsten_scratch-medium"],
                 "kk": ["kk_KZ-tiny_voca_f-medium", "kk_KZ-tiny_voca_m-medium", "kk_KZ-issai-high"]},
    },
    # build_kartoffel.py: 6.6, 7.5 and 6.5 wrong characters in 100, Kitten Mia 10.0 in the same run
    # (scratch/voice-eval, tiny-voca-2026-12-29/results.md)
    "kartoffel": {
        "patch": ["work/community-v3-catalog_patch.json"],
        "first": {"de": ["de_DE-tiny_voca_m2-medium", "de_DE-tiny_voca_f2-medium", "de_DE-tiny_voca_m3-medium"]},
    },
    # build_ninada.py, wrong characters in 100 beside the voices there were (scratch/voice-eval ind30_grade.py, IndicConformer):
    # Odia 8.7 and 9.4 (Ananya 18.9), Sanskrit 5.1 (Vedant 4.5), Punjabi 7.0 (Harpreet 7.8, Simran 9.5),
    # Gujarati 14.7 (Google 11.5, Jay 17.9); the user heard them, 2026-12-30
    "ninada": {
        "release": "ninada-v1", "dir": "work/ninada-v1",
        "voices": [(f"{l}_IN-ninada_{g}-medium", f"ninada_{g}", None, f"{l}_IN-ninada_{g}-medium.onnx")
                   for l, g in (("or", "m"), ("or", "f"), ("sa", "f"), ("gu", "m"), ("pa", "m"))],
        "source": "gnumanth/ninada (trained on AI4Bharat Rasa)",
        "license": "CC BY 4.0",
        "kept": {"or": ["or_IN-ninada_m-medium", "or_IN-ninada_f-medium", "or_IN-ananya-medium"],
                 "sa": ["sa_IN-vedant-medium", "sa_IN-ninada_f-medium"],
                 "pa": ["pa_IN-tiny_voca_indic-medium", "pa_IN-ninada_m-medium", "pa_IN-harpreet-medium", "pa_IN-simran-medium"],
                 "gu": ["gu_IN-tiny_voca_indic-medium", "gu_IN-nita-medium", "gu_IN-google-medium", "gu_IN-ninada_m-medium",
                        "gu_IN-jay-medium"]},
    },
    # Three more languages of the Indic tiny-voca model the app has (configs only), build_tinyindic.py: Odia 5.2 wrong
    # characters in 100 (Ninada 8.9 and 9.6), Manipuri 3.8, Sindhi 10.7 by its consonants; the user heard them, 2026-12-30
    "tinyindic2": {
        "release": "tinyindic-v2", "dir": "work/tinyindic-v2",
        "voices": [(f"{l}_IN-tiny_voca_indic-medium", "tiny_voca_indic", None, "fast-v1/tiny-voca-indic.onnx") for l in ("or", "sd", "mni")],
        "source": "RL10x/tiny-voca-indic-30m (trained on AI4Bharat Rasa)",
        "license": "CC-BY-4.0",
        "first": {l: [f"{l}_IN-tiny_voca_indic-medium"] for l in ("or", "sd", "mni")},
    },
}


def info(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return {"size_bytes": os.path.getsize(path), "md5_digest": h.hexdigest()}


def main(checkout, name):
    s = SETS[name]
    piper = os.path.join(checkout, "android", "assets", "piper")
    extra_p, kept_p = os.path.join(piper, "extra_voices.json"), os.path.join(piper, "kept_voices.json")
    extra = json.load(open(extra_p, encoding="utf-8"))
    kept = json.load(open(kept_p, encoding="utf-8"))
    if "patch" in s:
        for patch in s["patch"]:
            extra.update(json.load(open(os.path.join(BASE, patch), encoding="utf-8")))
    d = os.path.join(BASE, s.get("dir", ""))
    for key, short, lang, model in s.get("voices", []):
        cfg_name = key + ".onnx.json"
        cfg = json.load(open(os.path.join(d, cfg_name), encoding="utf-8"))
        extra[key] = {"key": key, "name": short, "language": lang or cfg["language"], "quality": "medium",
                      "num_speakers": 1, "base_url": RELEASES, "source": s["source"], "license": s["license"],
                      "files": {(model if "/" in model else f"{s['release']}/{model}"): info(os.path.join(BASE, "work", model) if "/" in model else os.path.join(d, model)),
                                f"{s['release']}/{cfg_name}": info(os.path.join(d, cfg_name))}}
    for lang, first in s.get("first", {}).items():
        assert all(k in extra or k in kept.get(lang, []) for k in first), lang
        kept[lang] = first + [k for k in kept.get(lang, []) if k not in first]
    for lang, order in s.get("kept", {}).items():
        missing = [k for k in kept.get(lang, []) if k not in order]
        assert not missing, f"{lang}: the new order drops {missing}"
        kept[lang] = order
    kept = dict(sorted(kept.items()))
    with open(extra_p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(extra, f, ensure_ascii=False, indent=2)
        f.write("\n")
    with open(kept_p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(kept, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("updated", extra_p, kept_p)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
