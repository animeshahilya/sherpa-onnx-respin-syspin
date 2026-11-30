#!/usr/bin/env python3
"""KittenTTS 2 Nano (KittenML/kitten-tts-2-nano, Apache-2.0) for the espeak-ng app.

The models are used as published (int8 weights, 17 MB a language): the app's
ONNX Runtime gained the kernels they need (LSTM, Resize, Atan, Floor, Greater,
Round, LessOrEqual at opset 17; android/tools/ort-voices/voices_ops.config)
rather than rewriting them. Each voice is its own app voice over its
language's shared model, as the Rasa speakers and tiny-voca: a config
(phoneme_type "kitten") and its style pack, KittenML's voices_<lang>.npz row
table (510 x 256 float32, the row picked by token count), stored raw
(little-endian) as a companion file.

The app feeds them its own eSpeak NG IPA: ids are [0] + one per IPA character
+ [10, 0] (kittenml 0.9.8 kittentts2_tiny); durations are frames of 600
samples. kittenml's phonemizer v1 is misaki: non-English languages get
EspeakG2P's folds of tied eSpeak IPA (a^ɪ -> I, t^s -> ʦ...), English misaki's
EspeakFallback table onto its US set (flap T, ᵊ, no ː), since the English
model learned misaki's dictionary phonemes. The config's kitten.replace
carries that table; a non-empty one makes the app ask eSpeak for ties. Hindi
(kitten-v1) has none: eSpeak ties nothing in Hindi. Graded that way
(scratch/voice-eval grade_kitten2.py, grade_kitten2_multi.py).

  python build_kitten.py <kitten-tts-2-nano dir> <out dir> <release> <lang> [<lang> ...]
    kitten-v1: hi        kitten-v2: en de pt it
"""
import hashlib
import json
import os
import shutil
import sys

import numpy as np

HOP = 600
BASE = "https://github.com/animeshahilya/sherpa-onnx-respin-syspin/releases/download/"
# misaki EspeakG2P (every language but English)
E2M = {'a^ɪ': 'I', 'a^ʊ': 'W', 'd^z': 'ʣ', 'd^ʒ': 'ʤ', 'e^ɪ': 'A', 'o^ʊ': 'O', 'ə^ʊ': 'Q',
       's^s': 'S', 't^s': 'ʦ', 't^ʃ': 'ʧ', 'ɔ^ɪ': 'Y'}
# misaki EspeakFallback, American
E2M_EN = {'ʔˌn̩': 'tᵊn', 'ʔn̩': 'tᵊn', 'ʔn': 'tᵊn', 'ʔ': 't', 'a^ɪ': 'I', 'a^ʊ': 'W',
          'd^ʒ': 'ʤ', 'e': 'A', 'e^ɪ': 'A', 'r': 'ɹ', 't^ʃ': 'ʧ', 'x': 'k', 'ç': 'k', 'ɐ': 'ə',
          'ɔ^ɪ': 'Y', 'ə^l': 'ᵊl', 'ɚ': 'əɹ', 'ɬ': 'l', 'ʲ': '', 'ɜːɹ': 'ɜɹ', 'ɝ': 'ɜɹ',
          'o^ʊ': 'O', 'ə^ʊ': 'Q', 'ː': '', 'ɾ': 'T'}
LANGS = {
    "hi": {"espeak": "hi", "replace": None, "language": {
        "code": "hi_IN", "family": "hi", "region": "IN", "name_native": "हिन्दी",
        "name_english": "Hindi", "country_english": "India"}},
    "en": {"espeak": "en-us", "replace": E2M_EN, "language": {
        "code": "en_US", "family": "en", "region": "US", "name_native": "English",
        "name_english": "English", "country_english": "United States"}},
    "de": {"espeak": "de", "replace": E2M, "language": {
        "code": "de_DE", "family": "de", "region": "DE", "name_native": "Deutsch",
        "name_english": "German", "country_english": "Germany"}},
    "pt": {"espeak": "pt-br", "replace": E2M, "language": {
        "code": "pt_BR", "family": "pt", "region": "BR", "name_native": "Português",
        "name_english": "Portuguese", "country_english": "Brazil"}},
    "it": {"espeak": "it", "replace": E2M, "language": {
        "code": "it_IT", "family": "it", "region": "IT", "name_native": "Italiano",
        "name_english": "Italian", "country_english": "Italy"}},
}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    src, out, release, langs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    os.makedirs(out, exist_ok=True)
    vocab = json.load(open(os.path.join(src, "vocab.json"), encoding="utf-8"))
    ids = {k: [v] for k, v in vocab.items()}
    # Piper's pad/start/end names: id 0 both ends, 10 closes (kittenml END_TOKEN)
    ids.update({"_": [0], "^": [0], "$": [10]})
    voices = json.load(open(os.path.join(src, "config.json"), encoding="utf-8"))["voices"]
    catalog = {}
    for lang in langs:
        spec = LANGS[lang]
        language = spec["language"]
        code = language["code"]
        model_name = f"kitten-2-nano-{lang}.onnx"
        model = os.path.join(out, model_name)
        shutil.copyfile(os.path.join(src, f"kitten_tts_2_nano_{lang}.onnx"), model)
        packs = np.load(os.path.join(src, f"voices_{lang}.npz"))
        for v in voices[lang]:
            voice = v["key"]
            key = f"{code}-kitten_{voice}-medium"
            style = os.path.join(out, f"{key}.style.bin")
            table = packs[voice].astype("<f4")
            assert table.shape == (510, 256), table.shape
            table.tofile(style)
            kitten = {"source": "KittenML/kitten-tts-2-nano", "voice": voice, "name": v["description"],
                      "rows": 510, "dim": 256,
                      "files": {"style.bin": {"path": f"{release}/{key}.style.bin",
                                              "size_bytes": os.path.getsize(style),
                                              "md5_digest": md5(style)}}}
            if spec["replace"]:
                # longest first, as misaki applies them; the app sorts the same way
                kitten["replace"] = dict(sorted(spec["replace"].items(), key=lambda kv: -len(kv[0])))
            cfg = {"audio": {"sample_rate": 24000, "quality": "medium"},
                   "espeak": {"voice": spec["espeak"]}, "language": language, "dataset": f"kitten_{voice}",
                   "phoneme_type": "kitten", "phoneme_id_map": ids, "num_symbols": 178,
                   "num_speakers": 1, "speaker_id_map": {}, "hop_length": HOP,
                   "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
                   "kitten": kitten}
            path = os.path.join(out, key + ".onnx.json")
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=1)
                f.write("\n")
            catalog[key] = {
                "key": key, "name": f"kitten_{voice}", "language": language, "quality": "medium",
                "num_speakers": 1, "base_url": BASE,
                "source": "KittenML/kitten-tts-2-nano", "license": "Apache-2.0",
                "files": {f"{release}/{model_name}": {"size_bytes": os.path.getsize(model), "md5_digest": md5(model)},
                          f"{release}/{key}.onnx.json": {"size_bytes": os.path.getsize(path), "md5_digest": md5(path)}},
                "extra_files": {"style.bin": {"size_bytes": os.path.getsize(style), "md5_digest": md5(style)}}}
            print("wrote", path)
    with open(os.path.join(out, "catalog_entries.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=1)
    if os.path.exists(os.path.join(src, "README.md")):
        shutil.copyfile(os.path.join(src, "README.md"), os.path.join(out, "KITTEN-README.md"))


if __name__ == "__main__":
    main()
