#!/usr/bin/env python3
"""Community tiny-voca models for the espeak-ng app (release tinyvc-v1).

  python build_tinyvc.py MODELS_DIR [LANG...]   (MODELS_DIR/<lang>/ holds the pinned onnx + json)

Each model was graded through the app's own path (scratch/voice-eval grade_tvc.py: this
fork's eSpeak IPA, the replace map below, ˈ/ˌ moved to the next vowel) and beat the
language's current voices. Writes work/tinyvc-v1/: one shared model per language
(build_tinyvoca's exact operator rewrites) and one config per shipped voice. `tokenize`
mirrors TinyVoca.ids for those configs.
"""
import json
import os
import sys

import build_tinyvoca

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work/tinyvc-v1")
APP_VOWELS = "aeiouæɐɑɒɔəɚɛɜɨɪʊʌᵻøœyɵɯ"  # TinyVoca.isVowel

# lang -> repo, commit, files, eSpeak voice, Piper language block, voices shipped {model voice: key name}
# (oddadmix's voices are named by their style in his model card: assistant, story)
MODELS = {
    "es": dict(repo="marcosmaceo/tiny-voca-es", commit="9898eaef9b245d7a5240156eed919ee1bd2a9b84",
               onnx="tiny-voca-es.onnx", cfg="tiny-voca-es.json", espeak="es", replace={},
               language=dict(code="es_ES", family="es", region="ES", name_native="Español",
                             name_english="Spanish", country_english="Spain"),
               voices={"F2": "tiny_voca_f", "M2": "tiny_voca_m"}),
    "fr": dict(repo="DanielSuncost/tiny-voca-fr", commit="73f7700f514e70eef3b459aedcc49829d41945d4",
               onnx="model.onnx", cfg="model.json", espeak="fr", replace={"-": "", "r": "ʁ", "ʊ": "u", "ɪ": "i"},
               language=dict(code="fr_FR", family="fr", region="FR", name_native="Français",
                             name_english="French", country_english="France"),
               voices={"FR_F1": "tiny_voca_f", "FR_M1": "tiny_voca_m"}),
    "ar": dict(repo="oddadmix/tiny-voca-arabic-v2.1", commit="8562a4eabc31f6d01f3c65ac96df4ad9f6af254b",
               onnx="model.onnx", cfg="model.json", espeak="ar",
               replace={"̪": "", "χ": "x", "e": "a", "ɐ": "a", "ɪ": "i", "(": "", ")": "",
                        # eSpeak's back a is "a." - its dot read as a full stop mid-word
                        "a.ː": "ɑː", "a.": "ɑ", "i.ː": "iː", "i.": "i",
                        # eSpeak marks ص ط only with the dental sign (س ت have none)
                        "s̪": "sˤ", "t̪": "tˤ"},
               geminates=True,
               language=dict(code="ar_JO", family="ar", region="JO", name_native="العربية",
                             name_english="Arabic", country_english="Jordan"),
               voices={"a000": "tiny_voca_assistant_f", "sm3": "tiny_voca_story_m", "sf1": "tiny_voca_story_f"}),
    "en": dict(repo="oddadmix/tiny-voca-english", commit="fdc1245c29917d7fc71192ebf7103370ca2a3195",
               onnx="model.onnx", cfg="model.json", espeak="en-us", replace={"r": "ɹ"},
               language=dict(code="en_US", family="en", region="US", name_native="English",
                             name_english="English", country_english="United States"),
               voices={"am6": "tiny_voca_assistant_m", "sf1": "tiny_voca_story_f"}),
}


def key(lang, name):
    return f"{MODELS[lang]['language']['code']}-{name}-medium"


def model_file(lang):
    return f"tiny-voca-{lang}.onnx"


def geminates(symbols):
    """eSpeak writes a doubled consonant with a length mark (dː, s̪ː); the model's own
    front end doubles it (shadda), and the lone ː had no token, so it was dropped."""
    r = {}
    for s in symbols:
        if s.startswith("<") or s in ",.?!;:…" or s[0] in "aiuɑ":
            continue
        r[s + "ː"] = s + s
    r.update({"s̪ː": "sˤsˤ", "t̪ː": "tˤtˤ", "χː": "xx"})
    return r


def replace_map(lang, symbols):
    m = MODELS[lang]
    return dict(m["replace"], **(geminates(symbols) if m.get("geminates") else {}))


def config(lang, src, voice):
    m = MODELS[lang]
    c = json.load(open(src, encoding="utf-8"))
    ids = {s: [i] for i, s in enumerate(c["symbols"])}
    ids.update({"_": [ids["<pad>"][0]], "^": [ids["<bos>"][0]], "$": [ids["<eos>"][0]]})
    return {"audio": {"sample_rate": c["sample_rate"], "quality": "medium"},
            "espeak": {"voice": m["espeak"]}, "language": m["language"], "dataset": "tiny_voca_" + lang,
            "phoneme_type": "tiny_voca", "phoneme_id_map": ids, "num_symbols": len(c["symbols"]),
            "num_speakers": 1, "speaker_id_map": {}, "default_speaker_id": c["voices"].index(voice),
            "hop_length": c["hop"], "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
            "tiny_voca": {"source": m["repo"], "voice": voice,
                          "replace": replace_map(lang, c["symbols"]), "fallback": {}, "stress": True}}


def tokenize(ipa, cfg):
    """TinyVoca.ids for a config with a "tiny_voca" block: (tokens, stress)."""
    tv = cfg["tiny_voca"]
    rep = sorted(tv["replace"].items(), key=lambda kv: -len(kv[0]))
    s, out, i = ipa.strip(), [], 0
    while i < len(s):
        for a, b in rep:
            if s.startswith(a, i):
                out.append(b)
                i += len(a)
                break
        else:
            out.append(s[i])
            i += 1
    s = "".join(out)
    m = cfg["phoneme_id_map"]
    keys = sorted((k for k in m if not k.startswith("<") and k not in "_^$"), key=len, reverse=True)
    ids, stress, in_word, pending, i = [m["^"][0]], [0], False, 0, 0
    while i < len(s):
        c = s[i]
        if c in "ˈˌ":
            pending = 0 if not tv["stress"] else 1 if c == "ˈ" else 2
            i += 1
            continue
        if c.isspace():
            if in_word:
                ids.append(m["<sp>"][0])
                stress.append(0)
            in_word, i = False, i + 1
            continue
        k = next((k for k in keys if s.startswith(k, i)), None)
        n = len(k) if k else 1
        if k is None:
            k = tv["fallback"].get(c)
            if k is None or k not in m:
                i += 1
                continue
        in_word = k not in ",.?!;:" or in_word
        st = 0
        if pending and any(v in k for v in APP_VOWELS):
            st, pending = pending, 0
        ids.append(m[k][0])
        stress.append(st)
        i += n
    if ids[-1] == m["<sp>"][0]:
        ids.pop()
        stress.pop()
    if not any(m.get(p, [None])[0] == ids[-1] for p in ",.?!;:"):
        ids.append(m["."][0])
        stress.append(0)
    ids.append(m["$"][0])
    stress.append(0)
    return ids, stress


def main(models_dir, langs):
    os.makedirs(OUT, exist_ok=True)
    for lang in langs:
        m, d = MODELS[lang], os.path.join(models_dir, lang)
        src_onnx, src_cfg = os.path.join(d, m["onnx"]), os.path.join(d, m["cfg"])
        out = os.path.join(OUT, model_file(lang))
        if not os.path.exists(out):
            vocab = len(json.load(open(src_cfg, encoding="utf-8"))["symbols"])
            build_tinyvoca.convert(src_onnx, out)
            build_tinyvoca.check(src_onnx, out, vocab=vocab)
            build_tinyvoca.check_ops(out)
        for voice, name in m["voices"].items():
            path = os.path.join(OUT, key(lang, name) + ".onnx.json")
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                json.dump(config(lang, src_cfg, voice), f, ensure_ascii=False, indent=1)
                f.write("\n")
            print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or list(MODELS))
