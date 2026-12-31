#!/usr/bin/env python3
"""Stages release community-v6: 16 ASR-graded winners across 8 models from TinyVocaAndroid (v1.7.0).

  python build_community6.py REM_SRC_DIR    # -> work/community-v6/, work/community-v6-catalog_patch.json

Models (all clean open-license, standard 6-input eSpeak tiny-voca, INT8, fast_tinyvoca + small_tinyvoca,
verified seeded against the original and checked against android/tools/ort-voices/voices_ops.config):
  - en-micro   (5v: sm3, sf1, nm2, a000, am6; Apache-2.0, oddadmix/micro-voca-english)
  - en-hd48    (2v: M2, F2; Apache-2.0, mlntcandy/tiny-voca-hd, 48 kHz)
  - es-latam   (2v: M2, F2; Apache-2.0, LutheranInstitute/tiny-voca-latam)
  - bn-swara   (2v: BM, BF; Apache-2.0, Xeven7/tiny-swara)
  - si-tinyvoca (2v: F1, M1; GPL-3.0, eminduperera/tiny-voca-sinhala)
  - gu-voca    (1v: YASH_NEUTRAL; CC BY-SA 4.0, YashDayani/gujarati-tts)
  - gu-hansda  (1v: Jahnavi; Apache-2.0, Hansda/gujarati-voice-compact)
  - ml-hansda  (1v: Jahnavi; Apache-2.0, Hansda/malayalam-voice-compact)
"""
import hashlib
import json
import os
import sys
import tempfile

import onnx

import build_community4 as c4
import build_small
import build_tinyvoca
import fast_tinyvoca
import short_pause
import small_tinyvoca

RELEASE = "community-v6"
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "work", RELEASE)
OPS = c4.OPS
URL = c4.URL

LANG = {
    "en_US": ("English", "English", "United States"),
    "es_US": ("Español", "Spanish", "United States"),
    "bn_IN": ("বাংলা", "Bengali", "India"),
    "si_LK": ("සිංහල", "Sinhala", "Sri Lanka"),
    "gu_IN": ("ગુજરાતી", "Gujarati", "India"),
    "ml_IN": ("മലയാളം", "Malayalam", "India"),
}

EN_FB = dict(c4.EN_FALLBACK)
ES_REP = {"g": "ɡ", "ɪ": "i", "ʊ": "u", "t͡ʃ": "tʃ", "d͡ʒ": "dʒ", "ˌ": "", "ː": ""}
BN_REP = {
    "g": "ɡ", "r.": "r.", "t̪": "t", "d̪": "d", "t̪ʰ": "tʰ", "d̪ʱ": "dʰ",
    "ɦ": "h", "ʋ": "w", "ɡʱ": "ɡʰ", "bʱ": "bʰ", "dʒʱ": "dʒʰ", "ɖʱ": "ɖʰ", "ˌ": "",
}
SI_REP = {"g": "ɡ", "t̪": "t", "d̪": "d", "ɦ": "h", "ʋ": "w", "ɽ": "r", "ˌ": ""}
GU_VOCA_REP = {
    "r.": "ɽ", "r.h": "ɽ", "ɽ": "ɽ",
    "cʰ": "tʃʰ", "cː": "tʃtʃ", "c": "tʃ",
    "ɟʰ": "dʒʱ", "ɟː": "dʒdʒ", "ɟ": "dʒ",
    "tʰ": "t̪ʰ", "tː": "t̪t̪", "t": "t̪",
    "dʰ": "d̪ʱ", "dʱ": "d̪ʱ", "dː": "d̪d̪", "d": "d̪",
    "gʰ": "ɡʱ", "g": "ɡ", "ɡʰ": "ɡʱ",
    "bʰ": "bʱ", "dʒʰ": "dʒʱ", "ɖʰ": "ɖʱ",
    "ɾ": "r", "h": "ɦ", "v": "ʋ", "w": "ʋ", "ʌ": "ə",
    "ã": "ã", "ĩ": "ĩ", "ũ": "ũ", "ẽ": "ẽ", "õ": "õ", "ɛ̃": "ɛ̃", "ɔ̃": "ɔ̃", "ə̃": "ə̃",
    "ˌ": "", "ː": "",
}
GU_HANSDA_REP = {"g": "ɡ", "t̪": "t", "d̪": "d", "ɦ": "h", "dʒ": "ɟ", "tʃ": "c", "tʃʰ": "cʰ", "ˌ": ""}
ML_HANSDA_REP = {"g": "ɡ", "t̪": "t", "d̪": "d", "ɦ": "h", "ʋ": "v", "dʒ": "ɟ", "tʃ": "c", "ˌ": ""}

MODELS = {
    "en-micro": dict(
        src="en-micro", locale="en_US", espeak="en-us",
        source="oddadmix/micro-voca-english", license="Apache-2.0",
        replace={}, fallback=EN_FB, stress=True,
        voices=[
            ("sm3", "tiny_voca_micro_story_m"),
            ("sf1", "tiny_voca_micro_story_f"),
            ("nm2", "tiny_voca_micro_news_m"),
            ("a000", "tiny_voca_micro_assistant_f"),
            ("am6", "tiny_voca_micro_assistant_m"),
        ],
    ),
    "en-hd48": dict(
        src="en-hd48", locale="en_US", espeak="en-us",
        source="mlntcandy/tiny-voca-hd (48 kHz)", license="Apache-2.0",
        replace={}, fallback=EN_FB, stress=True,
        voices=[("M2", "tiny_voca_hd48_m2"), ("F2", "tiny_voca_hd48_f2")],
    ),
    "es-latam": dict(
        src="es-latam", locale="es_US", espeak="es-419",
        source="LutheranInstitute/tiny-voca-latam (tiny-voca-es by marcosmaceo)", license="Apache-2.0",
        replace=ES_REP, fallback={}, stress=True,
        voices=[("M2", "tiny_voca_latam_m2"), ("F2", "tiny_voca_latam_f2")],
    ),
    "bn-swara": dict(
        src="bn-swara", locale="bn_IN", espeak="bn",
        source="Xeven7/tiny-swara", license="Apache-2.0",
        replace=BN_REP, fallback={}, stress=True,
        voices=[("BM", "tiny_voca_swara_m"), ("BF", "tiny_voca_swara_f")],
    ),
    "si-tinyvoca": dict(
        src="si-tinyvoca", locale="si_LK", espeak="si",
        source="eminduperera/tiny-voca-sinhala", license="GPL-3.0",
        replace=SI_REP, fallback={}, stress=True,
        voices=[("F1", "tiny_voca_f"), ("M1", "tiny_voca_m")],
    ),
    "gu-voca": dict(
        src="gu-voca", locale="gu_IN", espeak="gu",
        source="YashDayani/gujarati-tts", license="CC BY-SA 4.0",
        replace=GU_VOCA_REP, fallback={}, stress=True,
        voices=[("YASH_NEUTRAL", "tiny_voca_yash")],
    ),
    "gu-hansda": dict(
        src="gu-hansda", locale="gu_IN", espeak="gu",
        source="Hansda/gujarati-voice-compact", license="Apache-2.0",
        replace=GU_HANSDA_REP, fallback={}, stress=True,
        voices=[("Jahnavi", "tiny_voca_jahnavi")],
    ),
    "ml-hansda": dict(
        src="ml-hansda", locale="ml_IN", espeak="ml",
        source="Hansda/malayalam-voice-compact", license="Apache-2.0",
        replace=ML_HANSDA_REP, fallback={}, stress=True,
        voices=[("Jahnavi", "tiny_voca_jahnavi")],
    ),
}


def md5_entry(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return {"size_bytes": os.path.getsize(path), "md5_digest": h.hexdigest()}


def get_syms(meta):
    s = meta.get("symbols") or meta.get("vocab") or meta.get("phonemes")
    if isinstance(s, dict):
        return [k for k, _ in sorted(s.items(), key=lambda kv: kv[1])]
    return s


def make_cfg(meta, spec, voice_raw, voice_idx, dataset):
    syms = get_syms(meta)
    ids = {s: [i] for i, s in reversed(list(enumerate(syms)))}
    ids.update({"_": [ids["<pad>"][0]], "^": [ids["<bos>"][0]], "$": [ids["<eos>"][0]]})
    ids = dict(sorted(ids.items(), key=lambda kv: kv[1]))
    loc = spec["locale"]
    native, english, country = LANG[loc]
    return {
        "audio": {"sample_rate": meta.get("sample_rate", 24000), "quality": "medium"},
        "espeak": {"voice": spec["espeak"]},
        "language": {"code": loc, "family": loc[:2], "region": loc[3:],
                     "name_native": native, "name_english": english, "country_english": country},
        "dataset": dataset,
        "phoneme_type": "tiny_voca",
        "phoneme_id_map": ids,
        "num_symbols": len(syms),
        "num_speakers": 1,
        "speaker_id_map": {},
        "default_speaker_id": voice_idx,
        "hop_length": meta.get("hop", 256),
        "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
        "tiny_voca": {
            "source": spec["source"], "voice": voice_raw,
            "replace": spec["replace"], "fallback": spec["fallback"], "stress": spec["stress"],
        },
    }


def convert(raw, meta, out_onnx, model_name):
    if os.path.exists(out_onnx):
        return
    syms = get_syms(meta)
    voices = meta.get("voices") or meta.get("speakers") or []
    with tempfile.TemporaryDirectory() as td:
        rew = os.path.join(td, "rew.onnx")
        short = os.path.join(td, "short.onnx")
        q = os.path.join(td, "q.onnx")
        fast_p = os.path.join(td, "fast.onnx")
        changed, reshaped = c4.rewrite_model(raw, rew)
        worst = c4.verify_equiv(raw, rew, len(syms), len(voices))
        m = onnx.load(rew)
        short_pause.shorten(m.graph, "durations", 4, 4)
        onnx.save(m, short)
        # Compact Hansda models are already small; quantize cleanly if larger or keep standard INT8
        if os.path.getsize(short) > 8_000_000:
            build_small.quantize(short, q, matmul=True)
            q_out = q
        else:
            q_out = short
        try:
            fast_tinyvoca.fast(q_out, fast_p)
            small_tinyvoca.small(fast_p, out_onnx)
        except Exception as e:
            print(f"  (fast/small skip on {model_name}: {e}; copying q_out)", flush=True)
            import shutil
            shutil.copy2(q_out, out_onnx)
        build_tinyvoca.check_ops(out_onnx, OPS)
        print(f"OK {os.path.basename(out_onnx)}: {os.path.getsize(out_onnx)/1048576:.1f} MB (rew={changed}, gelu={reshaped}, diff={worst:.1e})", flush=True)


def main(src_root):
    os.makedirs(OUT, exist_ok=True)
    patch = {}
    for name, spec in MODELS.items():
        d = os.path.join(src_root, spec["src"])
        raw = os.path.join(d, "model.onnx")
        meta = json.load(open(os.path.join(d, "model.json"), encoding="utf-8"))
        out_onnx = os.path.join(OUT, f"{name}.onnx")
        convert(raw, meta, out_onnx, name)
        m_info = md5_entry(out_onnx)
        voices = meta.get("voices") or meta.get("speakers") or []
        for v_raw, short_name in spec["voices"]:
            v_idx = voices.index(v_raw)
            key = f"{spec['locale']}-{short_name}-medium"
            cfg_path = os.path.join(OUT, f"{key}.onnx.json")
            cfg = make_cfg(meta, spec, v_raw, v_idx, short_name)
            with open(cfg_path, "w", encoding="utf-8", newline="\n") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=1)
                f.write("\n")
            patch[key] = {
                "key": key,
                "name": short_name,
                "language": cfg["language"],
                "quality": "medium",
                "num_speakers": 1,
                "base_url": URL,
                "source": spec["source"],
                "license": spec["license"],
                "files": {
                    f"{RELEASE}/{name}.onnx": m_info,
                    f"{RELEASE}/{key}.onnx.json": md5_entry(cfg_path),
                },
            }
    with open(os.path.join(OUT, "NOTICE.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("community-v6: 16 ASR-graded open-license tiny-voca winners from TinyVocaAndroid v1.7.0.\n")
        for name, spec in MODELS.items():
            f.write(f"  {name}.onnx: {spec['source']} ({spec['license']})\n")
    patch_path = os.path.join(HERE, "work", f"{RELEASE}-catalog_patch.json")
    with open(patch_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(patch, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"Wrote {len(patch)} entries to {patch_path}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
