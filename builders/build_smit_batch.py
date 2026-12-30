#!/usr/bin/env python3
"""Converts remaining Smit-TV voices into two cleanly separated releases:
  - work/personal-v1/   (Android-only NC / author-permission: en-john-anastasia, ru-denis-nastya)
  - work/community-v5/  (Clean open-license HD: en-kokoro-hd [Apache-2.0], kk-hd [CC BY 4.0])

  python build_smit_batch.py SMIT_SRC_DIR
"""
import hashlib
import json
import os
import sys
import tempfile

import onnx

import build_community4 as c4
import build_phoebe as bp
import build_small
import build_tinyru
import build_tinyvoca
import fast_tinyvoca
import short_pause
import small_tinyvoca

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPS = c4.OPS
URL = c4.URL


def md5_entry(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return {"size_bytes": os.path.getsize(path), "md5_digest": h.hexdigest()}


def make_cfg(meta, espeak, locale, native, english, country, source, voice_raw, voice_idx, dataset,
             replace, fallback, stress=True, reader=None):
    syms = meta["symbols"]
    ids = {s: [i] for i, s in reversed(list(enumerate(syms)))}
    ids.update({"_": [ids["<pad>"][0]], "^": [ids["<bos>"][0]], "$": [ids["<eos>"][0]]})
    ids = dict(sorted(ids.items(), key=lambda kv: kv[1]))
    tv = {"source": source, "voice": voice_raw, "replace": replace, "fallback": fallback, "stress": stress}
    if reader:
        tv["reader"] = reader
    return {
        "audio": {"sample_rate": meta["sample_rate"], "quality": "medium"},
        "espeak": {"voice": espeak},
        "language": {"code": locale, "family": locale[:2], "region": locale[3:],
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
        "tiny_voca": tv,
    }


def build_single(raw, meta, out_onnx, shorten=True):
    if os.path.exists(out_onnx):
        return
    with tempfile.TemporaryDirectory() as td:
        rew = os.path.join(td, "rew.onnx")
        short = os.path.join(td, "short.onnx")
        q = os.path.join(td, "q.onnx")
        fast_p = os.path.join(td, "fast.onnx")
        changed, reshaped = c4.rewrite_model(raw, rew)
        worst = c4.verify_equiv(raw, rew, len(meta["symbols"]), len(meta["voices"]))
        if shorten:
            m = onnx.load(rew)
            short_pause.shorten(m.graph, "durations", 4, 4)
            onnx.save(m, short)
            q_in = short
        else:
            q_in = rew
        build_small.quantize(q_in, q, matmul=True)
        fast_tinyvoca.fast(q, fast_p)
        small_tinyvoca.small(fast_p, out_onnx)
        build_tinyvoca.check_ops(out_onnx, OPS)
        print(f"OK {os.path.basename(out_onnx)}: {os.path.getsize(out_onnx)/1048576:.1f} MB (rew={changed}, gelu={reshaped}, diff={worst:.1e})")


def build_stitched(folder, meta, out_onnx):
    if os.path.exists(out_onnx):
        return
    with tempfile.TemporaryDirectory() as td:
        enc_p = os.path.join(folder, "model.onnx")
        dec_p = os.path.join(folder, "decoder.onnx")
        stitched = os.path.join(td, "stitched.onnx")
        rew = os.path.join(td, "rew.onnx")
        bp.stitch_phoebe_hd(enc_p, dec_p, stitched)
        bp.verify_en_hd(enc_p, dec_p, stitched, len(meta["symbols"]))
        changed, reshaped = c4.rewrite_model(stitched, rew)
        build_small.quantize(rew, out_onnx, matmul=True)
        build_tinyvoca.check_ops(out_onnx, OPS)
        print(f"OK {os.path.basename(out_onnx)}: {os.path.getsize(out_onnx)/1048576:.1f} MB (rew={changed}, gelu={reshaped})")


def emit(out_dir, release, patch, model_path, meta, espeak, locale, native, english, country,
         source, license_text, voices_spec, replace, fallback, reader=None):
    m_info = md5_entry(model_path)
    m_name = os.path.basename(model_path)
    for v_idx, v_raw, short_name in voices_spec:
        key = f"{locale}-{short_name}-medium"
        cfg_path = os.path.join(out_dir, f"{key}.onnx.json")
        cfg = make_cfg(meta, espeak, locale, native, english, country, source.split(" (")[0],
                       v_raw, v_idx, short_name, replace, fallback, stress=True, reader=reader)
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
            "source": source,
            "license": license_text,
            "files": {
                f"{release}/{m_name}": m_info,
                f"{release}/{key}.onnx.json": md5_entry(cfg_path),
            },
        }


def main(src_root):
    # --- Release 1: personal-v1 (Android-only NC / author-permission voices) ---
    p_dir = os.path.join(HERE, "work", "personal-v1")
    os.makedirs(p_dir, exist_ok=True)
    p_patch = {}

    ja_dir = os.path.join(src_root, "en-john-anastasia")
    ja_meta = json.load(open(os.path.join(ja_dir, "model.json"), encoding="utf-8"))
    ja_out = os.path.join(p_dir, "john-anastasia-en.onnx")
    build_single(os.path.join(ja_dir, "model.onnx"), ja_meta, ja_out)
    emit(p_dir, "personal-v1", p_patch, ja_out, ja_meta, "en-us", "en_US", "English", "English", "United States",
         "Smit-TV/TinyVocaAndroid (VoxCPM2 synthetic voices)",
         "Free for non-commercial use only, shared by permission of the author (Android app only)",
         [(0, "Anastasia", "tiny_voca_anastasia"), (1, "John", "tiny_voca_john")], {}, c4.EN_FALLBACK)

    dn_dir = os.path.join(src_root, "ru-denis-nastya")
    dn_meta = json.load(open(os.path.join(dn_dir, "model.json"), encoding="utf-8"))
    dn_out = os.path.join(p_dir, "denis-nastya-ru.onnx")
    build_single(os.path.join(dn_dir, "model.onnx"), dn_meta, dn_out)
    emit(p_dir, "personal-v1", p_patch, dn_out, dn_meta, "ru", "ru_RU", "Русский", "Russian", "Russia",
         "Smit-TV/TinyVocaAndroid (VoxCPM2 synthetic voices)",
         "Free for non-commercial use only, shared by permission of the author (Android app only)",
         [(0, "Настя", "tiny_voca_nastya"), (1, "Денис", "tiny_voca_denis")], dict(build_tinyru.REPLACE), {})

    with open(os.path.join(p_dir, "NOTICE.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(
            "personal-v1: author-permission, non-commercial voices from Smit-TV/TinyVocaAndroid (Android app only).\n"
            "Separate from the app's GPL license. Do not redistribute commercially or bundle in the NVDA add-on.\n"
            "john-anastasia-en.onnx: VoxCPM2 synthetic voices, based on n4ze3m/tiny-voca (Apache-2.0).\n"
            "denis-nastya-ru.onnx:   VoxCPM2 synthetic voices, based on egnch/tiny-voca-ru (Apache-2.0).\n"
        )
    with open(os.path.join(HERE, "work", "personal-v1-catalog_patch.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(p_patch, f, ensure_ascii=False, indent=2)
        f.write("\n")

    # --- Release 2: community-v5 (Clean open-license HD voices: Android + NVDA) ---
    c_dir = os.path.join(HERE, "work", "community-v5")
    os.makedirs(c_dir, exist_ok=True)
    c_patch = {}

    khd_dir = os.path.join(src_root, "en-kokoro-hd")
    khd_meta = json.load(open(os.path.join(khd_dir, "model.json"), encoding="utf-8"))
    khd_out = os.path.join(c_dir, "kokoro-hd-en.onnx")
    build_stitched(khd_dir, khd_meta, khd_out)
    emit(c_dir, "community-v5", c_patch, khd_out, khd_meta, "en-us", "en_US", "English", "English", "United States",
         "Smit-TV/TinyVocaAndroid (en-kokoro-hd, tiny-voca + Vocos)",
         "Apache-2.0",
         [(0, "Jessica F", "tiny_voca_jessica_hd"), (1, "Adam M", "tiny_voca_adam_hd")], {}, c4.EN_FALLBACK)

    kk_dir = os.path.join(src_root, "kk-hd")
    kk_meta = json.load(open(os.path.join(kk_dir, "model.json"), encoding="utf-8"))
    kk_out = os.path.join(c_dir, "tiny-voca-kk-hd.onnx")
    build_stitched(kk_dir, kk_meta, kk_out)
    emit(c_dir, "community-v5", c_patch, kk_out, kk_meta, "kk", "kk_KZ", "қазақша", "Kazakh", "Kazakhstan",
         "Smit-TV/TinyVocaAndroid (kk-hd, ISSAI KazakhTTS)",
         "CC BY 4.0",
         [(0, "Raya F", "tiny_voca_raya_hd"), (1, "Iseke M", "tiny_voca_iseke_hd")], {}, {}, reader="kazakh")

    with open(os.path.join(c_dir, "NOTICE.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(
            "community-v5: open-license HD tiny-voca + Vocos voices (stitched single-graph INT8).\n"
            "kokoro-hd-en.onnx:     Smit-TV/TinyVocaAndroid (Apache-2.0; trained on Kokoro-82M speech).\n"
            "tiny-voca-kk-hd.onnx:  Smit-TV/TinyVocaAndroid (CC BY 4.0; trained on KazakhTTS by ISSAI).\n"
        )
    with open(os.path.join(HERE, "work", "community-v5-catalog_patch.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(c_patch, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"Wrote personal-v1 ({len(p_patch)}) and community-v5 ({len(c_patch)})")


if __name__ == "__main__":
    main(sys.argv[1])
