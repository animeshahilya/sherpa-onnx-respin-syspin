#!/usr/bin/env python3
"""Paradee 8M models for the espeak-ng app (release paradee-v1).

Stages slim-ORT-verified models and builds .onnx.json configs in work/paradee-v1/:
  - eraldohug/Paradee-8M-PtBr (Apache-2.0): paradee-pt_br-alex.onnx, paradee-pt_br-dora.onnx
  - sivasub987/paradee-tamil-tts (Apache-2.0, AI4Bharat Rasa CC-BY-4.0): paradee-ta.onnx
"""
import json
import os
import shutil
import sys

import build_tinyvoca

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAND = os.path.join(os.path.dirname(HERE), "voice-eval", "candidates", "new_1213")
OPS_CFG = os.path.join(os.path.dirname(HERE), "espeak-ng", "android", "tools", "ort-voices", "voices_ops.config")
OUT = os.path.join(HERE, "work/paradee-v1")
RELEASE = "paradee-v1"

TA_VOICES = [
    (0, "ta_female", "ta_IN-paradee_female-medium"),
    (1, "ta_male", "ta_IN-paradee_male-medium"),
    (2, "maya_kayal", "ta_IN-paradee_kayal-medium"),
    (3, "maya_siddhant", "ta_IN-paradee_siddhant-medium"),
]


def _id_map(vocab, extra=None):
    ids = {k: [v] for k, v in vocab.items()}
    if extra:
        for k, v in extra.items():
            ids[k] = [v]
    ids.update({"_": [0], "^": [0], "$": [0]})
    return ids


def _cfg(espeak, language, dataset, ids, speaker_id, source, voice_name):
    return {
        "audio": {"sample_rate": 24000, "quality": "medium"},
        "espeak": {"voice": espeak},
        "language": language,
        "dataset": dataset,
        "phoneme_type": "paradee",
        "phoneme_id_map": ids,
        "num_symbols": 178,
        "num_speakers": 1,
        "speaker_id_map": {},
        "default_speaker_id": speaker_id,
        "hop_length": 600,
        "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
        "paradee": {"source": source, "voice": voice_name},
    }


def _write_cfg(key, cfg):
    path = os.path.join(OUT, key + ".onnx.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("wrote", path)


def main(ta_ids=None):
    os.makedirs(OUT, exist_ok=True)
    vocab = json.load(open(os.path.join(CAND, "paradee_tamil_vocab.json"), encoding="utf-8"))

    # 1. PT-BR (eraldohug/Paradee-8M-PtBr)
    pt_lang = {"code": "pt_BR", "family": "pt", "region": "BR", "name_native": "Português",
               "name_english": "Portuguese", "country_english": "Brazil"}
    pt_ids = _id_map(vocab)
    for src_name, dst_name, key, vname in [
        ("pt_BR-paradee_alex_ort.onnx", "paradee-pt_br-alex.onnx", "pt_BR-paradee_alex-medium", "pm_alex"),
        ("pt_BR-paradee_dora_ort.onnx", "paradee-pt_br-dora.onnx", "pt_BR-paradee_dora-medium", "pf_dora"),
    ]:
        dst = os.path.join(OUT, dst_name)
        shutil.copyfile(os.path.join(CAND, src_name), dst)
        build_tinyvoca.check_ops(dst, OPS_CFG)
        _write_cfg(key, _cfg("pt-br", pt_lang, "paradee_pt_br", pt_ids, 0,
                             "eraldohug/Paradee-8M-PtBr", vname))

    # 2. Tamil MV4 (sivasub987/paradee-tamil-tts)
    ta_lang = {"code": "ta_IN", "family": "ta", "region": "IN", "name_native": "தமிழ்",
               "name_english": "Tamil", "country_english": "India"}
    ta_id_map = _id_map(vocab, {"ɭ": 26, "ʉ": 27})
    ta_dst = os.path.join(OUT, "paradee-ta.onnx")
    shutil.copyfile(os.path.join(CAND, "paradee_tamil_mv4_ort.onnx"), ta_dst)
    build_tinyvoca.check_ops(ta_dst, OPS_CFG)
    keep = set(ta_ids) if ta_ids is not None else {0, 2}
    for vid, vname, key in TA_VOICES:
        if vid in keep:
            _write_cfg(key, _cfg("ta", ta_lang, "paradee_tamil", ta_id_map, vid,
                                 "sivasub987/paradee-tamil-tts", vname))


if __name__ == "__main__":
    ids = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else None
    main(ids)
