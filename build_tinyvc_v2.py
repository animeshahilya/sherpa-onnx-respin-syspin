#!/usr/bin/env python3
"""Community tiny-voca models for the espeak-ng app (release tinyvc-v2).

Builds configs and stages verified ORT models into release_assets_tinyvc_v2/:
  - pt_PT: joserui/tiny-voca-pt-pt (v2.1.1, Apache-2.0) -> tiny-voca-pt.onnx
  - tr_TR: oddadmix/tiny-voca-turkish (v2, Apache-2.0) -> tiny-voca-tr.onnx
  - sw_KE: adoamesh/tiny-voca-swahili (55k, CC-BY-SA-4.0) -> tiny-voca-sw.onnx
"""
import json
import os
import shutil

import build_tinyvoca

HERE = os.path.dirname(os.path.abspath(__file__))
CAND = os.path.join(os.path.dirname(HERE), "voice-eval", "candidates", "new_1213")
OPS_CFG = os.path.join(os.path.dirname(HERE), "espeak-ng", "android", "tools", "ort-voices", "voices_ops.config")
OUT = os.path.join(HERE, "release_assets_tinyvc_v2")
RELEASE = "tinyvc-v2"

PT_REPLACE = {"ɑ": "a", "ə": "ɨ", "ɪ": "j", "ʊ": "u", "ɹ": "ɾ", "ŋ": "n", "ː": ""}
TR_REPLACE = {
    "ɛ": "e", "æ": "e", "ɪ": "i", "ɔ": "o", "ʊ": "u", "œ": "ø", "ø": "y", "ʏ": "y", "øː": "yː",
    "ɐ": "a", "ʌ": "a", "ə": "a", "ɑ": "a", "ɒ": "o", "ɛː": "eː", "æː": "eː", "ɪː": "iː",
    "ɔː": "oː", "ʊː": "uː", "œː": "øː", "ɑː": "aː", "ɜː": "eː", "əː": "eː",
    "ɯɯɯ": "ɯː", "ɯɯ": "ɯː", "ɾ": "r", "ɹ": "r", "x": "h", "ɣ": "ɡ", "q": "k", "w": "v",
    "θ": "s", "ð": "z", "ɲ": "n", "ŋ": "n", "ɟː": "ɟ", "ʲ": "",
}
SW_REPLACE = {"ɲ": "nj", "ɟ": "dʒ", "ɣ": "ɡ", "a": "ɐ", "e": "ɛ", "o": "ɔ", "r": "ɾ", "u": "uː", "̩": ""}


def _id_map(symbols):
    ids = {s: [i] for i, s in enumerate(symbols)}
    ids.update({"_": [ids["<pad>"][0]], "^": [ids["<bos>"][0]], "$": [ids["<eos>"][0]]})
    return ids


def write_cfg(key, cfg):
    path = os.path.join(OUT, key + ".onnx.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("wrote", path)


def main():
    os.makedirs(OUT, exist_ok=True)

    # 1. pt_PT (joserui/tiny-voca-pt-pt v2.1.1)
    pt_model_src = os.path.join(CAND, "pt_PT-tiny_voca_6in_fp16_int8.onnx")
    pt_model_dst = os.path.join(OUT, "tiny-voca-pt.onnx")
    shutil.copyfile(pt_model_src, pt_model_dst)
    build_tinyvoca.check_ops(pt_model_dst, OPS_CFG)
    pt_c = json.load(open(os.path.join(CAND, "pt_PT-tiny_voca-2.1.json"), encoding="utf-8"))
    pt_ids = _id_map(pt_c["symbols"])
    pt_lang = {"code": "pt_PT", "family": "pt", "region": "PT", "name_native": "Português",
               "name_english": "Portuguese", "country_english": "Portugal"}
    for vid, vname, key in [(0, "F07", "pt_PT-tiny_voca_f07-medium"), (1, "M02", "pt_PT-tiny_voca_m02-medium")]:
        write_cfg(key, {
            "audio": {"sample_rate": pt_c["sample_rate"], "quality": "medium"},
            "espeak": {"voice": "pt"},
            "language": pt_lang,
            "dataset": "tiny_voca_pt",
            "phoneme_type": "tiny_voca",
            "phoneme_id_map": pt_ids,
            "num_symbols": len(pt_c["symbols"]),
            "num_speakers": 1,
            "speaker_id_map": {},
            "default_speaker_id": vid,
            "hop_length": pt_c["hop"],
            "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
            "tiny_voca": {"source": "joserui/tiny-voca-pt-pt", "voice": vname,
                          "replace": PT_REPLACE, "fallback": {}, "stress": True},
        })

    # 2. tr_TR (oddadmix/tiny-voca-turkish v2)
    tr_model_src = os.path.join(CAND, "tr_TR-tiny_voca_int8.onnx")
    tr_model_dst = os.path.join(OUT, "tiny-voca-tr.onnx")
    shutil.copyfile(tr_model_src, tr_model_dst)
    build_tinyvoca.check_ops(tr_model_dst, OPS_CFG)
    tr_c = json.load(open(os.path.join(CAND, "tr_TR-tiny_voca.json"), encoding="utf-8"))
    tr_ids = _id_map(tr_c["symbols"])
    tr_lang = {"code": "tr_TR", "family": "tr", "region": "TR", "name_native": "Türkçe",
               "name_english": "Turkish", "country_english": "Turkey"}
    for vname, key in [("tr_female", "tr_TR-tiny_voca_f-medium"), ("tr_male", "tr_TR-tiny_voca_m-medium")]:
        write_cfg(key, {
            "audio": {"sample_rate": tr_c["sample_rate"], "quality": "medium"},
            "espeak": {"voice": "tr"},
            "language": tr_lang,
            "dataset": "tiny_voca_tr",
            "phoneme_type": "tiny_voca",
            "phoneme_id_map": tr_ids,
            "num_symbols": len(tr_c["symbols"]),
            "num_speakers": 1,
            "speaker_id_map": {},
            "default_speaker_id": tr_c["voices"].index(vname),
            "hop_length": tr_c["hop"],
            "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
            "tiny_voca": {"source": "oddadmix/tiny-voca-turkish", "voice": vname,
                          "replace": TR_REPLACE, "fallback": {}, "stress": True},
        })

    # 3. sw_KE (adoamesh/tiny-voca-swahili 55k)
    sw_model_src = os.path.join(CAND, "sw_KE-tiny_voca_int8.onnx")
    sw_model_dst = os.path.join(OUT, "tiny-voca-sw.onnx")
    shutil.copyfile(sw_model_src, sw_model_dst)
    build_tinyvoca.check_ops(sw_model_dst, OPS_CFG)
    sw_syms = [r["symbol"] for r in json.load(open(os.path.join(CAND, "sw_KE-tiny_voca_symbols.json"), encoding="utf-8"))]
    sw_cfg = json.load(open(os.path.join(CAND, "sw_KE-tiny_voca_config.json"), encoding="utf-8"))
    sw_ids = _id_map(sw_syms)
    sw_lang = {"code": "sw_KE", "family": "sw", "region": "KE", "name_native": "Kiswahili",
               "name_english": "Swahili", "country_english": "Kenya"}
    for vid, key in [(0, "sw_KE-tiny_voca_f-medium"), (1, "sw_KE-tiny_voca_f2-medium")]:
        write_cfg(key, {
            "audio": {"sample_rate": 24000, "quality": "medium"},
            "espeak": {"voice": "sw"},
            "language": sw_lang,
            "dataset": "tiny_voca_sw",
            "phoneme_type": "tiny_voca",
            "phoneme_id_map": sw_ids,
            "num_symbols": len(sw_syms),
            "num_speakers": 1,
            "speaker_id_map": {},
            "default_speaker_id": vid,
            "hop_length": 256,
            "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
            "tiny_voca": {"source": "adoamesh/tiny-voca-swahili", "voice": sw_cfg["speakers"][vid],
                          "replace": SW_REPLACE, "fallback": {}, "stress": True},
        })


if __name__ == "__main__":
    main()
