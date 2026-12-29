#!/usr/bin/env python3
"""Pocket TTS 18M for the app's native engine (release pocket-v3): work/pocket-v3.

  cargo run --release --example pack_pocket -- model.safetensors work/pocket-v3/pocket-18m.gguf   (espeak-ng android/tools/phonon)
  python build_pocket_engine.py [../espeak-ng]    (the checkout: rewrites its pocket_voices.json too)

pocket.json gains "engine" (the engine's model settings, from pocket-tts' english_18m_refl_2026-10.yaml;
Mimi's are its decoder's) and loses the ONNX decoder's; each voice's config lists the same tokenizer
and voice state as pocket-v2, hosted there.
"""
import hashlib
import json
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parent.parent / "work"
OLD, NEW = WORK / "pocket-v2", WORK / "pocket-v3"
ENGINE = {
    "flow_lm": {"d_model": 512, "num_heads": 8, "num_layers": 8, "dim_feedforward": 512, "max_period": 10000.0,
                "n_bins": 4000, "lut_dim": 512, "flow_dim": 192, "flow_depth": 4, "ldim": 32,
                "flow_type": "drifting", "z_dim": 64},
    "mimi": {"channels": 1, "sample_rate": 24000, "frame_rate": 12.5, "dimension": 128, "quantizer_dimension": 32,
             "quantizer_output_dimension": 128, "n_filters": 32, "n_residual_layers": 1, "ratios": [6, 5, 4],
             "kernel_size": 3, "last_kernel_size": 3, "residual_kernel_size": 3, "dilation_base": 2, "compress": 2,
             "inner_dim": 32, "transformer_d_model": 128, "transformer_num_heads": 4, "transformer_num_layers": 12,
             "transformer_layer_scale": 0.01, "transformer_context": 50, "transformer_max_period": 10000.0,
             "transformer_dim_feedforward": 384},
    "lsd_decode_steps": 1, "eos_threshold": -1.0}

NOTICE = """Kyutai Pocket TTS English 18M (english_18m_refl_2026-10) for the eSpeak NG Advanced Android app

Source: Kyutai's pocket-tts 4.0.1 (https://github.com/kyutai-labs/pocket-tts) and the
        model and voices it downloads (https://huggingface.co/kyutai)
Model licence: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
Copyright: Kyutai

pocket-18m.gguf is the model in one file for the app's native engine: the text model's weights stored
in 8 bits, the audio decoder as published. pocket.json and en_US-pocket_<name>-medium.onnx.json are
settings written for the app; they are CC BY 4.0 like the model. The tokenizer and the voice states
are unchanged and stay in release pocket-v2.

"""
# who recorded which voice, under which licence: pocket-v2's words
VOICES = (OLD / "NOTICE.txt").read_text(encoding="utf-8")
VOICES = VOICES[VOICES.index("Voice licences:"):VOICES.index("en_US-pocket_<name>-medium.onnx.json and")].rstrip() + "\n"


def entry(path):
    data = path.read_bytes()
    return {"path": f"{path.parent.name}/{path.name}", "size_bytes": len(data), "md5_digest": hashlib.md5(data).hexdigest()}


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


meta = json.loads((OLD / "pocket.json").read_text(encoding="utf-8"))
del meta["stream_decoder"]
meta["engine"] = ENGINE
write(NEW / "pocket.json", meta)
for old in sorted(OLD.glob("en_US-pocket_*.onnx.json")):
    config = json.loads(old.read_text(encoding="utf-8"))
    files = config["pocket"]["files"]
    del files["decoder.onnx"]
    files["pocket.json"] = entry(NEW / "pocket.json")
    write(NEW / old.name, config)
(NEW / "NOTICE.txt").write_text(NOTICE + VOICES, encoding="utf-8", newline="\n")
print(len(list(NEW.glob("*.onnx.json"))), "voices;", entry(NEW / "pocket-18m.gguf"))

if len(sys.argv) > 1:
    path = Path(sys.argv[1]) / "android/assets/piper/pocket_voices.json"
    catalog = json.loads(path.read_text(encoding="utf-8"))
    pinned = lambda e: {k: e[k] for k in ("size_bytes", "md5_digest")}  # noqa: E731
    for key, voice in catalog.items():
        files = [entry(NEW / "pocket-18m.gguf"), entry(NEW / f"{key}.onnx.json")]
        voice["files"] = {f["path"]: pinned(f) for f in files}
        voice["extra_files"].pop("decoder.onnx", None)
        voice["extra_files"]["pocket.json"] = pinned(entry(NEW / "pocket.json"))
    write(path, catalog)
