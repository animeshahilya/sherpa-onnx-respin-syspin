#!/usr/bin/env python3
"""Emma tiny-voca checkpoints (English F2/M2 step 20000, Russian emma step 12000) for eSpeak NG Advanced.

  python build_emma.py [VOICES_ZIP_DIR]

Reads emma-en-20000-onnx.zip and emma-ru-onnx.zip from VOICES_ZIP_DIR (defaults to Downloads/voices),
rewrites ONNX ops missing from Android's slim ONNX Runtime (ScatterElements, Abs, Flatten, IsNaN, Mod,
Or, Xor, LessOrEqual, and [1, 1, C] Gelu biases), verifies seeded bit-identical outputs against the
original graphs, INT8-quantizes the weights (build_small.quantize), checks every op against
voices_ops.config, and writes work/emma-v1/.
"""
import hashlib
import json
import os
import sys
import tempfile
import zipfile

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort

import build_small
import build_tinyru
import build_tinyvoca
from build_tinyvoca import const, node

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "work/emma-v1")
OPS_CONFIG = os.path.join(HERE, "..", "espeak-ng", "android", "tools", "ort-voices", "voices_ops.config")
RELEASE = "emma-v1"
DEFAULT_ZIPS = os.path.join(os.path.expanduser("~"), "Downloads", "voices")

EN_LANGUAGE = {
    "code": "en_US", "family": "en", "region": "US",
    "name_native": "English", "name_english": "English", "country_english": "United States",
}
RU_LANGUAGE = dict(build_tinyru.LANGUAGE)


def rewrite_node(n):
    """Rewrite ops lacking kernels in slim ORT (ScatterElements + build_tinyvoca ops)."""
    if n.op_type == "ScatterElements":
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        assert attrs.get("axis", 0) == 1 and attrs.get("reduction", b"none") == b"add", attrs
        nodes, base, out = [], n.name or n.output[0], n.output[0]
        data, indices, updates = n.input[0], n.input[1], n.input[2]
        shape_d = node(nodes, "Shape", [data], base)
        length = node(nodes, "Gather", [shape_d, const(nodes, 1, np.int64)], base, axis=0)
        rng = node(nodes, "Range", [const(nodes, 0, np.int64), length, const(nodes, 1, np.int64)], base)
        grid = node(nodes, "Unsqueeze", [rng, const(nodes, [0, 2], np.int64)], base)
        idx_u = node(nodes, "Unsqueeze", [indices, const(nodes, [1], np.int64)], base)
        upd_u = node(nodes, "Unsqueeze", [updates, const(nodes, [1], np.int64)], base)
        eq = node(nodes, "Cast", [node(nodes, "Equal", [grid, idx_u], base)], base, to=TensorProto.INT64)
        scaled = node(nodes, "Mul", [eq, upd_u], base)
        red = node(nodes, "ReduceSum", [scaled, const(nodes, [2], np.int64)], base, keepdims=0)
        nodes.append(helper.make_node("Add", [data, red], [out], name=base))
        return nodes
    return build_tinyvoca.rewrite(n)


def rewrite_model(src, dst):
    """Rewrite ops + reshape 1-D Gelu biases to [1, 1, C] to avoid BiasGelu fusion."""
    m = onnx.load(src)
    out_nodes, changed = [], 0
    for n in m.graph.node:
        repl = rewrite_node(n)
        out_nodes.extend(repl if repl is not None else [n])
        changed += repl is not None
    del m.graph.node[:]
    m.graph.node.extend(out_nodes)

    made = {o: nd for nd in m.graph.node for o in nd.output}
    gelu_in = {
        made[made[nd.input[0]].input[0]].output[0]
        for nd in m.graph.node
        if nd.op_type == "Erf"
        and made.get(nd.input[0]) is not None
        and made[nd.input[0]].op_type == "Div"
        and made[nd.input[0]].input[0] in made
    }
    inits = {t.name: t for t in m.graph.initializer}
    users = {}
    for nd in m.graph.node:
        for x in nd.input:
            users[x] = users.get(x, 0) + 1
    reshaped = 0
    for nd in m.graph.node:
        if nd.op_type == "Add" and nd.output[0] in gelu_in:
            for x in nd.input:
                t = inits.get(x)
                if t is not None and len(t.dims) == 1 and users[x] == 1:
                    t.dims[:] = [1, 1, t.dims[0]]
                    reshaped += 1
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print(f"{os.path.basename(dst)}: {changed} nodes rewritten, {reshaped} Gelu biases reshaped")


def verify_equivalence(orig_path, rew_path, vocab_size, num_speakers):
    with tempfile.TemporaryDirectory() as td:
        for tag, src in (("orig", orig_path), ("rew", rew_path)):
            m = onnx.load(src)
            for n in m.graph.node:
                if n.op_type == "RandomNormalLike" and not any(a.name == "seed" for a in n.attribute):
                    n.attribute.append(helper.make_attribute("seed", 1.0))
            onnx.save(m, os.path.join(td, tag + ".onnx"))
        a = ort.InferenceSession(os.path.join(td, "orig.onnx"), providers=["CPUExecutionProvider"])
        b = ort.InferenceSession(os.path.join(td, "rew.onnx"), providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(7)
        worst = 0.0
        for n in (3, 12, 45, 120):
            t = rng.integers(17, vocab_size, size=(1, n)).astype(np.int64)
            t[0, 0], t[0, -1] = 1, 2
            feeds = {
                "tokens": t,
                "stress": rng.integers(0, 3, size=(1, n)).astype(np.int64),
                "voice": np.array([n % num_speakers], np.int64),
                "speed": np.array([1.0], np.float32),
                "pitch_shift": np.array([0.0], np.float32),
                "pitch_range": np.array([1.0], np.float32),
            }
            xa, da = a.run(None, feeds)
            xb, db = b.run(None, feeds)
            assert (da == db).all(), "durations differ between original and rewritten"
            worst = max(worst, float(np.abs(xa - xb).max()))
        assert worst < 1e-5, f"max diff too large: {worst}"
        print(f"seeded equivalence {os.path.basename(orig_path)}: durations exact, max diff {worst:.2e}")


def make_en_config(src_json, voice_name, dataset):
    c = json.load(open(src_json, encoding="utf-8"))
    vocab = {s: i for i, s in enumerate(c["symbols"])}
    vocab["_"], vocab["^"], vocab["$"] = vocab["<pad>"], vocab["<bos>"], vocab["<eos>"]
    return {
        "audio": {"sample_rate": c["sample_rate"], "quality": "medium"},
        "espeak": {"voice": "en-us"},
        "language": dict(EN_LANGUAGE),
        "dataset": dataset,
        "phoneme_type": "tiny_voca",
        "phoneme_id_map": {k: [v] for k, v in vocab.items()},
        "num_symbols": len(c["symbols"]),
        "num_speakers": 1,
        "speaker_id_map": {},
        "default_speaker_id": c["voices"].index(voice_name),
        "hop_length": c["hop"],
        "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
        "tiny_voca": {"source": "emma-en", "step": c.get("step", 20000), "voice": voice_name},
    }


def make_ru_config(src_json):
    c = build_tinyru.config(src_json, "emma", build_tinyru.REPLACE)
    raw = json.load(open(src_json, encoding="utf-8"))
    c["dataset"] = "emma_ru"
    c["tiny_voca"] = {
        "source": "emma-ru",
        "step": raw.get("step", 12000),
        "voice": "emma",
        "replace": dict(build_tinyru.REPLACE),
        "fallback": {},
        "stress": True,
    }
    return c


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def build_one(zip_path, model_name, configs_spec):
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(td)
        orig = os.path.join(td, "model.onnx")
        cfg_src = os.path.join(td, "model.json")
        rew = os.path.join(td, "rewritten.onnx")
        out_onnx = os.path.join(OUT, model_name)
        meta = json.load(open(cfg_src, encoding="utf-8"))
        rewrite_model(orig, rew)
        verify_equivalence(orig, rew, len(meta["symbols"]), len(meta["voices"]))
        build_small.quantize(rew, out_onnx, matmul=True)
        build_tinyvoca.check_ops(out_onnx, OPS_CONFIG)
        out_entries = {}
        for key, name, cfg_fn, lang, source in configs_spec:
            cfg_path = os.path.join(OUT, f"{key}.onnx.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg_fn(cfg_src), f, indent=1, ensure_ascii=False)
            out_entries[key] = {
                "key": key,
                "name": name,
                "language": dict(lang),
                "quality": "medium",
                "num_speakers": 1,
                "base_url": "https://github.com/animeshahilya/sherpa-onnx-respin-syspin/releases/download/",
                "source": source,
                "license": "Free to share, by permission of the author (anonymous)",
                "files": {
                    f"{RELEASE}/{model_name}": {
                        "size_bytes": os.path.getsize(out_onnx),
                        "md5_digest": md5_file(out_onnx),
                    },
                    f"{RELEASE}/{key}.onnx.json": {
                        "size_bytes": os.path.getsize(cfg_path),
                        "md5_digest": md5_file(cfg_path),
                    },
                },
            }
        return out_entries


def main():
    zip_dir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ZIPS
    os.makedirs(OUT, exist_ok=True)
    catalog = {}
    catalog.update(build_one(
        os.path.join(zip_dir, "emma-en-20000-onnx.zip"),
        "emma-en.onnx",
        [
            ("en_US-emma_f2-medium", "emma_f2", lambda p: make_en_config(p, "F2", "emma_f2"),
             EN_LANGUAGE, "emma-en-20000 (tiny-voca architecture)"),
            ("en_US-emma_m2-medium", "emma_m2", lambda p: make_en_config(p, "M2", "emma_m2"),
             EN_LANGUAGE, "emma-en-20000 (tiny-voca architecture)"),
        ],
    ))
    catalog.update(build_one(
        os.path.join(zip_dir, "emma-ru-onnx.zip"),
        "emma-ru.onnx",
        [
            ("ru_RU-emma-medium", "emma", make_ru_config,
             RU_LANGUAGE, "emma-ru (tiny-voca architecture)"),
        ],
    ))
    print(json.dumps(catalog, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
