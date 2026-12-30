#!/usr/bin/env python3
"""Android-only Microsoft-derived Phoebe voices (release phoebe-v1):
  - en_US-phoebe_hd-medium  (from Smit-TV/tinyvoca-extra-voices en-phoebe-hd6: model + decoder stitched into 1 graph)
  - ru_RU-phoebe-medium     (from Smit-TV/tinyvoca-extra-voices ru-phoebe)

Stays out of NVDA add-on (per user instruction). Shared by permission of the author,
Android app only.

  python build_phoebe.py MS_SRC_DIR    # -> work/phoebe-v1/, work/phoebe-v1-catalog_patch.json
"""
import hashlib
import json
import os
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, compose, helper, numpy_helper
import onnxruntime as ort

import build_community4 as c4
import build_small
import build_tinyru
import build_tinyvoca
import fast_tinyvoca
import short_pause
import small_tinyvoca

RELEASE = "phoebe-v1"
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "work", RELEASE)
OPS = c4.OPS
URL = c4.URL


def undynamic(m):
    """Replace ORT quantize_dynamic (DynamicQuantizeLinear -> MatMulInteger -> Cast -> Mul)
    with plain float MatMul(x, dequant(w)) so slim ORT (no DynamicQuantizeLinear/MatMulInteger)
    can run it, and build_small.quantize can re-pack it with DequantizeLinear + MatMul."""
    g = m.graph
    inits = {t.name: t for t in g.initializer}
    by_out = {o: n for n in g.node for o in n.output}
    by_in = {}
    for n in g.node:
        for inp in n.input:
            by_in.setdefault(inp, []).append(n)

    def get_arr(name):
        if name in inits:
            return numpy_helper.to_array(inits[name])
        n = by_out.get(name)
        if n and n.op_type == "Constant":
            return numpy_helper.to_array(n.attribute[0].t)
        raise KeyError(f"Initializer/const not found: {name}")

    dead = set()
    repl = {}
    replaced = 0
    for n in g.node:
        if n.op_type != "MatMulInteger":
            continue
        xq, wq, x_zp, w_zp = n.input
        dql = by_out[xq]
        assert dql.op_type == "DynamicQuantizeLinear", dql.op_type
        x_in = dql.input[0]
        x_scale = dql.output[1]

        cast_n = by_in[n.output[0]]
        assert len(cast_n) == 1 and cast_n[0].op_type == "Cast", cast_n
        mul_n = by_in[cast_n[0].output[0]]
        assert len(mul_n) == 1 and mul_n[0].op_type == "Mul", mul_n
        scale_in = [i for i in mul_n[0].input if i != cast_n[0].output[0]][0]
        smul = by_out[scale_in]
        assert smul.op_type == "Mul", smul.op_type
        w_scale_name = [i for i in smul.input if i != x_scale][0]

        w_arr = get_arr(wq).astype(np.float32)
        wzp_arr = get_arr(w_zp).astype(np.float32)
        ws_arr = get_arr(w_scale_name).astype(np.float32)
        w_fp = (w_arr - wzp_arr) * ws_arr
        w_name = f"undyn/w_{replaced}"
        g.initializer.append(numpy_helper.from_array(w_fp, w_name))
        out_name = mul_n[0].output[0]
        repl[n.name] = helper.make_node("MatMul", [x_in, w_name], [out_name], name=f"undyn/mm_{replaced}")
        dead.update([cast_n[0].name, mul_n[0].name, smul.name])
        replaced += 1

    # Drop dead nodes and any DynamicQuantizeLinear whose outputs are no longer used
    new_nodes = []
    for n in g.node:
        if n.name in repl:
            new_nodes.append(repl[n.name])
        elif n.name in dead:
            continue
        else:
            new_nodes.append(n)
    used_in = {inp for n in new_nodes for inp in n.input} | {o.name for o in g.output}
    final_nodes = [n for n in new_nodes if not (n.op_type == "DynamicQuantizeLinear" and not (set(n.output) & used_in))]
    del g.node[:]
    g.node.extend(final_nodes)
    # Remove unused initializers
    used_in = {inp for n in g.node for inp in n.input}
    keep_inits = [t for t in g.initializer if t.name in used_in]
    del g.initializer[:]
    g.initializer.extend(keep_inits)
    onnx.checker.check_model(m)
    return replaced


def stitch_phoebe_hd(enc_path, dec_path, out_fp_path):
    enc = onnx.load(enc_path)
    dec = onnx.load(dec_path)
    r1 = undynamic(enc)
    r2 = undynamic(dec)
    print(f"undynamic: enc={r1} MatMuls, dec={r2} MatMuls")
    # Prefix decoder internals so no name collisions with encoder
    dec = compose.add_prefix(dec, prefix="dec/")
    # Set decoder's start input to constant [0]
    dec_g = dec.graph
    start_inp = next(i for i in dec_g.input if i.name == "dec/start")
    dec_g.input.remove(start_inp)
    dec_g.initializer.append(numpy_helper.from_array(np.array([0], np.int64), "dec/start"))
    # Merge encoder (frames, durations) -> decoder (dec/frames -> dec/audio)
    merged = compose.merge_models(
        enc, dec, io_map=[("frames", "dec/frames")],
        doc_string="en-phoebe-hd6 stitched single graph",
        producer_name="build_phoebe.py",
    )
    # Keep only [audio, durations] outputs, renamed cleanly
    for o in merged.graph.output:
        if o.name == "dec/audio":
            o.name = "audio"
    for n in merged.graph.node:
        n.output[:] = ["audio" if x == "dec/audio" else x for x in n.output]
        n.input[:] = ["audio" if x == "dec/audio" else x for x in n.input]
    # Keep strictly [audio, durations] in that exact order (TinyVoca / PiperModel reads outputs by name/order)
    by_name = {o.name: o for o in merged.graph.output}
    outs = [by_name["audio"], by_name["durations"]]
    del merged.graph.output[:]
    merged.graph.output.extend(outs)
    # Clear stale value_info to avoid shape conflicts
    del merged.graph.value_info[:]
    onnx.checker.check_model(merged)
    onnx.save(merged, out_fp_path)


def verify_en_hd(enc_orig, dec_orig, stitched_path, vocab_size):
    ea = ort.InferenceSession(enc_orig, providers=["CPUExecutionProvider"])
    da = ort.InferenceSession(dec_orig, providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(stitched_path, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(19)
    for n in (6, 20):
        t = rng.integers(5, vocab_size, size=(1, n)).astype(np.int64)
        t[0, 0], t[0, -1] = 1, 2
        feed = {
            "tokens": t,
            "stress": rng.integers(0, 3, size=(1, n)).astype(np.int64),
            "voice": np.array([0], np.int64),
            "speed": np.array([1.0], np.float32),
            "pitch_shift": np.array([0.0], np.float32),
            "pitch_range": np.array([1.0], np.float32),
        }
        frames, d_ref = ea.run(None, feed)
        a_ref = da.run(None, {"frames": frames, "start": np.array([0], np.int64)})[0]
        a_got, d_got = b.run(None, feed)
        a_ref = np.asarray(a_ref).reshape(-1)
        a_got = np.asarray(a_got).reshape(-1)
        corr = float(np.corrcoef(a_ref, a_got)[0, 1]) if len(a_ref) == len(a_got) else -1.0
        print(f"verify en-hd len={n}: dur_exact={(d_ref==d_got).all()} shapes={a_ref.shape}/{a_got.shape} corr={corr:.5f}")
        assert (d_ref == d_got).all() and a_ref.shape == a_got.shape and corr > 0.85, (corr, a_ref.shape, a_got.shape)


def md5_entry(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return {"size_bytes": os.path.getsize(path), "md5_digest": h.hexdigest()}


def make_cfg(meta, espeak, locale, native, english, country, source, voice_name, replace, fallback):
    syms = meta["symbols"]
    ids = {s: [i] for i, s in reversed(list(enumerate(syms)))}
    ids.update({"_": [ids["<pad>"][0]], "^": [ids["<bos>"][0]], "$": [ids["<eos>"][0]]})
    ids = dict(sorted(ids.items(), key=lambda kv: kv[1]))
    return {
        "audio": {"sample_rate": meta["sample_rate"], "quality": "medium"},
        "espeak": {"voice": espeak},
        "language": {"code": locale, "family": locale[:2], "region": locale[3:],
                     "name_native": native, "name_english": english, "country_english": country},
        "dataset": voice_name,
        "phoneme_type": "tiny_voca",
        "phoneme_id_map": ids,
        "num_symbols": len(syms),
        "num_speakers": 1,
        "speaker_id_map": {},
        "default_speaker_id": 0,
        "hop_length": meta.get("hop", 256),
        "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
        "tiny_voca": {
            "source": source, "voice": meta["voices"][0],
            "replace": replace, "fallback": fallback, "stress": True,
        },
    }


def main(src_root):
    os.makedirs(OUT, exist_ok=True)
    patch = {}

    # 1. en-phoebe-hd6
    en_dir = os.path.join(src_root, "en-phoebe-hd6")
    en_meta = json.load(open(os.path.join(en_dir, "model.json"), encoding="utf-8"))
    en_out = os.path.join(OUT, "phoebe-hd-en.onnx")
    if not os.path.exists(en_out):
        with tempfile.TemporaryDirectory() as td:
            stitched = os.path.join(td, "stitched.onnx")
            rew = os.path.join(td, "rew.onnx")
            stitch_phoebe_hd(os.path.join(en_dir, "model.onnx"), os.path.join(en_dir, "decoder.onnx"), stitched)
            verify_en_hd(os.path.join(en_dir, "model.onnx"), os.path.join(en_dir, "decoder.onnx"), stitched, len(en_meta["symbols"]))
            changed, reshaped = c4.rewrite_model(stitched, rew)
            print(f"en-phoebe-hd6 rewrite: changed={changed}, gelu={reshaped}")
            build_small.quantize(rew, en_out, matmul=True)
            build_tinyvoca.check_ops(en_out, OPS)
            print(f"OK phoebe-hd-en.onnx: {os.path.getsize(en_out)/1048576:.1f} MB")
    en_key = "en_US-phoebe_hd-medium"
    en_cfg_path = os.path.join(OUT, f"{en_key}.onnx.json")
    with open(en_cfg_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(make_cfg(en_meta, "en-us", "en_US", "English", "English", "United States",
                           "phoebe-hd6 (tiny-voca + Vocos)", "phoebe_hd", {}, c4.EN_FALLBACK),
                  f, ensure_ascii=False, indent=1)
        f.write("\n")
    patch[en_key] = {
        "key": en_key, "name": "phoebe_hd",
        "language": {"code": "en_US", "family": "en", "region": "US",
                     "name_native": "English", "name_english": "English", "country_english": "United States"},
        "quality": "medium", "num_speakers": 1, "base_url": URL,
        "source": "Smit-TV/tinyvoca-extra-voices (en-phoebe-hd6, synthetic Microsoft Phoebe; Android only)",
        "license": "Free to share, by permission of the author (Android app only; not affiliated with Microsoft)",
        "files": {f"{RELEASE}/phoebe-hd-en.onnx": md5_entry(en_out),
                  f"{RELEASE}/{en_key}.onnx.json": md5_entry(en_cfg_path)},
    }

    # 2. ru-phoebe
    ru_dir = os.path.join(src_root, "ru-phoebe")
    ru_meta = json.load(open(os.path.join(ru_dir, "model.json"), encoding="utf-8"))
    ru_out = os.path.join(OUT, "phoebe-ru.onnx")
    if not os.path.exists(ru_out):
        with tempfile.TemporaryDirectory() as td:
            raw = os.path.join(ru_dir, "model.onnx")
            rew = os.path.join(td, "rew.onnx")
            short = os.path.join(td, "short.onnx")
            q = os.path.join(td, "q.onnx")
            fast_p = os.path.join(td, "fast.onnx")
            changed, reshaped = c4.rewrite_model(raw, rew)
            worst = c4.verify_equiv(raw, rew, len(ru_meta["symbols"]), len(ru_meta["voices"]))
            m = onnx.load(rew)
            short_pause.shorten(m.graph, "durations", 4, 4)
            onnx.save(m, short)
            build_small.quantize(short, q, matmul=True)
            fast_tinyvoca.fast(q, fast_p)
            small_tinyvoca.small(fast_p, ru_out)
            build_tinyvoca.check_ops(ru_out, OPS)
            print(f"OK phoebe-ru.onnx: {os.path.getsize(ru_out)/1048576:.1f} MB (rew={changed}, gelu={reshaped}, diff={worst:.1e})")
    ru_key = "ru_RU-phoebe-medium"
    ru_cfg_path = os.path.join(OUT, f"{ru_key}.onnx.json")
    with open(ru_cfg_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(make_cfg(ru_meta, "ru", "ru_RU", "Русский", "Russian", "Russia",
                           "phoebe-ru (tiny-voca-ru)", "phoebe", dict(build_tinyru.REPLACE), {}),
                  f, ensure_ascii=False, indent=1)
        f.write("\n")
    patch[ru_key] = {
        "key": ru_key, "name": "phoebe",
        "language": {"code": "ru_RU", "family": "ru", "region": "RU",
                     "name_native": "Русский", "name_english": "Russian", "country_english": "Russia"},
        "quality": "medium", "num_speakers": 1, "base_url": URL,
        "source": "Smit-TV/tinyvoca-extra-voices (ru-phoebe, synthetic Microsoft Phoebe; Android only)",
        "license": "Free to share, by permission of the author (Android app only; not affiliated with Microsoft)",
        "files": {f"{RELEASE}/phoebe-ru.onnx": md5_entry(ru_out),
                  f"{RELEASE}/{ru_key}.onnx.json": md5_entry(ru_cfg_path)},
    }

    with open(os.path.join(OUT, "NOTICE.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(
            "phoebe-v1: English Phoebe HD 6 (stitched model+decoder) and Russian Phoebe.\n"
            "Source: https://github.com/Smit-TV/tinyvoca-extra-voices\n"
            "Shared by permission of the author, Android app only (not affiliated with Microsoft).\n"
        )
    patch_path = os.path.join(HERE, "work", f"{RELEASE}-catalog_patch.json")
    with open(patch_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(patch, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"Wrote {len(patch)} entries to {patch_path}")


if __name__ == "__main__":
    main(sys.argv[1])
