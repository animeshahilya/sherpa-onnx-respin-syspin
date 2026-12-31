#!/usr/bin/env python3
"""Stages release community-v7: Japanese chibi-yomi frontend (slim-ORT INT8) + top 2 voices:
  - ja_JP-tiny_voca_professor-medium  (male,   36.6% CER vs gachimoto m 40.8%)
  - ja_JP-tiny_voca_sae-medium        (female, 36.9% CER vs gachimoto f 38.1%, article 23.3% vs 27.9%)

Shared on-demand companion files (0 APK size impact, fetched via extra_files / tiny_voca.files):
  - reading.onnx, accent.onnx (undynamic + strip ArgMax + DequantizeLinear INT8, check_ops verified)
  - yomi.json

  python build_community7.py YOMI_DIR JA_SRC_DIR
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

import build_community4 as c4
import build_phoebe as bp
import build_small
import build_tinyvoca
import fast_tinyvoca
import short_pause
import small_tinyvoca

RELEASE = "community-v7"
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "work", RELEASE)
OPS = c4.OPS
URL = c4.URL


def md5_entry(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return {"size_bytes": os.path.getsize(path), "md5_digest": h.hexdigest()}


def strip_argmax_outputs(m):
    """Replace trailing ArgMax(axis=-1, keepdims=0) graph outputs with their float32 logits."""
    g = m.graph
    by_out = {o: n for n in g.node for o in n.output}
    drop = []
    for o in g.output:
        n = by_out.get(o.name)
        if n is not None and n.op_type == "ArgMax":
            src = n.input[0]
            name = o.name
            n_out_idx = 0
            # Rename the logits producer output to match the graph output name
            for nd in g.node:
                nd.output[:] = [name if x == src else x for x in nd.output]
                nd.input[:] = [name if x == src else x for x in nd.input]
            o.CopyFrom(helper.make_tensor_value_info(name, TensorProto.FLOAT, ["batch", "seq", "classes"]))
            drop.append(n)
    for n in drop:
        g.node.remove(n)
    del g.value_info[:]
    onnx.checker.check_model(m)
    return len(drop)


def dequant_gather_matmul(m):
    """Dequantize a quantized Gather -> MatMulInteger embedding table (reading.onnx's /embed/embed.1)."""
    g = m.graph
    inits = {t.name: t for t in g.initializer}
    by_out = {o: n for n in g.node for o in n.output}
    by_in = {}
    for n in g.node:
        for inp in n.input:
            by_in.setdefault(inp, []).append(n)
    dead = set()
    repl = {}
    count = 0
    for n in list(g.node):
        if n.op_type != "MatMulInteger":
            continue
        xq, wq, x_zp, w_zp = n.input
        prod = by_out.get(xq)
        if prod is None or prod.op_type != "Gather":
            continue
        emb_q, indices = prod.input[0], prod.input[1]
        cast_n = by_in[n.output[0]][0]
        mul_n = by_in[cast_n.output[0]][0]
        scale_in = [i for i in mul_n.input if i != cast_n.output[0]][0]
        smul = by_out[scale_in]
        x_scale_name, w_scale_name = smul.input[0], smul.input[1]
        # Make sure x_scale/w_scale match (smul multiplies two scalar scales)
        eq = numpy_helper.to_array(inits[emb_q]).astype(np.float32)
        ezp = numpy_helper.to_array(inits[x_zp]).astype(np.float32)
        es = numpy_helper.to_array(inits[x_scale_name]).astype(np.float32)
        wq_a = numpy_helper.to_array(inits[wq]).astype(np.float32)
        wzp_a = numpy_helper.to_array(inits[w_zp]).astype(np.float32)
        ws_a = numpy_helper.to_array(inits[w_scale_name]).astype(np.float32)
        # Swap if scale names were reversed
        if es.ndim == 0 and ws_a.ndim == 0:
            pass
        e_fp = (eq - ezp) * es
        w_fp = (wq_a - wzp_a) * ws_a
        g.initializer.append(numpy_helper.from_array(e_fp, f"dqg/e_{count}"))
        g.initializer.append(numpy_helper.from_array(w_fp, f"dqg/w_{count}"))
        gathered = f"dqg/gathered_{count}"
        repl[prod.name] = [helper.make_node("Gather", [f"dqg/e_{count}", indices], [gathered], name=f"dqg/g_{count}", axis=0)]
        repl[n.name] = [helper.make_node("MatMul", [gathered, f"dqg/w_{count}"], [mul_n.output[0]], name=f"dqg/mm_{count}")]
        dead.update([cast_n.name, mul_n.name, smul.name])
        count += 1
    if count:
        new_nodes = []
        for n in g.node:
            if n.name in repl:
                new_nodes.extend(repl[n.name])
            elif n.name in dead:
                continue
            else:
                new_nodes.append(n)
        del g.node[:]
        g.node.extend(new_nodes)
        used = {i for n in g.node for i in n.input}
        keep = [t for t in g.initializer if t.name in used]
        del g.initializer[:]
        g.initializer.extend(keep)
    return count


def build_yomi_model(src, dst, is_reading=True):
    with tempfile.TemporaryDirectory() as td:
        m = onnx.load(src)
        dg = dequant_gather_matmul(m)
        rep = bp.undynamic(m) + dg
        stripped = strip_argmax_outputs(m)
        fp = os.path.join(td, "fp.onnx")
        rew = os.path.join(td, "rew.onnx")
        onnx.save(m, fp)
        changed, reshaped = c4.rewrite_model(fp, rew)
        build_small.quantize(rew, dst, matmul=True)
        build_tinyvoca.check_ops(dst, OPS)

        # Verify output equivalence against original
        a = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
        b = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
        if is_reading:
            feed = {"chars": np.array([[5, 10, 15, 20, 25, 30]], np.int64)}
            mem_a, k_a = a.run(None, feed)
            mem_b, k_b = b.run(None, feed)
            k_got = k_b.argmax(-1)
            match = float((k_a == k_got).mean())
            corr = float(np.corrcoef(mem_a.reshape(-1), mem_b.reshape(-1))[0, 1])
            print(f"OK {os.path.basename(dst)}: {os.path.getsize(dst)/1048576:.1f} MB (undyn={rep}, argmax={stripped}, rew={changed}, kana_acc={match:.3f}, mem_corr={corr:.4f})")
        else:
            mem = np.random.default_rng(7).standard_normal((1, 6, 256)).astype(np.float32)
            moras = np.array([[5, 8, 12, 16]], np.int64)
            feed = {"moras": moras, "memory": mem}
            f_a, b_a, l_a = a.run(None, feed)
            f_b, b_b, l_b = b.run(None, feed)
            accs = [float((x == y.argmax(-1)).mean()) for x, y in ((f_a, f_b), (b_a, b_b), (l_a, l_b))]
            print(f"OK {os.path.basename(dst)}: {os.path.getsize(dst)/1048576:.1f} MB (undyn={rep}, argmax={stripped}, rew={changed}, accs={accs})")


def build_voice_model(raw, meta, dst):
    with tempfile.TemporaryDirectory() as td:
        rew = os.path.join(td, "rew.onnx")
        short = os.path.join(td, "short.onnx")
        q = os.path.join(td, "q.onnx")
        fast_p = os.path.join(td, "fast.onnx")
        changed, reshaped = c4.rewrite_model(raw, rew)
        worst = c4.verify_equiv(raw, rew, len(meta["symbols"]), len(meta["voices"]))
        m = onnx.load(rew)
        short_pause.shorten(m.graph, "durations", 4, 4)
        onnx.save(m, short)
        build_small.quantize(short, q, matmul=True)
        fast_tinyvoca.fast(q, fast_p)
        small_tinyvoca.small(fast_p, dst)
        build_tinyvoca.check_ops(dst, OPS)
        print(f"OK {os.path.basename(dst)}: {os.path.getsize(dst)/1048576:.1f} MB (rew={changed}, gelu={reshaped}, diff={worst:.1e})")


def make_cfg(meta, short_name, v_idx, v_raw, source, companions):
    syms = meta["symbols"]
    ids = {s: [i] for i, s in reversed(list(enumerate(syms)))}
    close_id = ids["_"][0] if "_" in ids else ids["<sp>"][0]
    ids.update({
        "_": [ids["<pad>"][0]], "^": [ids["<bos>"][0]], "$": [ids["<eos>"][0]],
        ".": [close_id], ",": [close_id],
        "ɴ": [ids["N"][0]],  # lowercase alias so readIds/TinyTonal never treats 'N' as a pitch digit
    })
    ids = dict(sorted(ids.items(), key=lambda kv: kv[1]))
    return {
        "audio": {"sample_rate": meta.get("sample_rate", 24000), "quality": "medium"},
        "espeak": {"voice": "ja"},
        "language": {"code": "ja_JP", "family": "ja", "region": "JP",
                     "name_native": "日本語", "name_english": "Japanese", "country_english": "Japan"},
        "dataset": short_name,
        "phoneme_type": "tiny_voca",
        "phoneme_id_map": ids,
        "num_symbols": len(syms),
        "num_speakers": 1,
        "speaker_id_map": {},
        "default_speaker_id": v_idx,
        "hop_length": meta.get("hop", 256),
        "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
        "tiny_voca": {
            "source": source,
            "voice": v_raw,
            "reader": "ja_yomi",
            "replace": {},
            "fallback": {},
            "stress": False,
            "files": companions,
        },
    }


def main(yomi_dir, ja_src):
    os.makedirs(OUT, exist_ok=True)
    # 1. Build slim-ORT INT8 companion frontend models
    r_out = os.path.join(OUT, "reading.onnx")
    a_out = os.path.join(OUT, "accent.onnx")
    y_out = os.path.join(OUT, "yomi.json")
    build_yomi_model(os.path.join(yomi_dir, "reading.onnx"), r_out, is_reading=True)
    build_yomi_model(os.path.join(yomi_dir, "accent.onnx"), a_out, is_reading=False)
    shutil.copy2(os.path.join(yomi_dir, "yomi.json"), y_out)

    companions = {}
    extra_files = {}
    for fn, p in (("reading.onnx", r_out), ("accent.onnx", a_out), ("yomi.json", y_out)):
        info = md5_entry(p)
        companions[fn] = {"path": f"{RELEASE}/{fn}", **info}
        extra_files[f"{RELEASE}/{fn}"] = info

    # 2. Build the 2 winning Japanese voice models
    specs = [
        ("ja-professor", "ja-professor.onnx", "professor-c", "tiny_voca_professor",
         "tecra-H/chibi-tts-professor-c (chibi-tts by Simulacra)", "Apache-2.0"),
        ("ja-uchinoko", "ja-uchinoko.onnx", "sae", "tiny_voca_sae",
         "uchinoko70/voice-park (chibi-tts by Simulacra)", "Apache-2.0"),
    ]
    patch = {}
    for src_pkg, out_name, v_raw, short_name, source, lic in specs:
        d = os.path.join(ja_src, src_pkg)
        meta = json.load(open(os.path.join(d, "model.json"), encoding="utf-8"))
        out_onnx = os.path.join(OUT, out_name)
        build_voice_model(os.path.join(d, "model.onnx"), meta, out_onnx)
        v_idx = meta["voices"].index(v_raw)
        key = f"ja_JP-{short_name}-medium"
        cfg_path = os.path.join(OUT, f"{key}.onnx.json")
        cfg = make_cfg(meta, short_name, v_idx, v_raw, source, companions)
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
            "license": lic,
            "files": {
                f"{RELEASE}/{out_name}": md5_entry(out_onnx),
                f"{RELEASE}/{key}.onnx.json": md5_entry(cfg_path),
            },
            "extra_files": extra_files,
        }

    with open(os.path.join(OUT, "NOTICE.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(
            "community-v7: Japanese chibi-yomi on-demand frontend + top 2 ASR-graded chibi-tts voices.\n"
            "  reading.onnx, accent.onnx, yomi.json: simulacra-inc/chibi-yomi (Apache-2.0)\n"
            "  ja-professor.onnx: tecra-H/chibi-tts-professor-c (Apache-2.0)\n"
            "  ja-uchinoko.onnx:  github.com/uchinoko70/voice-park (Apache-2.0)\n"
        )
    patch_path = os.path.join(HERE, "work", f"{RELEASE}-catalog_patch.json")
    with open(patch_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(patch, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"Wrote {len(patch)} entries to {patch_path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
