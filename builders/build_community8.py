#!/usr/bin/env python3
"""Stages releases community-v8 and community-v9: the best of the voices new in TinyVocaAndroid v1.8.0, and the two of its
languages the app had no natural voice for. community-v9 has the word-stress model again, three times as fast, and the two
Belarusian configs that name it (a published file is never replaced).

  python build_community8.py SRC_DIR    # one folder a package -> work/<release>/, work/community-v8-catalog_patch.json

  - be-smallbe  Belarusian, archivartaunik/SmallBE_TTS, MIT; eSpeak's Belarusian is the model's own, symbol for symbol
  - he-ah       Hebrew, buzagloidan/tiny-voca-he, Apache-2.0
  - be_stress   the model that says where a Belarusian word is stressed (WordStress; eSpeak's rules are right for half
                of them), StressML of archivartaunik/SmallBE_TTS_Advanced, LGPL-3.0
  - renikud     the model that reads Hebrew for it (HebrewReader), renikud/renikud, CC BY 4.0
  - en-pico     English, SebastianBodza/tiny-voca-pico, Apache-2.0
  - kartoffel-nano-de  German, SebastianBodza/Kartoffel-TinyVoca-Nano 0.3.4, CC BY 4.0; reads German as his Piko does

Graded in espeak-ng docs/natural-voices.md.
"""
import json
import os
import sys
import tempfile

import numpy as np
import onnx
import onnx.compose
from onnx import helper, numpy_helper
import onnxruntime as ort

import build_community4 as c4
import build_community6 as c6
import build_phoebe
import build_small
import build_tinyvoca
import short_pause

RELEASE = c6.RELEASE = "community-v8"
OUT = c6.OUT = os.path.join(c6.HERE, "work", RELEASE)
STRESS_RELEASE = "community-v9"
STRESS_OUT = os.path.join(c6.HERE, "work", STRESS_RELEASE)
c6.LANG.update({"be_BY": ("Беларуская", "Belarusian", "Belarus"), "he_IL": ("עברית", "Hebrew", "Israel")})

BE_REP = {"ʈ͡ʂ": "t͡ʂ", "ɖ͡ʐ": "d͡ʐ", "t͡st͡sʲ": "t͡sʲː", "t͡st͡s": "t͡sː", "dd͡zʲ": "d͡zʲː", "ʎ": "lʲ", "ɲ": "nʲ", "g": "ɡ",
          **{c + c + "ʲ": c + "ʲː" for c in "nlszmptkvf"}, **{c + c: c + "ː" for c in "nszmptkvf"}}
BE_FB = {"l": "ɫ", "e": "ɛ", "o": "ɔ", "ʊ": "u", "ʃ": "ʂ", "ʒ": "ʐ", "ʋ": "v", "y": "ɨ", "ɾ": "r", "h": "ɣ"}

MODELS = {
    "be-smallbe": dict(
        src="be-tinyvoca", locale="be_BY", espeak="be", source="archivartaunik/SmallBE_TTS", license="MIT",
        replace=BE_REP, fallback=BE_FB, stress=True,
        voices=[("ZYHAMONT", "tiny_voca_m"), ("BELKORPUS", "tiny_voca_f")]),
    "he-ah": dict(
        src="he-tinyvoca", locale="he_IL", espeak="he", source="buzagloidan/tiny-voca-he", license="Apache-2.0",
        replace={}, fallback={}, stress=True, reader="renikud", voices=[("AH", "tiny_voca_m")]),
    "en-pico": dict(
        src="en-pico", locale="en_US", espeak="en-us", source="SebastianBodza/tiny-voca-pico", license="Apache-2.0",
        replace={}, fallback=c6.EN_FB, stress=True, voices=[("F2", "tiny_voca_pico_f")]),
}


def build_reader(src, dst):
    """renikud without the operators the app's runtime lacks, weights as INT8; the same letters and sounds come out."""
    m = onnx.load(src)
    build_phoebe.undynamic(m)
    g = m.graph
    inits = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    made = {o: n for n in g.node for o in n.output}
    for n in list(g.node):
        if n.op_type == "Tile":
            n.op_type = "Expand"  # [b, 1, 1, n] eight times over and n rows: the same by broadcasting
        elif n.op_type == "ReduceMean":
            axes = inits[n.input[1]].tolist()
            del n.input[1:]
            del n.attribute[:]
            n.attribute.extend([helper.make_attribute("axes", axes), helper.make_attribute("keepdims", 1)])
        elif n.op_type == "Split":
            for a in [a for a in n.attribute if a.name == "num_outputs"]:
                n.attribute.remove(a)
        elif n.op_type == "DequantizeLinear":
            gather = made[n.input[0]]
            w, scale, zero = gather.input[0], inits[n.input[1]], inits[n.input[2]]
            g.initializer.append(numpy_helper.from_array((inits[w].astype(np.float32) - np.float32(zero)) * scale, "letters.weight"))
            gather.input[0] = "letters.weight"
            gather.output[0] = n.output[0]
            g.node.remove(n)
    # x * sigmoid(x) would be made one QuickGelu, which the app's runtime lacks: -(-x * sigmoid(x)) is the same and stays
    nodes = []
    for n in g.node:
        gate = next((made[x] for x in n.input if n.op_type == "Mul" and x in made and made[x].op_type == "Sigmoid"
                     and made[x].input[0] in n.input), None)
        if gate is None:
            nodes.append(n)
            continue
        x, y = gate.input[0], n.output[0]
        nodes += [helper.make_node("Neg", [x], [y + "/neg"]),
                  helper.make_node("Mul", [y + "/neg", gate.output[0]], [y + "/mul"]), helper.make_node("Neg", [y + "/mul"], [y])]
    del g.node[:]
    g.node.extend(nodes)
    used = {x for n in g.node for x in n.input}
    keep = [t for t in g.initializer if t.name in used]
    del g.initializer[:]
    g.initializer.extend(keep)
    m.opset_import[0].version = 17
    del g.value_info[:]
    onnx.checker.check_model(m)
    with tempfile.TemporaryDirectory() as td:
        full = os.path.join(td, "full.onnx")
        onnx.save(m, full)
        build_small.quantize(full, dst, matmul=True)
    build_tinyvoca.check_ops(dst, c4.OPS)
    a, b = (ort.InferenceSession(p, providers=["CPUExecutionProvider"]) for p in (src, dst))
    rng = np.random.default_rng(3)
    same = total = 0
    for n in (4, 30, 200, 402):
        ids = rng.integers(74, 101, (1, n)).astype(np.int64)
        ids[0, 1::6] = 73
        ids[0, 0], ids[0, -1] = 1, 2
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        for x, y in zip(a.run(None, feed)[:2], b.run(None, feed)[:2]):
            same += int((x.argmax(-1) == y.argmax(-1)).sum())
            total += x.shape[1]
    print(f"OK {os.path.basename(dst)}: {os.path.getsize(dst) / 1048576:.1f} MB, {same} of {total} choices the same on random letters")


NANO = {"s04": "tiny_voca_m4"}  # the maker's name -> ours, of his 74 voices
NANO_VOICES = ([f"f{i:02}" for i in (*range(1, 8), *range(11, 17), *range(18, 22), *range(24, 33))]
               + [f"m{i:02}" for i in (2, 3, 4, *range(6, 18), 20, 21, 22, 24, 25, 26, 27, 29, 30, 32)]
               + [f"s{i:02}" for i in range(1, 24)])


def build_nano(src, dst, voices):
    """Kartoffel Nano's two models as one with tiny-voca's inputs: neutral, only these voices, pitch and melody on the
    model's own curve, 4 frames of silence at each end, and the fades of build_kartoffel.py."""
    a = onnx.load(os.path.join(src, "model.onnx"))
    g = a.graph
    add = lambda name, v, t: g.initializer.append(numpy_helper.from_array(np.array(v, t), name))  # noqa: E731
    add("emotion", [0], np.int64)
    add("strength", [1], np.float32)
    add("noise_scale", [1], np.float32)
    for name in ("emotion", "strength", "noise_scale"):
        g.input.remove(next(i for i in g.input if i.name == name))
    next(i for i in g.input if i.name == "speaker").name = "voice"
    for t in g.initializer:
        if t.name in ("t.voices_.weight", "t.frame_voices.weight"):
            t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(t)[voices], t.name))
    made = {o: n for n in g.node for o in n.output}
    melody = made[made[made["f0"].input[0]].input[0]].input[0]  # the log of the pitch, before exp, mul and clip
    for n in g.node:
        n.input[:] = ["voice" if x == "speaker" else melody + "/said" if x == melody else x for x in n.input]
    for name in ("pitch_shift", "pitch_range"):
        g.input.append(helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1]))
    add("melody/least", 1e-3, np.float32)
    add("melody/axis", [1], np.int64)
    N = helper.make_node
    at = 1 + max(i for i, n in enumerate(g.node) if melody in n.output or "uv" in n.output)
    for n in reversed([
            N("Mul", [melody, "uv"], ["melody/voiced"]),
            N("ReduceSum", ["melody/voiced", "melody/axis"], ["melody/sum"], keepdims=1),
            N("ReduceSum", ["uv", "melody/axis"], ["melody/n"], keepdims=1),
            N("Add", ["melody/n", "melody/least"], ["melody/n1"]),
            N("Div", ["melody/sum", "melody/n1"], ["melody/mean"]),
            N("Sub", [melody, "melody/mean"], ["melody/off"]),
            N("Mul", ["melody/off", "pitch_range"], ["melody/wide"]),
            N("Add", ["melody/wide", "melody/mean"], ["melody/back"]),
            N("Add", ["melody/back", "pitch_shift"], [melody + "/said"])]):
        g.node.insert(at, n)
    gate = next(n for n in g.node if n.op_type == "Sigmoid" and n.output[0] != "uv")
    swish = next(n for n in g.node if n.op_type == "Mul" and gate.output[0] in n.input)
    x, y = gate.input[0], swish.output[0]
    i = list(g.node).index(swish)
    g.node.remove(swish)  # see build_reader
    for n in (N("Neg", [y + "/mul"], [y]), N("Mul", [y + "/neg", gate.output[0]], [y + "/mul"]), N("Neg", [x], [y + "/neg"])):
        g.node.insert(i, n)
    whole = made["durations"].input[0]
    for n in g.node:  # what the frames are made from is what is shortened
        if n is not made["durations"] and whole in n.input:
            n.input[:] = ["durations" if x == whole else x for x in n.input]
    i = list(g.node).index(made["durations"])
    cast = g.node.pop(i)
    g.node.insert(1 + next(k for k, n in enumerate(g.node) if whole in n.output), cast)
    short_pause.shorten(g, "durations", 4, 4)
    b = onnx.load(os.path.join(src, "vocoder.onnx"))
    b = onnx.compose.add_prefix(b, "voc/")
    b.ir_version = a.ir_version
    m = onnx.compose.merge_models(a, b, [(k, "voc/" + k) for k in ("mel", "f0", "uv")], outputs=["voc/wave", "durations"])
    g = m.graph
    add("fade/zero", 0, np.int64)
    add("fade/one", 1, np.int64)
    add("fade/in", 1 / 480, np.float32)
    add("fade/out", np.pi / 239, np.float32)
    add("fade/pi", np.pi, np.float32)
    add("fade/half", .5, np.float32)
    add("fade/0", 0, np.float32)
    add("fade/1", 1, np.float32)
    g.node.extend([
        N("Shape", ["voc/wave"], ["fade/shape"]), N("Gather", ["fade/shape", "fade/one"], ["fade/n"]),
        N("Range", ["fade/zero", "fade/n", "fade/one"], ["fade/i"]), N("Cast", ["fade/i"], ["fade/t"], to=1),
        N("Mul", ["fade/t", "fade/in"], ["fade/up0"]), N("Clip", ["fade/up0", "fade/0", "fade/1"], ["fade/up"]),
        N("Sub", ["fade/n", "fade/one"], ["fade/end"]), N("Sub", ["fade/end", "fade/i"], ["fade/j"]),
        N("Cast", ["fade/j"], ["fade/d"], to=1), N("Mul", ["fade/d", "fade/out"], ["fade/w"]),
        N("Clip", ["fade/w", "fade/0", "fade/pi"], ["fade/w1"]), N("Cos", ["fade/w1"], ["fade/c"]),
        N("Mul", ["fade/c", "fade/half"], ["fade/c1"]), N("Sub", ["fade/half", "fade/c1"], ["fade/down"]),
        N("Mul", ["voc/wave", "fade/up"], ["fade/a"]), N("Mul", ["fade/a", "fade/down"], ["audio"])])
    del g.output[:]
    g.output.extend([helper.make_tensor_value_info("audio", 1, [1, "samples"]), helper.make_tensor_value_info("durations", 7, [1, "tokens"])])
    del g.value_info[:]
    onnx.checker.check_model(m)
    with tempfile.TemporaryDirectory() as td:
        full = os.path.join(td, "full.onnx")
        onnx.save(m, full)
        build_small.quantize(full, dst, matmul=True)
    q = onnx.load(dst)
    for i, n in enumerate(q.graph.node):  # the quantizer gives the vocoder's names twice
        n.name = f"{i}/{n.name}"
    onnx.save(q, dst)
    build_tinyvoca.check_ops(dst, c4.OPS)
    return m


LETTERS = "ʼабвгдежзйклмнопрстуфхцчшыьэюяёіў"  # as the stress model counts them, from 2


def any_length(g):
    """StressML takes 48 letters, most of them filling up a word: without these the answer is the same and comes sooner.
    Every 48 in a shape becomes the word's own length, and a letter's places from the start and from the end are counted
    in the word itself."""
    for n in g.node:
        if n.op_type != "Constant":
            continue
        a = numpy_helper.to_array(n.attribute[0].t)
        users = {u.op_type for u in g.node if n.output[0] in u.input}
        if users == {"Reshape"} and a.ndim == 1 and (a == 48).any():
            a = np.where(a == 48, -1, np.where(a == -1, 1, a))
        elif a.size == 48 and a.shape[-1] == 48 and (a == a.flat[0]).all():
            a = a[..., :1]
        else:
            continue
        n.attribute[0].t.CopyFrom(numpy_helper.from_array(a))
    for name, v in (("up", [range(48)]), ("down", [range(47, -1, -1)]), ("0", [0]), ("1", [1]), ("2", [2]), ("48", [48])):
        g.initializer.append(numpy_helper.from_array(np.array([list(x) if isinstance(x, range) else x for x in v], np.int64), "at/" + name))
    tables = {"pos_fwd.weight": "at/start", "pos_rev.weight": "at/end"}
    for n in g.node:
        if n.op_type == "Gather" and n.input[0] in tables:
            n.input[1] = tables[n.input[0]]
    for n in reversed([
            helper.make_node("Shape", ["ids"], ["at/shape"]), helper.make_node("Slice", ["at/shape", "at/1", "at/2"], ["at/n"]),
            helper.make_node("Sub", ["at/48", "at/n"], ["at/from"]),
            helper.make_node("Slice", ["at/up", "at/0", "at/n", "at/1"], ["at/start"]),
            helper.make_node("Slice", ["at/down", "at/from", "at/48", "at/1"], ["at/end"])]):
        g.node.insert(0, n)
    while True:
        used = {x for n in g.node for x in n.input} | {o.name for o in g.output}
        dead = [n for n in g.node if used.isdisjoint(n.output)]
        if not dead:
            break
        for n in dead:
            g.node.remove(n)
    for v in (g.input[0], g.output[0]):
        v.type.tensor_type.shape.dim[1].dim_param = "letters"
    del g.value_info[:]


def build_stress(src, dst):
    """StressML with a word's letters as its only input (its two masks follow from them), of any length up to 48, weights as INT8."""
    m = onnx.load(src)
    g = m.graph
    table = np.array([ch in "аеёіоуыэюя" for ch in "  " + LETTERS])
    for name, values in (("pad_mask", np.arange(len(table)) == 0), ("vowel_mask", table)):
        g.initializer.append(numpy_helper.from_array(values, name + "_of"))
        g.node.insert(0, helper.make_node("Gather", [name + "_of", "ids"], [name]))
        g.input.remove(next(i for i in g.input if i.name == name))
    any_length(g)
    onnx.checker.check_model(m)
    with tempfile.TemporaryDirectory() as td:
        full = os.path.join(td, "full.onnx")
        onnx.save(m, full)
        build_small.quantize(full, dst, matmul=True)
    build_tinyvoca.check_ops(dst, c4.OPS)
    a, b = (ort.InferenceSession(p, providers=["CPUExecutionProvider"]) for p in (src, dst))
    rng, same, lengths = np.random.default_rng(3), 0, [*range(2, 49)] * 4
    for n in lengths:
        ids = np.zeros((1, 48), np.int64)
        ids[0, -n:] = rng.integers(2, len(table), n)
        ids[0, -2] = 3
        x = a.run(["logits"], {"ids": ids, "pad_mask": ids == 0, "vowel_mask": table[ids]})[0][0, -n:]
        y = b.run(["logits"], {"ids": ids[:, -n:]})[0][0]
        on = table[ids[0, -n:]]
        same += int(np.where(on, x, -np.inf).argmax() == np.where(on, y, -np.inf).argmax())
    print(f"OK {os.path.basename(dst)}: {os.path.getsize(dst) / 1048576:.1f} MB, {same} of {len(lengths)} places the same on random letters")


STRESS_NOTICE = ("be_stress.onnx and the stressed words in the Belarusian voices' .json: "
                 "https://huggingface.co/archivartaunik/SmallBE_TTS_Advanced, LGPL-3.0 (https://www.gnu.org/licenses/lgpl-3.0.html); "
                 "changed: one input, weights stored as INT8")


def main(src_root):
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(STRESS_OUT, exist_ok=True)
    reader = os.path.join(OUT, "renikud.onnx")
    if not os.path.exists(reader):
        build_reader(os.path.join(src_root, "he-g2p", "model.onnx"), reader)
    reader_info = c6.md5_entry(reader)
    stress = os.path.join(STRESS_OUT, "be_stress.onnx")
    if not os.path.exists(stress):
        build_stress(os.path.join(src_root, "be-g2p", "stress-ml.onnx"), stress)
    stress_info = c6.md5_entry(stress)
    patch = {}
    for name, spec in MODELS.items():
        d = os.path.join(src_root, spec["src"])
        meta = json.load(open(next(p for p in (os.path.join(d, n) for n in ("model.json", "config.json")) if os.path.exists(p)), encoding="utf-8"))
        model = os.path.join(OUT, f"{name}.onnx")
        if not os.path.exists(model):
            with tempfile.TemporaryDirectory() as td:
                raw = os.path.join(d, "model.onnx")
                m = onnx.load(raw)
                if any(n.op_type == "MatMulInteger" for n in m.graph.node):
                    build_phoebe.undynamic(m)
                    raw = os.path.join(td, "plain.onnx")
                    onnx.save(m, raw)
                c6.convert(raw, meta, model, name)
        for voice, short in spec["voices"]:
            key = f"{spec['locale']}-{short}-medium"
            cfg = c6.make_cfg(meta, spec, voice, meta["voices"].index(voice), short)
            files, release = {}, RELEASE
            if name == "be-smallbe":
                release = STRESS_RELEASE
                with open(os.path.join(c6.HERE, "builders", "be_stress_words.txt"), encoding="utf-8") as f:
                    words = " ".join(f.read().split())
                cfg["tiny_voca"]["word_stress"] = {"letters": LETTERS, "vowels": "аеёіоуыэюя", "stressed": "оё", "words": words}
                cfg["tiny_voca"]["files"] = {"be_stress.onnx": {"path": f"{STRESS_RELEASE}/be_stress.onnx", **stress_info}}
                files["extra_files"] = {f"{STRESS_RELEASE}/be_stress.onnx": stress_info}
            if "reader" in spec:
                cfg["tiny_voca"]["reader"] = spec["reader"]
                cfg["tiny_voca"]["files"] = {"renikud.onnx": {"path": f"{RELEASE}/renikud.onnx", **reader_info}}
                files["extra_files"] = {f"{RELEASE}/renikud.onnx": reader_info}
            path = os.path.join(c6.HERE, "work", release, f"{key}.onnx.json")
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=1)
                f.write("\n")
            patch[key] = {
                "key": key, "name": short, "language": cfg["language"], "quality": "medium", "num_speakers": 1,
                "base_url": c4.URL, "source": spec["source"], "license": spec["license"],
                "files": {f"{RELEASE}/{name}.onnx": c6.md5_entry(model), f"{release}/{key}.onnx.json": c6.md5_entry(path)},
                **files,
            }
    model = os.path.join(OUT, "kartoffel-nano-de.onnx")
    if not os.path.exists(model):
        build_nano(os.path.join(src_root, "de-kartoffel2-neural"), model, [NANO_VOICES.index(v) for v in NANO])
    with open(os.path.join(c6.HERE, "work", "community-v3", "de_DE-tiny_voca_m2-medium.onnx.json"), encoding="utf-8") as f:
        piko = json.load(f)
    for i, (voice, short) in enumerate(NANO.items()):
        key = f"de_DE-{short}-medium"
        source = "SebastianBodza/Kartoffel-TinyVoca-Nano"
        cfg = {**piko, "dataset": short, "default_speaker_id": i, "tiny_voca": {**piko["tiny_voca"], "source": source, "voice": voice}}
        path = os.path.join(OUT, f"{key}.onnx.json")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=1)
            f.write("\n")
        patch[key] = {"key": key, "name": short, "language": cfg["language"], "quality": "medium", "num_speakers": 1, "base_url": c4.URL,
                      "source": source + " (trained on synthetic speech)", "license": "CC BY 4.0",
                      "files": {f"{RELEASE}/{os.path.basename(x)}": c6.md5_entry(x) for x in (model, path)}}
    with open(os.path.join(OUT, "NOTICE.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("community-v8: small community voices, repackaged for eSpeak NG Advanced (weights stored as INT8, less silence at the ends).\n\n")
        for name, spec in MODELS.items():
            f.write(f"{name}.onnx: https://huggingface.co/{spec['source']} ({spec['license']})\n" if name != "he-ah" else
                    f"{name}.onnx: https://github.com/{spec['source']} ({spec['license']})\n")
        f.write("kartoffel-nano-de.onnx: https://huggingface.co/SebastianBodza/Kartoffel-TinyVoca-Nano 0.3.4, Sebastian Bodza, CC BY 4.0 "
                "(https://creativecommons.org/licenses/by/4.0/); changed: its two models as one, one of its 74 voices, neutral style only\n")
        f.write(STRESS_NOTICE + "\n")
        f.write("renikud.onnx: https://huggingface.co/renikud/renikud, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/); "
                "changed: weights stored another way, some operators replaced by equal ones\n")
    with open(os.path.join(STRESS_OUT, "NOTICE.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{STRESS_RELEASE}: what the Belarusian voices of {RELEASE} read with in eSpeak NG Advanced.\n\n{STRESS_NOTICE}, words of any length\n")
    path = os.path.join(c6.HERE, "work", f"{RELEASE}-catalog_patch.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(patch, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"{len(patch)} voices -> {path}")


if __name__ == "__main__":
    main(sys.argv[1])
