#!/usr/bin/env python3
"""Kale TTS 1 Tiny (KaleComputer/kale-tts-1-tiny, Apache-2.0) with Kitten's inputs, so the app's Kitten engine reads it.

Three changes to the published graph, no weight touched:
  1. Its Ettin word reader (20 of 80 MB) is cut out and what it says for an empty text put in its place, a
     constant. eSpeak's phonemes are then all the model needs.
  2. The 20 numbers of each voice (voice_sound, voice_pitch_floor, ...) are in the model, and the style row says
     which: rows of one voice lie close together, so ten directions tell the voices apart.
     Checked below for every row of every voice.
  3. The length of each sound, in frames of 600 samples, is a second output, for word positions.

  python export_kale.py <kale-tts-1-tiny folder> <out.onnx>
"""
import json
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

WORDS = "/st/wproj/wproj.2/Add_output_0"  # what the words add to every sound
FRAMES = "/Clip_output_0"


def voice_rows(folder, voices):
    return np.stack([np.fromfile(os.path.join(folder, "voices", v["id"] + ".bin"), "<f4").reshape(510, 256)
                     for v in voices])


def directions(rows):
    """One direction per voice (256 x voices) and a bias each: a row scores 1 for its own voice, 0 for the others."""
    n, count, dim = rows.shape
    x = np.concatenate([rows.reshape(-1, dim), np.ones((n * count, 1), np.float32)], 1).astype(np.float64)
    want = np.repeat(np.eye(n), count, 0)
    w = np.linalg.solve(x.T @ x + 1e-3 * np.eye(dim + 1), x.T @ want).astype(np.float32)
    off = np.abs(rows.reshape(-1, dim) @ w[:-1] + w[-1] - want).max()
    assert off < 0.1, "a style row is taken for another voice's"
    print("voices told apart: scores within %.3f of 0 or 1" % off)
    return w[:-1], w[-1]


def main():
    folder, out = sys.argv[1:3]
    with open(os.path.join(folder, "voices.json"), encoding="utf-8") as f:
        spec = json.load(f)
    voices = spec["voices"]
    source = os.path.join(folder, "kale-tts-1-tiny.onnx")
    model = onnx.load(source)
    graph = model.graph

    # 1. the words of an empty text
    probe = onnx.load(source)
    probe.graph.output.append(helper.make_tensor_value_info(WORDS, TensorProto.FLOAT, None))
    session = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"])
    feed = {i.name: np.zeros([d if isinstance(d, int) else 1 for d in i.shape], np.float32)
            for i in session.get_inputs() if i.type == "tensor(float)"}
    ids = np.array([[0, 43, 0]], np.int64)
    with open(os.path.join(folder, "ettin-tokenizer.json"), encoding="utf-8") as f:
        added = {t["content"]: t["id"] for t in json.load(f)["added_tokens"]}
    empty = np.array([[added["[CLS]"], added["[SEP]"]]], np.int64)
    feed.update(input_ids=ids, ettin_ids=empty, ettin_mask=np.ones_like(empty), widx=np.zeros_like(ids),
                wavg=np.zeros((1, 1, 2), np.float32), speed=np.ones(1, np.float32))
    words = session.run([WORDS], feed)[0]
    assert words.ndim == 3 and np.ptp(words, 1).max() < 1e-6, "the words of an empty text differ between sounds"
    graph.initializer.append(numpy_helper.from_array(words[:, :1], "empty_words"))

    # 2. the voice's numbers, from its style
    w, b = directions(voice_rows(folder, voices))
    table, at, splits = [], {}, 0
    for v in voices:
        table.append(np.fromfile(os.path.join(folder, "voices", v["id"] + ".extra.bin"), "<f4"))
    table = np.stack(table)
    for i in spec["voice_inputs"]:
        n = int(np.prod(i["dims"]))
        at[i["name"]] = (splits, splits + n)
        splits += n
    assert table.shape == (len(voices), splits)
    nodes = [helper.make_node("Gemm", ["style", "voice_directions", "voice_bias"], ["voice_score"]),
             helper.make_node("Greater", ["voice_score", "voice_half"], ["voice_is"]),
             helper.make_node("Cast", ["voice_is"], ["voice_one"], to=TensorProto.FLOAT),
             helper.make_node("MatMul", ["voice_one", "voice_table"], ["voice_numbers"])]
    consts = {"voice_directions": w, "voice_bias": b, "voice_table": table, "voice_axis": np.array([1], np.int64),
              "voice_half": np.array([0.5], np.float32)}
    for name, (i, j) in at.items():
        consts[name + "/from"], consts[name + "/to"] = np.array([i], np.int64), np.array([j], np.int64)
        nodes.append(helper.make_node("Slice", ["voice_numbers", name + "/from", name + "/to", "voice_axis"], [name]))
    graph.initializer.extend(numpy_helper.from_array(v, k) for k, v in consts.items())

    # 3. frames of each sound, as one row
    nodes_after = [helper.make_node("Reshape", [FRAMES, "one_row"], ["duration"])]
    graph.initializer.append(numpy_helper.from_array(np.array([-1], np.int64), "one_row"))

    kept = [n for n in graph.node if WORDS not in n.output]
    for n in kept:
        for k, i in enumerate(n.input):
            if i == WORDS:
                n.input[k] = "empty_words"
    all_nodes = nodes + kept + nodes_after
    graph.output.append(helper.make_tensor_value_info("duration", TensorProto.FLOAT, ["tokens"]))
    maker = {o: i for i, n in enumerate(all_nodes) for o in n.output}
    used, stack = set(), [o.name for o in graph.output]
    while stack:
        i = maker.get(stack.pop())
        if i is not None and i not in used:
            used.add(i)
            stack += [x for x in all_nodes[i].input if x]
    del graph.node[:]
    graph.node.extend(n for i, n in enumerate(all_nodes) if i in used)
    reads = {i for n in graph.node for i in n.input}
    weights = [t for t in graph.initializer if t.name in reads]
    del graph.initializer[:]
    graph.initializer.extend(weights)
    inputs = [i for i in graph.input if i.name in ("input_ids", "style", "speed")]
    del graph.input[:]
    graph.input.extend(inputs)
    del graph.value_info[:]
    onnx.checker.check_model(model)
    onnx.save(model, out)
    print(len(graph.node), "nodes,", os.path.getsize(out) // 1000, "kB")


if __name__ == "__main__":
    main()
