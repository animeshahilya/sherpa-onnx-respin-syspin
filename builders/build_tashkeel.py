#!/usr/bin/env python3
"""libtashkeel's Arabic vowel-mark model with real LSTM nodes (same weights).

The published libtashkeel_model.ort runs its three bidirectional LSTMs as
Loops. This writes the same network with ONNX LSTM nodes. Checked on 117 Arabic
inputs (2026-12-22, PC, one thread): same marks, probabilities within 2e-6,
186 -> 31 ms. Keep padding with 0 to 315 letters: the network reads its padding,
and a shorter window changed marks (88 of 1867 with none, 1 with 96).

  python build_tashkeel.py libtashkeel_model.ort tashkeel.onnx
"""
import os
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


def weights(src):
    with tempfile.TemporaryDirectory() as d:
        o = ort.SessionOptions()
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        o.optimized_model_filepath = os.path.join(d, "m.onnx")
        o.add_session_config_entry("session.save_model_format", "ONNX")
        ort.InferenceSession(src, o)
        g = onnx.load(o.optimized_model_filepath).graph
    return {i.name: numpy_helper.to_array(i) for i in g.initializer}


def build(src, dst):
    w = weights(src)
    arg = lambda n: w[f"Func/StatefulPartitionedCall/input/_{n}:0"]
    one = lambda end: next(v for k, v in w.items() if k.endswith(end))

    def gates(m, axis):  # Keras keeps i f c o, ONNX i o f c
        i, f, c, o = np.split(m, 4, axis)
        return np.concatenate([i, o, f, c], axis)

    init, nodes = [], []

    def const(name, a):
        init.append(numpy_helper.from_array(np.ascontiguousarray(a), name))
        return name

    node = lambda op, i, o, **a: nodes.append(helper.make_node(op, i, [o], name=o, **a)) or o
    x = node("Cast", ["embedding_7_input"], "ids", to=TensorProto.INT32)
    x = node("Gather", [const("embedding", arg(1)), x], "embedded")
    x = node("Transpose", [x], "steps", perm=[1, 0, 2])
    for n, (fwd, bwd) in enumerate(((2, 5), (12, 15), (18, 21))):
        hidden = arg(fwd + 1).shape[0] // 4
        W = np.stack([gates(arg(d), 1).T for d in (fwd, bwd)])
        B = np.stack([np.concatenate([gates(arg(d + 1), 0), np.zeros(4 * hidden, np.float32)]) for d in (fwd, bwd)])
        R = np.stack([gates(arg(d + 2), 1).T for d in (fwd, bwd)])
        x = node("LSTM", [x, const(f"W{n}", W), const(f"R{n}", R), const(f"B{n}", B)], f"lstm{n}",
                 hidden_size=hidden, direction="bidirectional",
                 activations=["HardSigmoid", "Tanh", "Tanh"] * 2,
                 activation_alpha=[0.2, 0.2], activation_beta=[0.5, 0.5])
        # [steps, directions, 1, hidden] -> [steps, 1, both]; one text at a time
        x = node("Reshape", [x, const(f"shape{n}", np.array([-1, 1, 2 * hidden], np.int64))], f"both{n}")
        if n == 0:
            x = node("Mul", [x, const("scale", one("batchnorm/mul:0"))], "scaled")
            x = node("Add", [x, const("shift", one("const_fold_opt__591"))], "shifted")
    x = node("Transpose", [x], "letters", perm=[1, 0, 2])
    x = node("MatMul", [x, const("dense", one("Tensordot/ReadVariableOp:0"))], "dense_out")
    x = node("Add", [x, const("bias", one("BiasAdd/ReadVariableOp:0"))], "logits")
    node("Softmax", [x], "dense_7", axis=-1)
    graph = helper.make_graph(
        nodes, "tashkeel",
        [helper.make_tensor_value_info("embedding_7_input", TensorProto.FLOAT, [1, "letters"])],
        [helper.make_tensor_value_info("dense_7", TensorProto.FLOAT, [1, "letters", 28])], init)
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(m)
    onnx.save(m, dst)


if __name__ == "__main__":
    build(*sys.argv[1:3])
