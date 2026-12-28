"""The pause a model says before its first sound (100-350 ms) and after its last is cut off by the app anyway:
shorter in the model, speech starts sooner, and a quiet click or hiss in it can't keep the app from cutting."""
import numpy as np
from onnx import helper, numpy_helper


def shorten(g, durations, first, last=0, kind=7):
    """At most `first` frames for the first token and, with `last`, `last` for the last; `durations` ends in the tokens."""
    i, n = next((i, n) for i, n in enumerate(g.node) if durations in n.output)
    raw, p = durations + "/raw", durations + "/short/"
    n.output[:] = [raw if o == durations else o for o in n.output]

    def const(name, v, t=np.int64):
        g.initializer.append(numpy_helper.from_array(np.array(v, t), p + name))
        return p + name
    end = np.iinfo(np.int64).max
    axis = const("axis", [-1])
    parts, nodes = [], []
    for name, a, b, cap in (("a", 0, 1, first), ("b", 1, -1 if last else end, 0), ("c", -1, end, last)):
        if name == "c" and not last:
            continue
        nodes.append(helper.make_node("Slice", [raw, const(name + "0", [a]), const(name + "1", [b]), axis], [p + name], p + name))
        if cap:
            nodes.append(helper.make_node("Min", [p + name, const(name + "cap", cap, helper.tensor_dtype_to_np_dtype(kind))],
                                          [p + name + "x"], p + name + "x"))
        parts.append(p + name + ("x" if cap else ""))
    nodes.append(helper.make_node("Concat", parts, [durations], p + "all", axis=-1))
    for k, node in enumerate(nodes):
        g.node.insert(i + 1 + k, node)
