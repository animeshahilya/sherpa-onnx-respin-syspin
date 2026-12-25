#!/usr/bin/env python3
"""Kokoro-Turbo (kirillvh, Apache-2.0) as one ONNX graph the espeak-ng app's Kitten engine runs.

Kokoro-82M (hexgrad, Apache-2.0) reads the text and sets timing and pitch; only its last and slowest part,
the waveform generator, is replaced by an iSTFT vocoder: 3 times faster on a PC, the same voices, English only.
Inputs and outputs are KittenTTS 2's: input_ids, style [1, 256], speed -> waveform, durations (frames of
600 samples). Written with the app's runtime in mind: one utterance at a time, so no packed sequences (their
export needs Loop, If, TopK, sequences); tokens spread over frames by comparing running sums; the harmonics'
start phases are constants, not drawn. It runs whole: the vocoder's norms take the mean over all of a clip,
so pieces decoded apart would not match.

  python export_kokoro.py <folder with kokoro/{model,modules,istftnet,custom_stft}.py> <config.json>
                          <kokoro-v1_0.pth> <Kokoro-Turbo folder> <out.onnx>
"""
import importlib.util
import logging
import os
import sys
import types

import numpy as np
import onnx
import torch
from torch import nn

from build_small import quantize


def load(source, config, weights):
    # The package's __init__ pulls in its text front end; only the model is needed.
    package = types.ModuleType("kokoro")
    package.__path__ = [source]
    sys.modules["kokoro"] = package
    if importlib.util.find_spec("loguru") is None:  # its logger only
        sys.modules["loguru"] = types.SimpleNamespace(logger=logging.getLogger("kokoro"))
    nn.utils.rnn.pack_padded_sequence = lambda x, *a, **k: x
    nn.utils.rnn.pad_packed_sequence = lambda x, **k: (x, None)
    from kokoro.model import KModel
    return KModel(repo_id="hexgrad/Kokoro-82M", config=config, model=weights, disable_complex=True).eval()


class Whole(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, input_ids, style, speed):
        m = self.m
        n = input_ids.shape[-1]
        mask = torch.zeros_like(input_ids, dtype=torch.bool)
        lengths = torch.full((1,), n, dtype=torch.long)
        # One utterance, nothing padded: no attention mask (transformers' own mask code does not trace).
        seen = m.bert.encoder(m.bert.embeddings(input_ids), attention_mask=None)
        d_en = m.bert_encoder(seen.last_hidden_state if hasattr(seen, "last_hidden_state") else seen[0]).transpose(-1, -2)
        s, voice = style[:, 128:], style[:, :128]
        d = m.predictor.text_encoder(d_en, s, lengths, mask)
        x, _ = m.predictor.lstm(d)
        durations = torch.round(torch.sigmoid(m.predictor.duration_proj(x)).sum(axis=-1) / speed).clamp(min=1)[0]
        ends = torch.cumsum(durations, 0)
        frames = torch.arange(0, ends[-1].long(), dtype=torch.float32)[None]
        spread = ((frames >= (ends - durations)[:, None]) & (frames < ends[:, None])).float()[None]
        f0, energy = m.predictor.F0Ntrain(d.transpose(-1, -2) @ spread, s)
        text = m.text_encoder(input_ids, lengths, mask) @ spread
        return m.decoder(text, f0, energy, voice).reshape(-1), durations.long()


def squares(model):
    """x ** 2 as x * x: every snake activation has one."""
    const = {t.name: t for t in model.graph.initializer}
    const.update({n.output[0]: n.attribute[0].t for n in model.graph.node if n.op_type == "Constant"})
    for n in model.graph.node:
        if n.op_type == "Pow" and n.input[1] in const and np.all(onnx.numpy_helper.to_array(const[n.input[1]]) == 2):
            n.op_type, n.input[1] = "Mul", n.input[0]


def main():
    source, config, weights, turbo, out = sys.argv[1:6]
    model = load(source, config, weights)
    sys.path.append(turbo)
    from export_onnx import onnx_ready
    from kokoro_comvo import load as with_vocoder
    model = onnx_ready(with_vocoder(os.path.join(turbo, "model.safetensors"), kokoro=model))
    phases = torch.rand(1, 64, generator=torch.Generator().manual_seed(1))
    torch.rand = lambda a, b, **k: phases[:, :9].clone()
    ids = torch.LongTensor([[0, *torch.randint(1, 100, (48,)).tolist(), 0]])
    model.bert.config._attn_implementation = "eager"
    with torch.no_grad():
        torch.onnx.export(Whole(model), (ids, torch.randn(1, 256) * .1, torch.ones(1)), out, opset_version=17,
                          input_names=["input_ids", "style", "speed"], output_names=["waveform", "durations"],
                          dynamic_axes={"input_ids": {1: "tokens"}, "durations": {0: "tokens"},
                                        "waveform": {0: "samples"}},
                          do_constant_folding=True, dynamo=False)
    model = onnx.load(out)
    squares(model)
    onnx.save(model, out)
    # INT8 weights, but the Fourier tables in fp16: rounded to INT8 they would add noise
    quantize(out, out, matmul=True, half=("vocoder.dft_", "vocoder.window"))
    print(out, os.path.getsize(out) >> 20, "MB")


if __name__ == "__main__":
    main()
