#!/usr/bin/env python3
"""Exports any tiny-voca checkpoint with n4ze3m/tiny-voca's own "optimized" graph.

  python export_tinyvoca.py CHECKPOINT(.pt|.safetensors) OUT.onnx [CONFIG.json with symbols] [--plain]

The optimized graph (upstream src/tiny_voca/export.py, "same audio, up to float rounding") has
no masks, joined real/imaginary filters and a running count for frame owners. This adds what the
community forks changed: their own symbols, oddadmix's voicing_gate and duration_calibration.
TINY_VOCA names the upstream checkout (default C:/tmp/tv-1223/src, commit f553349).
Checkpoints load with weights_only, so no code in them runs.
"""
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.environ.get("TINY_VOCA", "C:/tmp/tv-1223/src"), "src"))
from tiny_voca import export as ex  # noqa: E402
from tiny_voca import model as tm  # noqa: E402
from tiny_voca import config as tc, text as tt  # noqa: E402

MARKS = set("<>,.?!;:\"'()—…|¿¡")
VOWELS = set("aeiouæɐɑɒɔəɚɛɜɨɪʊʌᵻøœyɵɯ")
VOICING_FLOOR = 0.1  # oddadmix's voicing_gate: what the pulse train keeps where unvoiced
SMOOTHING = 97       # samples the gate ramps over


def is_vowel(s):
    return s in ("n̩", "əl") or s[0] in VOWELS


class Gated(ex.Exportable):
    """Exportable plus voicing_gate and duration calibration."""

    gate = False
    calibration = (0.0, 0.0)

    def _pulses(self, f0):
        wave = super()._pulses(f0)
        if not self.gate:
            return wave
        hop = self.model.config.hop
        v = self._voicing[:, None]
        # frame i is centred on sample i * hop: nearest frame, then a moving average
        v = v[..., None].expand(-1, -1, -1, hop).reshape(1, 1, -1)
        v = torch.cat((v[..., hop // 2:], v[..., -1:].expand(-1, -1, hop // 2)), dim=-1)
        half = SMOOTHING // 2
        v = torch.cat((v[..., :1].expand(-1, -1, half), v, v[..., -1:].expand(-1, -1, half)), dim=-1)
        v = F.avg_pool1d(v, SMOOTHING, stride=1)[:, 0]
        return wave * (VOICING_FLOOR + (1 - VOICING_FLOOR) * v)

    def forward(self, tokens, stress, voice, speed, pitch_shift, pitch_range, noise=None):
        m = self.model
        if self.gate:
            head, keep = m.prosody_head, {}
            vowels = m.vowel_tokens[tokens]
            hook = head.register_forward_hook(lambda _m, _i, o: keep.setdefault("p", o))
            # the frame owners are recomputed from the durations below, as the parent does
            self._keep, self._vowels = keep, vowels
            gather = self._gate_from
            old = self._vocoder

            def vocoder(hidden, f0, total, noise_):
                self._voicing = gather(tokens, total)
                return old(hidden, f0, total, noise_)
            self._vocoder = vocoder
            dur = m.duration
            dhook = dur.register_forward_hook(lambda _m, _i, o: keep.setdefault("d", o))
            self._speed = speed
            try:
                return super().forward(tokens, stress, voice, speed, pitch_shift, pitch_range, noise)
            finally:
                hook.remove()
                dhook.remove()
                del self._vocoder
        return super().forward(tokens, stress, voice, speed, pitch_shift, pitch_range, noise)

    def _gate_from(self, tokens, total):
        m, output = self.model, self._keep["d"]
        frames = torch.round((torch.exp(output[..., 0].clamp(0, ex.math.log1p(400))) - 1) / self._speed).long().clamp_min(1)
        present = m.phone_tokens[tokens] | (output[..., 1] > 0)
        ends = torch.where(present, frames, torch.zeros_like(frames)).cumsum(1)
        index = ex._FrameOwners.apply(ends, torch.arange(total, device=tokens.device)[None])
        voicing = torch.sigmoid(self._keep["p"][..., 1])
        return torch.where(self._vowels.gather(1, index), torch.ones_like(voicing), voicing)


def load(path, symbols=None):
    if path.endswith(".pt"):
        d = torch.load(path, map_location="cpu", weights_only=True)
        cfg, state = dict(d["config"]), d["model"]
        symbols = symbols or d["frontend"]["symbols"]
        cal = d.get("duration_calibration")
    else:
        from safetensors.torch import load_file
        state, cal = load_file(path), None
        c = json.load(open(os.path.join(os.path.dirname(path), "config.json"), encoding="utf-8"))
        cfg = c.get("config") or c.get("model") or c
    gate = bool(cfg.pop("voicing_gate", False))
    assert not cfg.pop("pulsed_noise", False), "pulsed_noise is not supported"
    cfg = {k: tuple(v) if isinstance(v, list) else v for k, v in cfg.items() if k in tc.Config.__dataclass_fields__}
    assert len(symbols) == cfg["vocab_size"], (len(symbols), cfg["vocab_size"])
    phones = [i for i, s in enumerate(symbols) if s == "<unk>" or s and s[0] not in MARKS]
    ids = {s: i for i, s in enumerate(symbols)}
    tt.SYMBOLS = tuple(symbols)  # Config checks its vocabulary size against these
    tm.PHONE_IDS, tm.SYMBOL_TO_ID, tm.VOWELS = phones, ids, [symbols[i] for i in phones if is_vowel(symbols[i])]
    model = tm.TinyVoca(tc.Config(**cfg))
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()}, strict=True)
    if cal:  # added to the predicted log duration, per kind of token, before the clamp
        phone, pause = float(cal["phone"]), float(cal["pause"])
        old = model.duration.forward

        def calibrated(hidden, mask=None):
            out = old(hidden, mask)
            on = model.phone_tokens[calibrated.tokens]
            add = torch.where(on, torch.full_like(out[..., 0], phone), torch.full_like(out[..., 0], pause))
            return torch.stack((out[..., 0] + add, out[..., 1]), dim=-1)
        model.duration.forward = calibrated
        model.tokens.register_forward_pre_hook(lambda _m, a: setattr(calibrated, "tokens", a[0]))
    return model.eval(), symbols, gate


def export(src, out, symbols=None, optimized=True):
    model, symbols, gate = load(src, symbols)
    w = Gated(model, False, optimized).eval()
    w.gate = gate
    n = 24
    one = lambda v: torch.tensor([v], dtype=torch.float32)
    phones = tm.PHONE_IDS
    tokens = torch.tensor([[1] + [phones[i % len(phones)] for i in range(n)] + [2]])
    inputs = (tokens, torch.zeros_like(tokens), torch.tensor([0]), one(1.0), one(0.0), one(1.0))
    axes = {"tokens": {1: "tokens"}, "stress": {1: "tokens"}, "audio": {1: "samples"}, "durations": {1: "tokens"}}
    with torch.no_grad():
        torch.onnx.export(w, inputs, out, input_names=list(ex.INPUTS), output_names=list(ex.OUTPUTS),
                          dynamic_axes=axes, opset_version=17, do_constant_folding=True, dynamo=False)
    c = model.config
    json.dump({"sample_rate": c.sample_rate, "hop": c.hop, "voices": list(c.speakers), "symbols": list(symbols)},
              open(os.path.splitext(out)[0] + ".json", "w", encoding="utf-8"), ensure_ascii=False)
    return out


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    sy = None
    if len(a) > 2:
        c = json.load(open(a[2], encoding="utf-8"))
        v = c.get("symbols") or c.get("vocab")
        sy = sorted(v, key=v.get) if isinstance(v, dict) else v
    export(a[0], a[1], sy, "--plain" not in sys.argv)
    print(a[1], round(os.path.getsize(a[1]) / 1e6, 1), "MB")
