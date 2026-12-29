#!/usr/bin/env python3
"""Stages release community-v3: German voices of Kartoffel TinyVoca Piko, one 2 MB model.

  python build_kartoffel.py CHECKOUT     # Hugging Face SebastianBodza/Kartoffel-TinyVoca-Piko -> work/community-v3/, its catalog patch beside it

The maker's program (PyTorch) as one graph with tiny-voca's inputs, so the app runs it as a tiny-voca voice. Checked against the
maker's program with the same noise: 68-104 dB. The Fourier transforms are convolutions. Our own changes: 4 frames of silence at
each end (short_pause.py's way), a 20 ms fade in over the faint click of the first frame, and the maker's 10 ms fade out in the
graph. Neutral only: the emotions are not used. Voices were chosen among the 74 by scratch/voice-eval/tiny-voca-2026-12-29.
"""
import json
import math
import os
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import build_community as c1
import build_small
import build_tinyvoca

RELEASE = c1.RELEASE = "community-v3"
OUT = c1.OUT = os.path.join(c1.HERE, "work", RELEASE)
MODEL = "kartoffel-piko-de"
# the maker's name -> ours, best first
VOICES = {"m12": "tiny_voca_m2", "f02": "tiny_voca_f2", "s10": "tiny_voca_m3"}
# the maker's own reading of eSpeak's German: sounds of two letters, then single ones its list lacks
REPLACE = {"ɑː": "aː", "ɜː": "øː", "ɔø": "ɔɪ", "ɔʏ": "ɔɪ", "eɪ": "eː", "oʊ": "oː", "əʊ": "oː", "ɔː": "oː",
           "n̩": "ən", "l̩": "əl", "m̩": "əm"}
FALLBACK = {"r": "ʁ", "ɾ": "ʁ", "ʀ": "ʁ", "ɹ": "ʁ", "ɻ": "ʁ", "ɑ": "a", "æ": "ɛ", "ʌ": "a", "ɒ": "ɔ", "ɜ": "ɐ", "ɚ": "ɐ", "θ": "s", "ð": "z", "χ": "x", "g": "ɡ"}
NOTICE = """community-v3: small community voices, repackaged for eSpeak NG Advanced
(one graph, weights stored as INT8, three of its 74 voices, neutral style only).

kartoffel-piko-de.onnx        Kartoffel-TinyVoca-Piko v0.1, https://huggingface.co/SebastianBodza/Kartoffel-TinyVoca-Piko,
                              Sebastian Bodza, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
"""


class Voc(nn.Module):
    """The vocoder with its STFT and inverse STFT written as convolutions."""
    def __init__(self, v):
        super().__init__(); self.v = v; n = 32; k = torch.arange(17)[:, None] * torch.arange(n)[None] * 2 * math.pi / n
        w = torch.hann_window(n)
        self.register_buffer("fw", torch.cat((torch.cos(k), -torch.sin(k)))[:, None] * w)
        c = torch.ones(17); c[1:16] = 2
        self.register_buffer("inv", (torch.cat((torch.cos(k) * c[:, None], -torch.sin(k) * c[:, None])) * w / n)[:, None])
        self.register_buffer("sq", (w * w)[None, None])
    def forward(self, mel, f0, uv, noise):
        v = self.v; s = v.sine; H = s.hop
        eg = torch.sigmoid((mel.mean(-1) + 9.5) * 1.5)
        up = lambda x: F.interpolate(x[:, None], scale_factor=float(H), mode="linear", align_corners=False)[:, 0]
        f, u, e = up(f0.clamp(40., 800.)), up(uv.clamp(0., 1.)), up(eg)
        h = torch.arange(1, s.H + 2, dtype=torch.float32)[None, None]
        mask = (f[..., None] * h < .48 * s.sr).float()
        ph = torch.cumsum(f.double() / s.sr, 1); ph = (ph - torch.floor(ph)).float()[..., None] * h
        sines = torch.sin(2 * math.pi * (ph - torch.floor(ph))) * mask * s.sine_amp
        n1 = noise * (u * s.noise_std + (1 - u) * (s.sine_amp / 3))
        har = torch.tanh(s.merge(sines * u[..., None])[..., 0] + n1) * e
        q = F.conv1d(F.pad(har[:, None], (16, 16), mode="reflect"), self.fw, stride=8)[:, :, :-1]
        x = v.pre(((mel + 5) / 5).transpose(1, 2))
        for a, n, r in zip(v.ups, v.nc, v.rb):
            x = a(F.leaky_relu(x, .1)) + n(q); x = (r[0](x) + r[1](x)) / 2
        x = v.post(v.act(x))
        mg, a, b = torch.exp(x[:, :17].clamp(-10, 6)), x[:, 17:34], x[:, 34:]
        g = torch.sqrt(a * a + b * b + 1e-8); z = torch.cat((mg * a / g, mg * b / g), 1); z = torch.cat((z, z[:, :, -1:]), 2)
        y = F.conv_transpose1d(z, self.inv, stride=8); w = F.conv_transpose1d(torch.ones_like(z[:, :1]), self.sq, stride=8)
        return (y[:, 0, 16:-16] / w[:, 0, 16:-16])


class G(nn.Module):
    def __init__(self, m, ids):
        super().__init__()
        self.m, self.voc, i = m, Voc(m.vocoder), torch.tensor(ids)
        self.v1, self.v2 = nn.Parameter(m.voices_.weight[i].clone()), nn.Parameter(m.frame_voices.weight[i].clone())
    def forward(self, tokens, stress, voice, speed, pitch_shift, pitch_range, noise=None):
        m = self.m
        h = m.encoder(m.tokens(tokens) + m.stress(stress) + self.v1[voice][:, None])
        o = m.duration(h, None)
        phone = m.phone_tokens[tokens]
        frames = torch.round((torch.exp(o[..., 0].clamp(0, math.log1p(400))) - 1) / speed).long().clamp_min(1)
        dur = torch.where(phone | (o[..., 1] > 0), frames, torch.zeros_like(frames))
        if noise is None:  # as short_pause.py: 4 frames of silence at each end are enough
            dur = torch.cat((dur[:, :1].clamp_max(4), dur[:, 1:-1], dur[:, -1:].clamp_max(4)), 1)
        ends = dur.cumsum(1); total = ends[0, -1]
        t = torch.arange(total)[None]
        i = (t[..., None] >= ends[:, None]).sum(-1)
        own = dur.gather(1, i).clamp_min(1).float()
        q = ((t - (ends - dur).gather(1, i)).float() + .5) / own
        x = h[0][i[0]][None] + m.frame_position(torch.stack((q, 1 - q, torch.log1p(own) / 4), -1)) + self.v2[voice][:, None]
        y = m.prosody_stack(x); p = m.prosody_head(y)
        vow = m.vowel_tokens[tokens].gather(1, i)
        uv = torch.sigmoid(torch.where(vow, p[..., 1].clamp_min(2.), p[..., 1])); lf = p[..., 0]
        mean = (lf * uv).sum(1, keepdim=True) / uv.sum(1, keepdim=True).clamp_min(1e-3)
        lf = (mean + (lf - mean) * pitch_range + pitch_shift)
        c = torch.stack((lf.clamp(-2, 1.5), uv, p[..., 2].clamp(-4.5, 3)), -1)
        a = m.mel_head(m.acoustic_stack(y + m.prosody_projection(c)))
        n1 = torch.randn_like(a[:, :, :8]).transpose(1, 2) if noise is None else noise[0]
        mel = (a + m.postnet(torch.cat((a.transpose(1, 2), n1), 1)).transpose(1, 2)) * 5 - 5
        f0 = (200 * torch.exp(lf)).clamp(50, 600)
        n2 = torch.randn_like(f0[:, None].expand(-1, 256, -1).reshape(1, -1)) if noise is None else noise[1]
        y = self.voc(mel, f0, uv, n2)
        if noise is None:  # the maker's 10 ms fade at the end, against a click
            d = torch.arange(y.shape[1] - 1, -1, -1, dtype=torch.float32)[None]
            y = y * (.5 - .5 * torch.cos(math.pi * (d / 239).clamp(0, 1)))
            # its first frame holds a faint click (-49 dB) that would keep the app from cutting the silence after it
            y = y * (torch.arange(y.shape[1], dtype=torch.float32)[None] / 480).clamp(0, 1)
        return y, dur


def main(checkout):
    sys.path[:0] = [checkout, os.path.join(checkout, "src")]
    from kartoffel_tinyvoca_piko import KartoffelTinyVocaPiko
    from tiny_voca import text
    m = KartoffelTinyVocaPiko.from_pretrained(checkout, frontend="espeak").eval()
    os.makedirs(OUT, exist_ok=True)
    raw, dst = os.path.join(OUT, MODEL + ".raw"), os.path.join(OUT, MODEL + ".onnx")
    one = lambda v: torch.tensor([v], dtype=torch.float32)  # noqa: E731
    tokens = torch.tensor([[1] + [i for i in range(text.SYMBOL_TO_ID["p"], 73)][:24] + [2]])
    axes = {"tokens": {1: "t"}, "stress": {1: "t"}, "audio": {1: "s"}, "durations": {1: "t"}}
    with torch.no_grad():
        torch.onnx.export(G(m, [m.voices.index(v) for v in VOICES]).eval(),
                          (tokens, torch.zeros_like(tokens), torch.tensor([0]), one(1), one(0), one(1)), raw,
                          input_names=["tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range"],
                          output_names=["audio", "durations"], dynamic_axes=axes, opset_version=17, dynamo=False)
    build_small.quantize(Path(raw), Path(dst), matmul=True)
    os.remove(raw)
    build_tinyvoca.check_ops(dst, c1.OPS)
    with open(os.path.join(OUT, "NOTICE.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(NOTICE)
    ids = {"_": [0], "^": [1], "$": [2], **{s: [i] for i, s in enumerate(text.SYMBOLS)}}
    ids = dict(sorted(ids.items(), key=lambda kv: kv[1]))
    language = {"code": "de_DE", "family": "de", "region": "DE", "name_native": "Deutsch", "name_english": "German",
                "country_english": "Germany"}
    patch = {}
    for i, (voice, name) in enumerate(VOICES.items()):
        key = f"de_DE-{name}-medium"
        cfg = {"audio": {"sample_rate": 24000, "quality": "medium"}, "espeak": {"voice": "de"}, "language": language,
               "dataset": name, "phoneme_type": "tiny_voca", "phoneme_id_map": ids, "num_symbols": len(text.SYMBOLS),
               "num_speakers": 1, "speaker_id_map": {}, "default_speaker_id": i, "hop_length": 256,
               "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
               "tiny_voca": {"source": "SebastianBodza/Kartoffel-TinyVoca-Piko", "voice": voice, "replace": REPLACE,
                             "fallback": FALLBACK, "stress": True}}
        with open(os.path.join(OUT, key + ".onnx.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=1)
            f.write("\n")
        patch[key] = {"key": key, "name": name, "language": language, "quality": "medium", "num_speakers": 1, "base_url": c1.URL,
                      "source": "SebastianBodza/Kartoffel-TinyVoca-Piko (trained on synthetic speech)", "license": "CC BY 4.0",
                      "files": {f"{RELEASE}/{n}": c1.entry(n) for n in (MODEL + ".onnx", key + ".onnx.json")}}
    with open(OUT + "-catalog_patch.json", "w", encoding="utf-8") as f:
        json.dump(patch, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main(sys.argv[1])
