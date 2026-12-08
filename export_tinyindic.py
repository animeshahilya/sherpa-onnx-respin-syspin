#!/usr/bin/env python3
"""RL10x/tiny-voca-indic-30m (CC BY 4.0, 14 Indian languages) to ONNX for the espeak-ng app.

  python export_tinyindic.py MODEL_DIR OUT.onnx [--external-noise]

MODEL_DIR is the Hugging Face snapshot (tiny_voca/ package + models/tiny_voca_indic_30m.pt).
The graph is the model's free-running synthesis (model.synthesize with voiced_vowels and
the 1.6 octave limiter, as its infer.py calls it), rewritten with operators ONNX has:
  searchsorted      -> count of cumulative durations <= frame
  nanmedian         -> sort of the voiced pitch, lower middle element
  torch.stft/istft  -> Conv1d / ConvTranspose1d with fixed DFT kernels (reflect padding,
                       window-square envelope, as torch with center=True)
  torch.polar       -> gain * cos/sin (complex products written out)
Inputs: tokens, nasal (the model's "stress" slot), langs (per token), voice, style, speed,
pitch_shift, pitch_range [, noise]. Outputs: audio, durations.
"""
import math
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def load(model_dir):
    import os
    os.environ["TINY_VOCA_FRONTEND"] = "m22"     # the multilingual inventory (84 symbols)
    sys.path.insert(0, model_dir)
    from tiny_voca.infer import load_model
    return load_model(f"{model_dir}/models/tiny_voca_indic_30m.pt", check_frontend=False)


def dft_kernels(n):
    k = torch.arange(n // 2 + 1, dtype=torch.float64)[:, None]
    t = torch.arange(n, dtype=torch.float64)[None]
    ang = 2 * math.pi * k * t / n
    return torch.cos(ang), -torch.sin(ang)          # X_k = sum x_t (cos - i sin)


class ConvSTFT(nn.Module):
    """torch.stft(x, n, hop, window, center=True, pad_mode='reflect', return_complex) as (re, im) [B, bins, F]."""

    def __init__(self, window, hop):
        super().__init__()
        n = window.numel()
        cos, sin = dft_kernels(n)
        w = window.double()[None]
        self.register_buffer("kernel", torch.cat([cos * w, sin * w])[:, None].float())
        self.n, self.hop, self.bins = n, hop, n // 2 + 1

    def forward(self, x):
        x = F.pad(x[:, None], (self.n // 2, self.n // 2), mode="reflect")
        y = F.conv1d(x, self.kernel, stride=self.hop)
        return y[:, :self.bins], y[:, self.bins:]


class ConvISTFT(nn.Module):
    """torch.istft(re + i im, n, hop, window, center=True, length=L)."""

    def __init__(self, window, hop):
        super().__init__()
        n = window.numel()
        bins = n // 2 + 1
        k = torch.arange(bins, dtype=torch.float64)[:, None]
        t = torch.arange(n, dtype=torch.float64)[None]
        ang = 2 * math.pi * k * t / n
        scale = torch.full((bins, 1), 2.0, dtype=torch.float64)
        scale[0] = scale[-1] = 1.0                    # irfft: DC and Nyquist once, imaginary parts ignored there
        w = window.double()[None]
        re = scale * torch.cos(ang) / n * w
        im = -scale * torch.sin(ang) / n * w
        im[0] = 0
        im[-1] = 0
        self.register_buffer("kernel", torch.cat([re, im])[:, None].float())
        self.register_buffer("wsq", (window.double() ** 2)[None, None].float())
        self.n, self.hop = n, hop

    def forward(self, re, im, length):
        y = F.conv_transpose1d(torch.cat([re, im], 1), self.kernel, stride=self.hop)[:, 0]
        ones = torch.ones_like(re[:, :1, :])
        env = F.conv_transpose1d(ones, self.wsq, stride=self.hop)[:, 0]
        s = self.n // 2
        y = y[:, s:s + length]
        env = env[:, s:s + length]
        return y / torch.where(env > 1e-11, env, torch.ones_like(env))


def owner_of(ends, size):
    """searchsorted(ends, arange(size), right=True) for one row batch: [B, size]."""
    frame = torch.arange(size, device=ends.device)[None, :, None]
    return (ends[:, None, :] <= frame).sum(-1)


class Export(nn.Module):
    def __init__(self, model, external_noise=False, octave_fix=1.6):
        super().__init__()
        self.m = model
        self.c = model.config
        self.external = external_noise
        self.limit = math.log(octave_fix)
        v = model.vocoder
        self.hstft = ConvSTFT(v.hwindow, v.hhop)
        self.histft = ConvISTFT(v.hwindow, v.hhop)
        self.nstft = ConvSTFT(v.nwindow, v.nhop)
        self.nistft = ConvISTFT(v.nwindow, v.nhop)

    def forward(self, tokens, nasal, langs, voice, style, speed, pitch_shift, pitch_range, noise=None):
        m, c = self.m, self.c
        lengths = torch.ones_like(voice) * tokens.shape[1]
        mask = torch.ones_like(tokens, dtype=torch.bool)
        x = m.tokens(tokens) + m.stress(nasal) + m.voices(voice)[:, None] + m.languages(langs) + m.styles(style)[:, None]
        hidden = m.encoder(x, mask)
        out = m.duration(hidden, mask).float()
        frames_n = torch.round((torch.exp(out[..., 0].clamp(0, math.log1p(400))) - 1) / speed).long().clamp_min(1)
        present = m.phone_tokens[tokens] | (out[..., 1] > 0)
        durations = torch.where(present, frames_n, torch.zeros_like(frames_n))
        total = durations.sum(1)
        size = total[0]
        ends = durations.cumsum(1)
        frame = torch.arange(size, device=tokens.device)[None]
        index = owner_of(ends, size).clamp(max=tokens.shape[1] - 1)
        owned = durations.gather(1, index).clamp_min(1)
        offset = frame - (ends.gather(1, index) - durations.gather(1, index))
        relative = (offset.float() + 0.5) / owned
        feats = torch.stack((relative, 1 - relative, torch.log(1 + owned.float()) / 4), dim=-1)
        expanded = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1]))
        frames = expanded + m.frame_position(feats) + m.frame_voices(voice)[:, None] + m.frame_styles(style)[:, None]
        fmask = torch.ones_like(frame, dtype=torch.bool)
        ph, prosody = m.predict_prosody(frames, fmask)
        vowel = m.vowel_tokens[tokens].gather(1, index)
        voicing = torch.where(vowel, prosody[..., 1].clamp_min(2.0), prosody[..., 1])
        logf0 = prosody[..., 0]
        voiced = voicing > 0
        # nanmedian of the voiced pitch: the lower middle of the sorted voiced values
        big = torch.full_like(logf0, 1e9)
        srt = torch.sort(torch.where(voiced, logf0, big), dim=1).values
        nv = voiced.long().sum(1, keepdim=True)
        med = srt.gather(1, ((nv - 1).clamp_min(0)) // 2)
        med = torch.where(nv > 0, med, torch.zeros_like(med))
        excess = logf0 - med
        logf0 = torch.where(excess > 0, med + self.limit * torch.tanh(excess / self.limit), logf0)
        # widen_pitch (identity at 1.0)
        vf = voiced.float()
        mean = (logf0 * vf).sum(1, keepdim=True) / vf.sum(1, keepdim=True).clamp_min(1)
        logf0 = mean + (logf0 - mean) * pitch_range
        prosody = torch.stack((logf0, voicing, prosody[..., 2]), -1)
        acoustic = m.decode(ph, m.hard_prosody(prosody), fmask)
        f0 = m.frequency(logf0 + pitch_shift)
        wave = self.vocode(acoustic, f0, voiced.float(), noise, size)
        return wave, durations

    def vocode(self, hidden, f0, voiced, noise, T):
        v, c = self.m.vocoder, self.c
        S = T * c.hop
        vv = F.avg_pool1d(F.pad(voiced[:, None], (1, 1), mode="replicate"), 3, 1)[:, 0]
        vs = vv[:, :, None].expand(-1, -1, c.hop).reshape(1, -1)
        pulses = pulse(f0, c.sample_rate, c.hop, c.harmonic_limit) * vs
        noise = torch.randn_like(vs) if noise is None else noise[:, :S]   # RandomNormalLike in the graph
        pr, pi = self.hstft(pulses)                                  # [1, hb, Fh]
        Fh = pr.shape[-1]
        step = torch.arange(Fh, device=hidden.device)
        frame = torch.minimum(step // v.hsteps, T - 1)
        h = hidden[:, frame]
        lf0 = torch.log(f0.clamp_min(1.0) / 200.0)[:, frame]
        mag = torch.sqrt(pr * pr + pi * pi)
        feats = torch.cat([h, lf0[..., None], vv[:, frame][..., None], torch.log(mag + 1e-4).transpose(1, 2)], -1)
        pos = torch.where(step < v.hsteps * T, step % v.hsteps, torch.full_like(step, v.hsteps))
        x = v.input(feats) + v.position(pos)[None]
        mask = torch.ones_like(step[None], dtype=torch.float32)
        for block in v.blocks:
            x = block(x, mask)
        out = v.output(v.norm(x))
        gain = torch.exp(out[..., :v.hbins].clamp(max=6.0)).transpose(1, 2)
        rot = out[..., v.hbins:2 * v.hbins].transpose(1, 2)
        gr, gi = gain * torch.cos(rot), gain * torch.sin(rot)
        harmonic = self.histft(pr * gr - pi * gi, pr * gi + pi * gr, S)
        ng = torch.exp(out[..., 2 * v.hbins:].clamp(max=6.0)).reshape(1, Fh * v.nsub, v.nbins)
        nr, ni = self.nstft(noise)
        Fn = nr.shape[-1]
        ng = ng[:, :Fn].transpose(1, 2)
        breath = self.nistft(nr * ng, ni * ng, S)
        return harmonic + breath


def pulse(f0, sample_rate, hop, limit):
    """model.pulse_train without fancy indexing on a float64 position (same values)."""
    frames = f0.shape[1]
    knots = torch.log(f0.double().clamp_min(1.0))
    knots = torch.cat((knots, knots[:, -1:]), dim=1)
    w = (torch.arange(hop, dtype=torch.float64) / hop)[None, None]           # [1,1,hop]
    lo, hi = knots[:, :-1, None], knots[:, 1:, None]
    frequency = torch.exp(lo * (1 - w) + hi * w).reshape(1, frames * hop)
    theta = 2 * math.pi * torch.cumsum(frequency / sample_rate, dim=1)
    theta = theta - 2 * math.pi * torch.floor(theta / (2 * math.pi))
    harmonics = (limit * sample_rate / frequency).clamp_min(1.0)
    whole = torch.floor(harmonics)
    den = 2 * torch.sin(theta / 2)
    tiny = den.abs() < 1e-7
    core = torch.where(tiny, whole, torch.sin((whole + 0.5) * theta) / torch.where(tiny, torch.ones_like(den), den) - 0.5)
    wave = core + (harmonics - whole) * torch.cos((whole + 1) * theta)
    return (wave * torch.sqrt(2.0 / harmonics)).float()


def example(n=24):
    t = torch.randint(17, 84, (1, n))
    t[0, 0], t[0, -1] = 1, 2
    return (t, torch.zeros_like(t), torch.full_like(t, 5), torch.tensor([0]), torch.tensor([0]),
            torch.tensor(1.0), torch.tensor(0.0), torch.tensor(1.0))


def export(model_dir, out, external_noise):
    model = load(model_dir)
    wrap = Export(model, external_noise).eval()
    args = example()
    names = ["tokens", "nasal", "langs", "voice", "style", "speed", "pitch_shift", "pitch_range"]
    dyn = {"tokens": {1: "n"}, "nasal": {1: "n"}, "langs": {1: "n"}, "audio": {1: "samples"}, "durations": {1: "n"}}
    if external_noise:
        args = (*args, torch.randn(1, model.config.hop * model.config.max_frames))
        names.append("noise")
        dyn["noise"] = {1: "s"}
    with torch.no_grad():
        torch.onnx.export(wrap, args, out, input_names=names, output_names=["audio", "durations"],
                          dynamic_axes=dyn, opset_version=17, dynamo=False)
    print("wrote", out)


if __name__ == "__main__":
    export(sys.argv[1], sys.argv[2], "--external-noise" in sys.argv)
