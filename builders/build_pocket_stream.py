#!/usr/bin/env python3
"""Pocket TTS 18M's Mimi decoder with its streaming state as explicit inputs/outputs, for the app.

pocket-decoder.onnx (build_pocket.py) decodes a chunk's latents from a fresh state, so the app's
streaming re-decoded every growing prefix of a chunk (Pixel 11 Pro: a 12-frame phrase decoded
~25 frames, a 76-frame chunk 518 ms). This graph carries the state between calls instead, so each
frame is decoded once:

  pocket-decoder-stream.onnx
      latents [1, N, 32]  (as the flow LM makes them; the latent statistics are applied inside)
      state   [1, S]      (float; all zeros at the start of a chunk = Mimi's fresh state)
      offset  [1]         (int64; the decoder transformer's position: 16 per frame decoded so far)
   -> audio   [1, 1, N*1920]
      state_out [1, S]

The state is every streaming buffer of the decode path, flattened: the upsampling and SEANet
transposed convolutions' overlap tails, the causal convolutions' left context, and for each of
the 12 decoder-transformer layers its keys and values for the last `context` (50) positions -
attention never looks further back, so that window is all of the past it reads. Its unfilled
slots sit at negative positions and are masked out, which is why zeros are a fresh start.
Mimi's own streaming (pocket-tts StreamingConv1d / StreamingConvTranspose1d /
StreamingMultiheadAttention) mutates those buffers in place; here the same arithmetic writes new
tensors instead.

  python build_pocket_stream.py      (pocketvenv) -> work/pocket-v2/pocket-decoder-stream*.onnx

Checks: decoding a chunk in pieces (2, 2, 4, 8, rest - the app's schedule) equals the fresh-state
decoder on the whole chunk, in PyTorch and in ONNX Runtime, float and INT8.
"""
import json
import math
import os
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_pocket as bp  # noqa: E402
from pocket_tts import TTSModel  # noqa: E402
from pocket_tts.modules import attention as A  # noqa: E402
from pocket_tts.modules import conv as C  # noqa: E402
from pocket_tts.modules.stateful_module import StatefulModule, init_states  # noqa: E402

OUT = bp.OUT
STEPS_PER_FRAME = 16  # Mimi upsamples 12.5 Hz latents to the 200 Hz decoder transformer


# ---- functional streaming forwards (same arithmetic as pocket-tts, new tensors out) ------------

def _conv_forward(self, x, model_state):
    assert self.pad_mode == "constant"
    st = model_state.get(self._module_absolute_name)
    if st is None:  # no left context to carry (kernel 1): not in the state
        return self.conv(x)
    prev = st["previous"]
    tp = prev.shape[-1]
    assert self.pad_mode == "constant"
    if tp:
        x = torch.cat([prev, x], dim=-1)
    y = self.conv(x)
    if tp:
        st["previous_out"] = x[..., -tp:]
    return y


def _convtr_forward(self, x, model_state):
    st = self.get_state(model_state)
    partial = st["partial"]
    pt = partial.shape[-1]
    y = self.convtr(x)
    if pt > 0:
        y = torch.cat([y[..., :pt] + partial, y[..., pt:]], dim=-1)
        tail = y[..., -pt:]
        if self.convtr.bias is not None:
            tail = tail - self.convtr.bias[:, None]
        st["partial_out"] = tail
        y = y[..., :-pt]
    return y


def _window_attention(self, query, model_state, attn_mask=None):
    st = self.get_state(model_state)
    projected = self.in_proj(query)
    b, t, _ = projected.shape
    d = self.dim_per_head
    q = projected[..., : self.attn_dim].view(b, t, self.num_heads, d)
    kv = projected[..., self.attn_dim:].view(b, t, 2, self.num_kv_heads, d)
    k, v = torch.unbind(kv, dim=2)
    off = st["offset"].view(-1)[0]
    q, k = self.rope(q, k, offset=off)
    q = q.transpose(1, 2)
    past = st["kv"]  # [2, 1, W, H, D]: keys (already rotated) and values of the last W positions
    w = past.shape[2]
    ck = torch.cat([past[0], k], dim=1)
    cv = torch.cat([past[1], v], dim=1)
    st["kv_out"] = torch.stack([ck[:, -w:], cv[:, -w:]])
    pos_k = (off - w + torch.arange(w + t, dtype=torch.long)).view(1, -1)
    pos_q = (off + torch.arange(t, dtype=torch.long)).view(1, -1)
    mask = A._build_attention_mask(pos_q, pos_k, self.context)  # unfilled slots: negative positions
    k_attn, v_attn = ck.permute(0, 2, 1, 3), cv.permute(0, 2, 1, 3)
    if self.num_kv_heads != self.num_heads:
        k_attn = k_attn.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
        v_attn = v_attn.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
    x = F.scaled_dot_product_attention(q, k_attn, v_attn, mask, dropout_p=0.0)
    x = x.transpose(1, 2).reshape(b, t, self.num_heads * d)
    return self.out_proj(x)


_ORIG = (C.StreamingConv1d.forward, C.StreamingConvTranspose1d.forward, A.StreamingMultiheadAttention.forward)


def patch():
    C.StreamingConv1d.forward = _conv_forward
    C.StreamingConvTranspose1d.forward = _convtr_forward
    A.StreamingMultiheadAttention.forward = _window_attention


def unpatch():
    C.StreamingConv1d.forward, C.StreamingConvTranspose1d.forward, A.StreamingMultiheadAttention.forward = _ORIG


def state_spec(mimi):
    """[(module name, key, shape)] of every buffer the decode path carries, in a fixed order."""
    spec = []
    fresh = init_states(mimi, 1, 0)
    for name, mod in mimi.named_modules():
        if not isinstance(mod, StatefulModule) or name.startswith(("encoder", "downsample")):
            continue
        if isinstance(mod, A.StreamingMultiheadAttention):
            spec.append((name, "kv", (2, 1, mod.context, mod.num_kv_heads, mod.dim_per_head)))
        elif isinstance(mod, C.StreamingConvTranspose1d):
            shape = tuple(fresh[name]["partial"].shape)
            if shape[-1]:
                spec.append((name, "partial", shape))
        elif isinstance(mod, C.StreamingConv1d):
            shape = tuple(fresh[name]["previous"].shape)
            if shape[-1]:
                spec.append((name, "previous", shape))
    return spec


class StreamDecoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.mimi = model.mimi
        self.flow = model.flow_lm
        self.spec = state_spec(self.mimi)
        self.size = sum(math.prod(s) for _, _, s in self.spec)
        self.attn = [n for n, k, _ in self.spec if k == "kv"]

    def forward(self, latents, state, offset):
        x = latents * self.flow.emb_std + self.flow.emb_mean
        ms, at = {}, 0
        for name, key, shape in self.spec:
            n = math.prod(shape)
            ms.setdefault(name, {})[key] = state[0, at:at + n].reshape(shape)
            at += n
        for name in self.attn:
            ms[name]["offset"] = offset
        audio = self.mimi.decode_from_latent(x, ms)
        out = torch.cat([ms[name][key + "_out"].reshape(-1) for name, key, _ in self.spec]).view(1, -1)
        return audio, out


def fresh_decode(model, latents):
    """The reference: pocket-decoder.onnx's graph (build_pocket.Decoder) on the whole chunk."""
    bp.patch()
    try:
        return bp.Decoder(model).eval()(latents)
    finally:
        bp.unpatch()
        for m in model.mimi.modules():
            if isinstance(m, A.StreamingMultiheadAttention):
                m._stateless = False


def pieces(n):
    """The app's schedule: decode at 2, 4, 8... frames, the rest at the end."""
    out, done, nxt = [], 0, 2
    while nxt < n:
        out.append(nxt - done)
        done, nxt = nxt, nxt * 2
    out.append(n - done)
    return [p for p in out if p > 0]


def check_ops(path, opset):
    import onnx
    import onnxruntime as ort
    from onnx import defs
    have = set()
    for line in open(bp.Path(__file__).resolve().parent.parent.parent / "espeak-ng/android/tools/ort-voices/voices_ops.config",
                     encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            dom, ver, ops = line.strip().split(";")
            have |= {(dom, int(ver), o.strip()) for o in ops.split(",")}
    opt = str(path) + ".opt.tmp"
    o = ort.SessionOptions()
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    o.optimized_model_filepath = opt
    o.log_severity_level = 3
    ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
    for p in (str(path), opt):
        miss = set()
        for n in onnx.load(p).graph.node:
            dom = n.domain or "ai.onnx"
            try:
                v = defs.get_schema(n.op_type, opset, "").since_version if dom == "ai.onnx" else None
            except Exception:  # noqa: BLE001 - ONNX Runtime's own fusions in the ONNX domain
                # (SimplifiedLayerNormalization; LayerNormalization below opset 17): its version-1 kernel
                if not any(h[0] == dom and h[2] == n.op_type for h in have):
                    miss.add(n.op_type)
                continue
            if dom == "ai.onnx":
                if not any(h[0] == dom and h[2] == n.op_type and h[1] <= opset and
                           defs.get_schema(n.op_type, h[1], "").since_version == v for h in have):
                    miss.add(f"{n.op_type}({v})")
            elif dom == "com.microsoft.nchwc":
                continue  # x86-only layouts: the phone's optimizer never makes them
            elif not any(h[0] == dom and h[2] == n.op_type for h in have):
                miss.add(f"{dom}.{n.op_type}")
        assert not miss, f"{p}: no kernel in the slim runtime for {sorted(miss)}"
    os.remove(opt)
    print("every operator has a kernel in the slim runtime (as written and optimized)")


def run_onnx(path, latents, size):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.log_severity_level = 3
    s = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
    state = np.zeros((1, size), np.float32)
    offset, parts, at = 0, [], 0
    for n in pieces(latents.shape[1]):
        audio, state = s.run(None, {"latents": latents[:, at:at + n], "state": state,
                                    "offset": np.array([offset], np.int64)})
        parts.append(audio.reshape(-1))
        offset += STEPS_PER_FRAME * n
        at += n
    return np.concatenate(parts)


def main():
    import onnxruntime as ort
    model = TTSModel.load_model(language=bp.LANGUAGE)
    torch.manual_seed(0)
    dec = StreamDecoder(model).eval()
    print("state", dec.size, "floats in", len(dec.spec), "buffers")
    rng = np.random.default_rng(1)
    chunks = [rng.standard_normal((1, n, model.flow_lm.ldim)).astype(np.float32) for n in (1, 3, 12, 37, 76)]
    patch()
    try:
        with torch.no_grad():
            for lat in chunks:  # PyTorch: pieces with carried state == fresh decode of the whole
                want = fresh_decode(model, torch.from_numpy(lat)).reshape(-1).numpy()
                patch()
                state, offset, got, at = torch.zeros(1, dec.size), 0, [], 0
                for n in pieces(lat.shape[1]):
                    a, state = dec(torch.from_numpy(lat[:, at:at + n]), state, torch.tensor([offset]))
                    got.append(a.reshape(-1).numpy())
                    offset += STEPS_PER_FRAME * n
                    at += n
                got = np.concatenate(got)
                assert got.shape == want.shape, (got.shape, want.shape)
                print(f"torch  {lat.shape[1]:3d} frames in {pieces(lat.shape[1])}: max diff {np.abs(got - want).max():.2e}")
            path = OUT / "pocket-decoder-stream.onnx"
            torch.onnx.export(dec, (torch.from_numpy(chunks[2][:, :3]), torch.zeros(1, dec.size), torch.tensor([32])),
                              str(path), dynamo=False, opset_version=15,
                              input_names=["latents", "state", "offset"], output_names=["audio", "state_out"],
                              dynamic_axes={"latents": {1: "N"}, "audio": {2: "samples"}})
    finally:
        unpatch()
    bp.rewrite_for_runtime(str(path))
    import build_small
    q = OUT / "pocket-decoder-stream.int8.onnx"
    build_small.quantize(path, q, matmul=True)
    print("sizes MB", round(path.stat().st_size / 1e6, 2), round(q.stat().st_size / 1e6, 2))
    fresh32 = ort.InferenceSession(str(OUT / "pocket-decoder.onnx"), providers=["CPUExecutionProvider"])
    fresh8 = ort.InferenceSession(str(OUT / "pocket-decoder.int8.onnx"), providers=["CPUExecutionProvider"])
    for lat in chunks:
        for p, ref in ((path, fresh32), (q, fresh8)):
            got = run_onnx(p, lat, dec.size)
            want = ref.run(None, {"latents": lat})[0].reshape(-1)
            print(f"onnx {p.name:32s} {lat.shape[1]:3d} frames: max diff {np.abs(got - want).max():.2e}"
                  f" (peak {np.abs(want).max():.2f})")
    for p in (path, q):
        check_ops(p, 15)
    meta = json.loads((OUT / "pocket.json").read_text(encoding="utf-8"))
    meta["stream_decoder"] = {"state_size": dec.size, "steps_per_frame": STEPS_PER_FRAME}
    (OUT / "pocket.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("pocket.json: stream_decoder", meta["stream_decoder"])


if __name__ == "__main__":
    main()
