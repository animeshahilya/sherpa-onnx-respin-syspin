#!/usr/bin/env python3
"""Kyutai Pocket TTS English 18M (english_18m_refl_2026-10, CC BY 4.0) for the espeak-ng app's ONNX Runtime.

Pocket TTS is a flow language model over Mimi codec latents (12.5 frames a second,
24 kHz). This export has two graphs and one file per voice:

  pocket-flow.onnx   one step of the flow LM with its KV cache as explicit inputs/outputs:
                     tokens [1, T] (text, may be empty), latent [1, S, 64] (S = 0 for the text
                     prompt, else 1; NaN = the start latent), noise [1, 64], past [L, 2, 1, P, H, D],
                     offset [1] (= P) -> next [1, 64], eos [1, 1] (logit), present [L, 2, 1, P+T+S, H, D].
                     This model's sampler is "drifting": one call of the head per frame, so the
                     whole step is one graph. The text conditioner (lookup table) is inside.
  pocket-decoder.onnx  Mimi's decoder from a fresh state: latents [1, N, 64] (as the flow LM
                     makes them; the latent statistics are applied inside) -> audio [1, 1, N*1920].
                     pocket-tts also starts a fresh decoder for every text chunk, and Mimi is
                     causal, so one call per chunk gives the same samples as its streaming.
  <voice>.bin        the voice: the flow LM's KV cache after its audio prompt (Kyutai's
                     precomputed voice states), float16, [L, 2, 1, P, H, D]; P in its .json.

  python build_pocket.py           -> release_assets_pocket/ and a parity report

Parity: the original pocket-tts generation and an ONNX Runtime loop over these files,
with the same seeded noise, must make the same latents and audio.
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pocket_tts import TTSModel
from pocket_tts.models.model_state import _import_model_state
from pocket_tts.modules import attention as A
from pocket_tts.modules.stateful_module import init_states
from pocket_tts.utils.utils import download_if_necessary, get_predefined_voice

LANGUAGE = "english_18m_refl_2026-10"
OUT = Path(__file__).resolve().parent / "release_assets_pocket"
VOICES = ["alba", "anna", "azelma", "bill_boerst", "caro_davy", "charles", "cosette", "eponine",
          "eve", "fantine", "george", "jane", "javert", "jean", "marius", "mary", "michael", "paul",
          "peter_yearsley", "stuart_bell", "vera"]

# ---- export-time patches: explicit KV cache, tensor-built masks --------------------------

def _rope_offset(self, state, batch_size, device):
    if state is None:
        return torch.zeros((), dtype=torch.long, device=device)
    return state["offset"].view(-1)[0]


def _append_and_get(self, k, v, state):
    if state is None or "past" not in state:  # stateless (the decoder): causal over this call
        k_attn, v_attn = k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3)
        pos_k = torch.arange(k_attn.shape[2], dtype=torch.long).view(1, -1)
        return k_attn, v_attn, pos_k, torch.zeros(1, dtype=torch.long)
    past = state["past"]  # [2, 1, P, H, D]
    ck = torch.cat([past[0], k], dim=1)
    cv = torch.cat([past[1], v], dim=1)
    state["present"] = torch.stack([ck, cv])
    pos_k = torch.arange(ck.shape[1], dtype=torch.long).view(1, -1)
    return ck.permute(0, 2, 1, 3), cv.permute(0, 2, 1, 3), pos_k, state["offset"]


_orig_forward = A.StreamingMultiheadAttention.forward


def _attn_forward(self, query, model_state, attn_mask=None):
    if getattr(self, "_stateless", False):
        # The decoder: no cache, mask built with tensor ops so it follows the input length.
        t = query.shape[1]
        pos = torch.arange(t, dtype=torch.long).view(1, -1)
        attn_mask = A._build_attention_mask(pos, pos, self.context)
        return _orig_forward(self, query, None, attn_mask=attn_mask)
    return _orig_forward(self, query, model_state, attn_mask=attn_mask)


_ORIGINAL = (A._LinearKVCacheBackend.rope_offset, A._LinearKVCacheBackend.append_and_get,
             A.StreamingMultiheadAttention.forward)


def unpatch():
    (A._LinearKVCacheBackend.rope_offset, A._LinearKVCacheBackend.append_and_get,
     A.StreamingMultiheadAttention.forward) = _ORIGINAL


def patch():
    A._LinearKVCacheBackend.rope_offset = _rope_offset
    A._LinearKVCacheBackend.append_and_get = _append_and_get
    A.StreamingMultiheadAttention.forward = _attn_forward


# ---- wrappers ----------------------------------------------------------------------------

def attention_layers(flow):
    return [m for m in flow.modules() if isinstance(m, A.StreamingMultiheadAttention)]


class FlowStep(nn.Module):
    def __init__(self, flow):
        super().__init__()
        self.flow = flow
        self.layers = attention_layers(flow)

    def forward(self, tokens, latent, noise, past, offset):
        f = self.flow
        text = f.conditioner(tokens)
        state = {m._module_absolute_name: {"past": past[i], "offset": offset}
                 for i, m in enumerate(self.layers)}
        seq = torch.where(torch.isnan(latent), f.bos_emb, latent)
        out = f.backbone(f.input_linear(seq), text, seq, model_state=state).to(torch.float32)
        out = out[:, -1]
        eos = f.out_eos(out)
        nxt = f.flow_net(out, noise)
        present = torch.stack([state[m._module_absolute_name]["present"] for m in self.layers])
        return nxt, eos, present


class Decoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.mimi = model.mimi
        self.flow = model.flow_lm
        for m in self.mimi.modules():
            if isinstance(m, A.StreamingMultiheadAttention):
                m._stateless = True

    def forward(self, latents):
        x = latents * self.flow.emb_std + self.flow.emb_mean
        state = init_states(self.mimi, batch_size=1, sequence_length=0)
        return self.mimi.decode_from_latent(x, state)


def voice_cache(model, name):
    """Kyutai's precomputed voice state as [L, 2, 1, P, H, D] (P = filled positions)."""
    state = _import_model_state(download_if_necessary(get_predefined_voice(LANGUAGE, name)), "cpu")
    layers = attention_layers(model.flow_lm)
    caches = []
    for m in layers:
        s = state[m._module_absolute_name]
        p = int(s["offset"].view(-1)[0])
        caches.append(s["cache"][:, :, :p])
    out = torch.stack(caches)
    assert not torch.isnan(out).any(), name
    return out


# ---- operators the app's slim ONNX Runtime has ------------------------------------------

def rewrite_for_runtime(path):
    """Exact replacements (as build_tinyvoca.py does): IsNaN(x) -> Not(Equal(x, x)),
    Elu(x) -> Where(x < 0, alpha * (Exp(x) - 1), x), and Sigmoid(x) -> 1 / (1 + Exp(-x)) so ONNX
    Runtime does not fuse x * Sigmoid(x) into com.microsoft.QuickGelu, which the slim runtime lacks."""
    import onnx
    from onnx import helper, numpy_helper
    m = onnx.load(path)
    g = m.graph
    nodes, n_new = [], [0]

    def name(base):
        n_new[0] += 1
        return f"{base}__rt{n_new[0]}"

    def const(value):
        t = name("c")
        g.initializer.append(numpy_helper.from_array(np.array(value, np.float32), t))
        return t
    for n in g.node:
        if n.op_type == "IsNaN":
            e = name(n.name or "isnan")
            nodes += [helper.make_node("Equal", [n.input[0], n.input[0]], [e]),
                      helper.make_node("Not", [e], [n.output[0]])]
        elif n.op_type == "Elu":
            alpha = next((a.f for a in n.attribute if a.name == "alpha"), 1.0)
            x = n.input[0]
            ex, em, neg, lt = name("exp"), name("em1"), name("neg"), name("lt")
            nodes += [helper.make_node("Exp", [x], [ex]),
                      helper.make_node("Sub", [ex, const(1.0)], [em]),
                      helper.make_node("Mul", [em, const(alpha)], [neg]),
                      helper.make_node("Less", [x, const(0.0)], [lt]),
                      helper.make_node("Where", [lt, neg, x], [n.output[0]])]
        elif n.op_type == "Sigmoid":
            x = n.input[0]
            nx, ex, den = name("negx"), name("exp"), name("den")
            nodes += [helper.make_node("Neg", [x], [nx]),
                      helper.make_node("Exp", [nx], [ex]),
                      helper.make_node("Add", [ex, const(1.0)], [den]),
                      helper.make_node("Reciprocal", [den], [n.output[0]])]
        else:
            nodes.append(n)
    del g.node[:]
    g.node.extend(nodes)
    onnx.checker.check_model(m)
    onnx.save(m, path)


def same_outputs(before, after, feeds_list):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.log_severity_level = 3
    a = ort.InferenceSession(before, o, providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(after, o, providers=["CPUExecutionProvider"])
    worst = 0.0
    for feeds in feeds_list:
        for x, y in zip(a.run(None, feeds), b.run(None, feeds)):
            worst = max(worst, float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max()))
    return worst


# ---- export ------------------------------------------------------------------------------

def export(model):
    import onnx
    OUT.mkdir(exist_ok=True)
    f = model.flow_lm
    layers = attention_layers(f)
    L, H, D = len(layers), layers[0].num_kv_heads, layers[0].dim_per_head
    step = FlowStep(f).eval()
    past = voice_cache(model, "alba")
    args = (torch.tensor([[5, 6, 7]], dtype=torch.long), torch.full((1, 1, f.ldim), float("nan")),
            torch.zeros(1, f.ldim), past, torch.tensor([past.shape[3]], dtype=torch.long))
    torch.onnx.export(step, args, str(OUT / "pocket-flow.onnx"), dynamo=False, opset_version=15,
                      input_names=["tokens", "latent", "noise", "past", "offset"],
                      output_names=["next", "eos", "present"],
                      dynamic_axes={"tokens": {1: "T"}, "latent": {1: "S"}, "past": {3: "P"},
                                    "present": {3: "P2"}})
    dec = Decoder(model).eval()
    torch.onnx.export(dec, (torch.randn(1, 7, f.ldim),), str(OUT / "pocket-decoder.onnx"), dynamo=False,
                      opset_version=15, input_names=["latents"], output_names=["audio"],
                      dynamic_axes={"latents": {1: "N"}, "audio": {2: "samples"}})
    import shutil
    rng = np.random.default_rng(0)
    pnp = past.numpy()
    flow_feeds = [{"tokens": np.array([[5, 9, 100]], np.int64), "latent": np.zeros((1, 0, f.ldim), np.float32),
                   "noise": np.zeros((1, f.ldim), np.float32), "past": pnp, "offset": np.array([pnp.shape[3]], np.int64)},
                  {"tokens": np.zeros((1, 0), np.int64), "latent": np.full((1, 1, f.ldim), np.nan, np.float32),
                   "noise": rng.standard_normal((1, f.ldim)).astype(np.float32), "past": pnp,
                   "offset": np.array([pnp.shape[3]], np.int64)},
                  {"tokens": np.zeros((1, 0), np.int64), "latent": rng.standard_normal((1, 1, f.ldim)).astype(np.float32),
                   "noise": rng.standard_normal((1, f.ldim)).astype(np.float32), "past": pnp,
                   "offset": np.array([pnp.shape[3]], np.int64)}]
    dec_feeds = [{"latents": rng.standard_normal((1, n, f.ldim)).astype(np.float32)} for n in (1, 13, 70)]
    for p, feeds in (("pocket-flow.onnx", flow_feeds), ("pocket-decoder.onnx", dec_feeds)):
        orig = str(OUT / (p + ".orig"))
        shutil.copyfile(OUT / p, orig)
        rewrite_for_runtime(str(OUT / p))
        print(p, "rewritten for the slim runtime, max difference", same_outputs(orig, str(OUT / p), feeds))
        os.remove(orig)
    meta = {"language": LANGUAGE, "layers": L, "kv_heads": H, "head_dim": D, "latent_dim": f.ldim,
            "sample_rate": model.config.mimi.sample_rate, "frame_samples": int(model.config.mimi.sample_rate / model.config.mimi.frame_rate),
            "temperature": model.temp, "eos_threshold": model.eos_threshold, "min_frames_before_eos": model._MIN_FRAMES_BEFORE_EOS,
            "tokens_per_second": model._TOKENS_PER_SECOND_ESTIMATE, "gen_seconds_padding": model._GEN_SECONDS_PADDING,
            "max_tokens_per_chunk": 50, "replace_characters": model.replace_characters,
            "pad_with_spaces_for_short_inputs": model.pad_with_spaces_for_short_inputs,
            "remove_semicolons": model.remove_semicolons, "capitalize_first_letter": model.capitalize_first_letter,
            "append_terminal_punctuation": model.append_terminal_punctuation,
            "frames_after_eos": model.model_recommended_frames_after_eos, "voices": {}}
    for name in VOICES:
        c = voice_cache(model, name)
        c.to(torch.float16).numpy().tofile(OUT / f"pocket-voice-{name}.bin")
        meta["voices"][name] = int(c.shape[3])
    write_tokenizer(model)
    (OUT / "pocket.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("exported", {p.name: round(p.stat().st_size / 1e6, 1) for p in OUT.glob("*.onnx")})


def write_tokenizer(model):
    """The SentencePiece unigram model as the app's Pocket.Tokenizer reads it: every piece in
    id order with its score and type (1 normal, 2 unknown, 3 control, 6 byte). Its normalizer
    is "identity" with a dummy prefix and no whitespace folding (checked), so the app needs
    only the pieces."""
    from sentencepiece import sentencepiece_model_pb2 as pb
    path = download_if_necessary(model.config.flow_lm.lookup_table.tokenizer_path)
    m = pb.ModelProto()
    m.ParseFromString(open(path, "rb").read())
    ns = m.normalizer_spec
    assert m.trainer_spec.model_type == 1 and ns.name == "identity" and ns.add_dummy_prefix         and not ns.remove_extra_whitespaces and ns.escape_whitespaces and m.trainer_spec.byte_fallback
    pieces = [[pc.piece, round(pc.score, 6), pc.type] for pc in m.pieces]
    (OUT / "pocket-tokenizer.json").write_text(json.dumps({"pieces": pieces}, ensure_ascii=False), encoding="utf-8")


def test_cases(model, path):
    """Text -> prepared prompt -> ids, from pocket-tts itself, for the app's PocketTest."""
    from pocket_tts.models.text_chunking import prepare_text_prompt
    out = []
    for text in ["Hello world", "It's 3.5 km, fine?", "Button", "naïve café ☃ 日本", "OTP is 1234!",
                 "“Quoted,” she said—softly…", "Wait; what:", "  spaced   out\nlines  ", "ok, (fine)",
                 "Ünïcode test: Ωmega and Ⅻ.", "A long sentence with more than four words in it"]:
        prepared, guess = prepare_text_prompt(text, model.pad_with_spaces_for_short_inputs, model.remove_semicolons,
                                              model.append_terminal_punctuation, model.capitalize_first_letter,
                                              model.replace_characters)
        out.append({"text": text, "prepared": prepared, "frames_guess": guess,
                    "ids": model.flow_lm.conditioner.tokenizer.encode(prepared)})
    Path(path).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# ---- parity ------------------------------------------------------------------------------

def reference(model, text, voice, seed):
    state = model.get_state_for_audio_prompt(voice)
    torch.manual_seed(seed)
    latents = []
    orig = model.flow_lm._sample_next_latent

    def spy(*a, **k):
        out = orig(*a, **k)
        if a and a[0].shape[1] == 1:  # a generation step (not the text prompt)
            latents.append(out[0].clone())
        return out
    model.flow_lm._sample_next_latent = spy
    try:
        audio = model.generate_audio(state, text)
    finally:
        model.flow_lm._sample_next_latent = orig
    return torch.cat(latents).numpy(), audio.numpy()


def onnx_loop(model, text, voice, seed, frames_after_eos, suffix=""):
    import onnxruntime as ort
    from pocket_tts.models.text_chunking import prepare_text_prompt
    o = ort.SessionOptions()
    o.log_severity_level = 3
    flow = ort.InferenceSession(str(OUT / f"pocket-flow{suffix}.onnx"), o, providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(str(OUT / f"pocket-decoder{suffix}.onnx"), o, providers=["CPUExecutionProvider"])
    meta = json.loads((OUT / "pocket.json").read_text(encoding="utf-8"))
    p = meta["voices"][voice]
    past = np.fromfile(OUT / f"pocket-voice-{voice}.bin", np.float16).astype(np.float32).reshape(
        meta["layers"], 2, 1, p, meta["kv_heads"], meta["head_dim"])
    prepared, guess = prepare_text_prompt(text, model.pad_with_spaces_for_short_inputs, model.remove_semicolons,
                                          True, model.capitalize_first_letter, model.replace_characters)
    tokens = np.array([model.flow_lm.conditioner.tokenizer.encode(prepared)], np.int64)
    ld = meta["latent_dim"]
    empty = np.zeros((1, 0, ld), np.float32)
    noise0 = np.zeros((1, ld), np.float32)
    _, _, past = flow.run(None, {"tokens": tokens, "latent": empty, "noise": noise0, "past": past,
                                 "offset": np.array([past.shape[3]], np.int64)})
    torch.manual_seed(seed)
    # pocket-tts draws noise for the text prompt step too (and ignores the sample)
    torch.nn.init.normal_(torch.empty(1, ld), mean=0.0, std=meta["temperature"] ** 0.5)
    max_len = math.ceil((tokens.shape[1] / meta["tokens_per_second"] + meta["gen_seconds_padding"]) * 12.5)
    latent = np.full((1, 1, ld), np.nan, np.float32)
    out, eos_step = [], None
    fae = frames_after_eos if frames_after_eos is not None else guess + 2
    for i in range(max_len):
        noise = torch.empty(1, ld)
        torch.nn.init.normal_(noise, mean=0.0, std=meta["temperature"] ** 0.5)
        nxt, eos, past = flow.run(None, {"tokens": np.zeros((1, 0), np.int64), "latent": latent,
                                         "noise": noise.numpy(), "past": past,
                                         "offset": np.array([past.shape[3]], np.int64)})
        if eos[0, 0] > meta["eos_threshold"] and eos_step is None and i >= meta["min_frames_before_eos"]:
            eos_step = i
        if eos_step is not None and i >= eos_step + fae:
            break
        out.append(nxt)
        latent = nxt[:, None, :]
    lat = np.concatenate(out)
    audio = dec.run(None, {"latents": lat[None]})[0][0, 0]
    n = min(len(audio), model.config.mimi.sample_rate // 200)
    audio[:n] *= np.linspace(0, 1, n, dtype=np.float32)
    return lat, audio


def int8(model_dir=OUT):
    """INT8 weights as every other voice the app hosts (build_small.py: per output channel,
    best clip, widened by DequantizeLinear), here MatMul/Gemm included. Compute stays float."""
    import build_small
    for p in ("pocket-flow", "pocket-decoder"):
        build_small.quantize(model_dir / f"{p}.onnx", model_dir / f"{p}.int8.onnx", matmul=True)
        print(p, round((model_dir / f"{p}.onnx").stat().st_size / 1e6, 1), "->",
              round((model_dir / f"{p}.int8.onnx").stat().st_size / 1e6, 1), "MB")


def log_mel_db(a, b, sr=24000):
    """Mean absolute log-mel difference in dB (voice-eval/size/compare.py's measure)."""
    import librosa
    n = min(len(a), len(b))
    ma = librosa.power_to_db(librosa.feature.melspectrogram(y=a[:n], sr=sr, n_mels=80) + 1e-10)
    mb = librosa.power_to_db(librosa.feature.melspectrogram(y=b[:n], sr=sr, n_mels=80) + 1e-10)
    return float(np.abs(ma - mb).mean())


def parity(model):
    unpatch()  # the reference runs pocket-tts as published
    for m in model.mimi.modules():
        m._stateless = False
    for text in ["Hello world. This is a quick test of the tiny English voice.", "Button"]:
        ref_lat, ref_audio = reference(model, text, "alba", 1234)
        for suffix in ("", ".int8"):
            if not (OUT / f"pocket-flow{suffix}.onnx").exists():
                continue
            lat, audio = onnx_loop(model, text, "alba", 1234, model.model_recommended_frames_after_eos, suffix)
            n = min(len(lat), len(ref_lat))
            m = min(len(audio), len(ref_audio))
            print(f"{suffix or 'fp32'} {text!r}: frames ref {len(ref_lat)} onnx {len(lat)}, latent max err "
                  f"{np.abs(lat[:n] - ref_lat[:n]).max():.2e}, audio samples ref {len(ref_audio)} onnx {len(audio)}, "
                  f"audio max err {np.abs(audio[:m] - ref_audio[:m]).max():.2e}, log-mel {log_mel_db(audio, ref_audio):.2f} dB")


if __name__ == "__main__":
    torch.set_num_threads(4)
    model = TTSModel.load_model(language=LANGUAGE)
    model.eval()
    patch()
    if "--cases" in sys.argv:
        test_cases(model, sys.argv[sys.argv.index("--cases") + 1])
        write_tokenizer(model)
        sys.exit()
    if "--parity-only" not in sys.argv:
        with torch.no_grad():
            export(model)
        int8()
    with torch.no_grad():
        parity(model)
