#!/usr/bin/env python3
"""Stages release community-v2: Chinese, Korean, Uzbek, Indonesian and Bulgarian voices (2026-12-26), Ada in English,
German and Kazakh (2026-12-28).

  python build_community2.py SOURCES [MODEL...]     # -> work/community-v2/, and its catalog patch beside it

SOURCES holds each model as downloaded: zh-pocket/, ko-pocket/, uz-nano/, id/, bg-glas/, ada/, de/, kk/ (model.onnx, model.json).
The way of build_community.py. Chinese and Korean name a "reader": the app's hangulPinyin.c in place of eSpeak's IPA,
their second value per token tone * 4 + place in the syllable; so does Kazakh, whose second value is the stress. Bulgarian is a Paradee-like model (input_ids, voice, speed).
"""
import hashlib
import json
import os
import sys

import onnx
from onnx import helper, numpy_helper
import numpy as np

import build_community as c1
import build_small
import build_tinyvoca
import fast_tinyvoca
import short_pause
import small_tinyvoca

RELEASE = c1.RELEASE = "community-v2"
OUT = c1.OUT = os.path.join(c1.HERE, "work", RELEASE)
MARKS = ["<pad>", "<bos>", "<eos>", "<sp>", ",", ".", "?", "!", ";", ":", "—"]
ZH = MARKS + ("p pʰ m f t tʰ n l k kʰ x tɕ tɕʰ ɕ ʈʂ ʈʂʰ ʂ ʐ ts tsʰ s ŋ ɻ a ɑ ə ɛ e o ɤ i u y z̩ ʐ̩ ɚ aɪ eɪ aʊ oʊ j w ɥ").split()
KO = MARKS + "p t k tɕ p͈ t͈ k͈ tɕ͈ pʰ tʰ kʰ tɕʰ s s͈ h m n ŋ l p̚ t̚ k̚ i e ɛ a ʌ o u ɯ j w ɰ".split()
UZ = {"æ": "a", "y": "i", "ɑ": "ɒ", "ɾ": "r", "ɫ": "l", "ʊ": "u", "ʋ": "v", "χ": "x", "ʁ": "ɣ", "ɪ": "i", "ɨ": "i", "ə": "i",
      "ː": "", "ɔ": "ɒ", "ɵ": "o", "w": "v"}
ID = {"ɛ": "e", "ɔ": "o", "ɪ": "i", "ʊ": "u", "ɐ": "a", "ɑ": "a", "ɹ": "r", "ɾ": "r", "ː": ""}
BG = {"tʃ": "ʧ", "ts": "ʦ", "dʒ": "ʤ", "e": "ɛ", "ɐ": "a", "ə": "ɤ", "o": "ɔ", "ɲ": "nʲ", "ː": "", "ʎ": "lʲ", "ˌ": ""}
DE = {"\u0303": ""}
FALLBACK = {"tiny-voca-de": {"ʏ": "y", "ɑ": "a", "ɐ": "a", "ɹ": "r"}}  # sounds of eSpeak's German it has no token for
LANG = {"zh_CN": ("简体中文", "Chinese", "China"), "ko_KR": ("한국어", "Korean", "South Korea"),
        "uz_UZ": ("Oʻzbekcha", "Uzbek", "Uzbekistan"), "id_ID": ("Bahasa Indonesia", "Indonesian", "Indonesia"),
        "bg_BG": ("Български", "Bulgarian", "Bulgaria"), "en_US": ("English", "English", "United States"),
        "de_DE": ("Deutsch", "German", "Germany"), "kk_KZ": ("қазақша", "Kazakh", "Kazakhstan")}
SYNTHETIC = " (trained on synthetic speech)"
# model -> (folder, symbols or None for model.json's, eSpeak voice, source, licence, replace, reader, {voice: (index, name in the app)})
MODELS = {
    "pocket-voices-zh": ("zh-pocket", ZH, "cmn", "datmt24/pocket-voices" + SYNTHETIC, "Apache-2.0", {}, "pinyin",
                         {"female": (1, "zh_CN-tiny_voca_f"), "male": (0, "zh_CN-tiny_voca_m")}),
    "pocket-voices-ko": ("ko-pocket", KO, "ko", "datmt24/pocket-voices" + SYNTHETIC, "Apache-2.0", {}, "hangul",
                         {"male": (0, "ko_KR-tiny_voca_m"), "female": (1, "ko_KR-tiny_voca_f")}),
    "nano-uzbek": ("uz-nano", None, "uz", "repli-ai/nano-uzbek-tts", "Apache-2.0", UZ, None,
                   {"nilufar": (1, "uz_UZ-tiny_voca_nilufar"), "bekzod": (3, "uz_UZ-tiny_voca_bekzod")}),
    "tiny-voca-id": ("id", None, "id", "kudaliar/tiny-voca-id", "Apache-2.0", ID, None,
                     {"LK1": (1, "id_ID-tiny_voca_m"), "PR1": (0, "id_ID-tiny_voca_f")}),
    "glas-bg": ("bg-glas", None, "bg", "monydochev/bgmtts3-fast", "CC BY 4.0", BG, None,
                {"man": (1, "bg_BG-glas_m1"), "man2": (3, "bg_BG-glas_m2"), "woman": (0, "bg_BG-glas_f1")}),
    # One voice in four moods; "warm" read best (scratch/voice-eval, studio-en-2026-12-28)
    "ada-en": ("ada", None, "en-us", "abishek-aiml/ada-tts-english-4.5m (a voice designed with Qwen3-TTS)", "Apache-2.0",
               {"r": "ɹ"}, None, {"warm": (0, "en_US-tiny_voca_ada")}),
    # Marks its sound as AI-made, inaudibly, inside the graph: that stays. Its emotions are not used
    "tiny-voca-de": ("de", None, "de", "marselnenaj/tiny-voca-de" + SYNTHETIC, "Apache-2.0", DE, None,
                     {"DE-M": (1, "de_DE-tiny_voca_m"), "DE-F": (0, "de_DE-tiny_voca_f")}),
    "tiny-voca-kk": ("kk", None, "kk", "Smit-TV/tiny-voca-kazakh", "CC BY 4.0", {}, "kazakh",
                     {"F": (0, "kk_KZ-tiny_voca_f"), "M": (1, "kk_KZ-tiny_voca_m")}),
}
# More voices of the English model that is hosted already (fast-v1): only a config each, graded with Ada.
# Not "sm3" (story man) and "pf4" (promo woman): the model shouts them, over the top to the user's ear
ENGLISH = {"assistant_f": (0, "a000"), "news_f": (2, "nf2"), "news_m": (3, "nm2"), "promo_m": (7, "pm2")}
NOTICE = """community-v2: small community voices, repackaged for eSpeak NG Advanced
(weights stored as INT8, graphs rewritten).

pocket-voices-zh.onnx, pocket-voices-ko.onnx
                              pocket-voices, https://huggingface.co/datmt24/pocket-voices, Apache-2.0
nano-uzbek.onnx               nano-uzbek-tts, https://huggingface.co/repli-ai/nano-uzbek-tts, Basyra Agent, Apache-2.0
tiny-voca-id.onnx             tiny-voca-id, https://huggingface.co/kudaliar/tiny-voca-id, Apache-2.0
ada-en.onnx                   ada-tts-english-4.5m, https://huggingface.co/abishek-aiml/ada-tts-english-4.5m, Apache-2.0
tiny-voca-de.onnx             tiny-voca-de v0.2.0, https://github.com/marselnenaj/tiny-voca-de, Apache-2.0
                              (all six based on tiny-voca, https://github.com/n4ze3m/tiny-voca, Apache-2.0,
                              https://www.apache.org/licenses/LICENSE-2.0)
tiny-voca-f2-m2.onnx          tiny-voca, https://github.com/n4ze3m/tiny-voca, Muhammed Nazeem, Apache-2.0
tiny-voca-pt.onnx             tiny-voca-pt-pt v2.1.1, https://huggingface.co/joserui/tiny-voca-pt-pt, Apache-2.0
en_US-tiny_voca_<style>       configs for tiny-voca-en.onnx of release fast-v1: tiny-voca-english,
                              https://huggingface.co/oddadmix/tiny-voca-english, Apache-2.0
tiny-voca-kk.onnx             Tiny Voca Kazakh by Smit-TV, https://huggingface.co/Smit-TV/tiny-voca-kazakh, CC BY 4.0
                              (https://creativecommons.org/licenses/by/4.0/), trained on KazakhTTS2 by ISSAI,
                              Nazarbayev University (Mussakhojayeva, Khassanov, Varol), CC BY 4.0,
                              https://github.com/IS2AI/Kazakh_TTS, from tiny-voca-ru by yilbegan, Apache-2.0,
                              https://github.com/yilbegan/tiny-voca-ru
glas-bg.onnx                  bgmtts3-fast, https://huggingface.co/monydochev/bgmtts3-fast, by monydochev,
                              with parts by Sebastian Bodza, CC BY 4.0
                              (https://creativecommons.org/licenses/by/4.0/)

The voices are synthetic: label what they say as computer-generated where that matters.
"""


def bulgarian(src, dst):
    """Paradee's input names, and two operators the app's runtime does not have: ReduceL2 in simpler steps, and
    x * sigmoid(x) with two signs turned, or the runtime would join it to a QuickGelu."""
    m = onnx.load(src)
    g = m.graph
    nodes = []
    swish = {n.output[0]: n.input[0] for n in g.node if n.op_type == "Sigmoid"}
    for n in g.node:
        n.input[:] = ["input_ids" if x == "tokens" else x for x in n.input]
        if n.op_type == "ReduceL2":
            a, o = n.input[0], n.output[0]
            nodes.append(helper.make_node("Mul", [a, a], [o + "/sq"], name=n.name + "/sq"))
            told = {x.name: helper.get_attribute_value(x) for x in n.attribute}
            axes = list(n.input[1:])
            if "axes" in told:
                g.initializer.append(numpy_helper.from_array(np.array(told.pop("axes"), np.int64), o + "/axes"))
                axes = [o + "/axes"]
            nodes.append(helper.make_node("ReduceSum", [o + "/sq", *axes], [o + "/sum"], name=n.name + "/sum", **told))
            nodes.append(helper.make_node("Sqrt", [o + "/sum"], [o], name=n.name + "/root"))
        elif n.op_type == "Mul" and any(swish.get(a) == b for a, b in (n.input, n.input[::-1])):
            s, o = next(a for a in n.input if a in swish), n.output[0]
            nodes += [helper.make_node("Neg", [swish[s]], [o + "/x"], name=n.name + "/x"),
                      helper.make_node("Mul", [o + "/x", s], [o + "/y"], name=n.name),
                      helper.make_node("Neg", [o + "/y"], [o], name=n.name + "/y")]
        else:
            nodes.append(n)
    # Trained without the closing blank the app adds (short labels: 27.6 -> 21.4% character errors without it):
    # cut off here, and given no time.
    for n in nodes:
        n.input[:] = ["bg/open" if x == "input_ids" else x for x in n.input]
        n.output[:] = ["bg/times" if x == "durations" else x for x in n.output]
        n.input[:] = ["bg/times" if x == "durations" else x for x in n.input]
    timed = next(i for i in g.output if i.name == "durations").type.tensor_type.elem_type
    for name, v in (("bg/0", [0]), ("bg/1", [1]), ("bg/-1", [-1])):
        g.initializer.append(numpy_helper.from_array(np.array(v, np.int64), name))
    g.initializer.append(numpy_helper.from_array(np.zeros((1, 1), helper.tensor_dtype_to_np_dtype(timed)), "bg/none"))
    nodes = [helper.make_node("Slice", ["input_ids", "bg/0", "bg/-1", "bg/1"], ["bg/open"], name="bg/open"), *nodes,
             helper.make_node("Concat", ["bg/times", "bg/none"], ["durations"], axis=1, name="bg/durations")]
    del g.node[:]
    g.node.extend(nodes)
    next(i for i in g.input if i.name == "tokens").name = "input_ids"
    onnx.checker.check_model(m)
    onnx.save(m, dst)


def neutral(src, dst):
    """The German model's emotions left at neutral: the app has no such input. Its big weights where quantize() looks."""
    m = onnx.load(src)
    m.graph.input.remove(next(i for i in m.graph.input if i.name == "style"))
    m.graph.initializer.append(numpy_helper.from_array(np.array([0], np.int64), "style"))
    for n in [n for n in m.graph.node if n.op_type == "Constant" and list(n.attribute[0].t.dims) == [576, 192]]:
        t = n.attribute[0].t
        t.name = n.output[0]
        m.graph.initializer.append(t)
        m.graph.node.remove(n)
    onnx.save(m, dst)


def english_styles(patch):
    """The configs of ENGLISH, from the first voice's."""
    with open(os.path.join(c1.HERE, "work/tinyvc-v1/en_US-tiny_voca_assistant_m-medium.onnx.json"), encoding="utf-8") as f:
        first = json.load(f)
    model = os.path.join(c1.HERE, "work/fast-v1/tiny-voca-en.onnx")
    with open(model, "rb") as f:
        model = {"size_bytes": os.path.getsize(model), "md5_digest": hashlib.md5(f.read()).hexdigest()}
    for style, (index, voice) in ENGLISH.items():
        name = "tiny_voca_" + style
        key = f"en_US-{name}-medium"
        with open(os.path.join(OUT, key + ".onnx.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump({**first, "default_speaker_id": index, "tiny_voca": {**first["tiny_voca"], "voice": voice}}, f,
                      ensure_ascii=False, indent=1)
            f.write("\n")
        patch[key] = {"key": key, "name": name, "language": first["language"], "quality": "medium", "num_speakers": 1,
                      "base_url": c1.URL, "source": first["tiny_voca"]["source"] + SYNTHETIC, "license": "Apache-2.0",
                      "files": {"fast-v1/tiny-voca-en.onnx": model,
                                f"{RELEASE}/{key}.onnx.json": c1.entry(key + ".onnx.json")}}


def first_voices(patch):
    """F2 and M2, the first tiny-voca voices: the one model still stored in full, now INT8 like the rest (19.7 -> 5.9 MB)."""
    model = "tiny-voca-f2-m2.onnx"
    dst = os.path.join(OUT, model)
    if not os.path.exists(dst):
        build_small.quantize(os.path.join(c1.HERE, "work/fast-v1/tiny-voca.onnx"), dst, matmul=True)
        small_tinyvoca.small(dst, dst)
        build_tinyvoca.check_ops(dst, c1.OPS)
    smaller(patch, model, "tinyvoca-v1", "en_US", ("f2", "m2"), "n4ze3m/tiny-voca" + SYNTHETIC.replace("synthetic", "Qwen3-TTS"))


def portuguese(patch):
    """Portugal's two voices, whose own weights were still fp16 (15.2 -> 10.4 MB, the sound 45-52 dB from the old file's)."""
    model = "tiny-voca-pt.onnx"
    dst = os.path.join(OUT, model)
    if not os.path.exists(dst):
        small_tinyvoca.small(os.path.join(c1.HERE, "work/fast-v1", model), dst)
        build_tinyvoca.check_ops(dst, c1.OPS)
    smaller(patch, model, "tinyvc-v2", "pt_PT", ("f07", "m02"), "joserui/tiny-voca-pt-pt (v2.1.1)")


def smaller(patch, model, configs, locale, voices, source):
    """Voices of an earlier release with a new model file and their old configs."""
    for voice in voices:
        name = "tiny_voca_" + voice
        key = f"{locale}-{name}-medium"
        with open(os.path.join(c1.HERE, "work", configs, key + ".onnx.json"), "rb") as f:
            raw = f.read()
        patch[key] = {"key": key, "name": name, "language": json.loads(raw)["language"], "quality": "medium", "num_speakers": 1,
                      "base_url": c1.URL, "source": source,
                      "license": "Apache-2.0",
                      "files": {f"{RELEASE}/{model}": c1.entry(model), f"{configs}/{key}.onnx.json":
                                {"size_bytes": len(raw), "md5_digest": hashlib.md5(raw).hexdigest()}}}


def main(src, only):
    os.makedirs(OUT, exist_ok=True)
    patch = {}
    with open(os.path.join(OUT, "NOTICE.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(NOTICE)
    for model, (folder, symbols, espeak, source, licence, replace, reader, voices) in MODELS.items():
        if only and model not in only:
            continue
        folder, dst = os.path.join(src, folder), os.path.join(OUT, model + ".onnx")
        raw, own, q = (os.path.join(folder, x) for x in ("model.onnx", model + ".own.onnx", model + ".q.onnx"))
        tiny = espeak != "bg"
        if not os.path.exists(dst):  # delete a file to build it again
            was = raw
            change = {"pinyin": c1.vietnamese, "hangul": c1.vietnamese}.get(reader) or {"bg": bulgarian, "de": neutral}.get(espeak)
            if change:
                change(raw, own)
                raw = own
            m = onnx.load(raw)  # they open with 0.1-0.5 s of silence
            if espeak != "kk":  # which reads worse without them: 1.5 -> 9% character errors in short texts
                short_pause.shorten(m.graph, *(("durations", 4, 4) if tiny else ("dur", 5, 0, onnx.TensorProto.FLOAT)))
            onnx.save(m, own)
            build_small.quantize(own, q if tiny else dst, matmul=True)
            if tiny:
                fast_tinyvoca.fast(q, dst)
                small_tinyvoca.small(dst, dst)
            build_tinyvoca.check_ops(dst, c1.OPS)
            print(model, os.path.getsize(was), "->", os.path.getsize(dst), flush=True)
        if symbols is None:
            symbols = json.load(open(os.path.join(folder, "model.json"), encoding="utf-8"))["symbols"]
        ids = {s: [i] for i, s in reversed(list(enumerate(symbols)))}  # the first of a symbol listed twice
        ids.update({"_": [0], "^": [1], "$": [2]} if tiny else {"_": [0], "^": [0], "$": [0]})
        ids = dict(sorted(ids.items(), key=lambda kv: kv[1]))
        for voice, (index, short) in voices.items():
            key, locale = short + "-medium", short[:5]
            native, english, country = LANG[locale]
            cfg = {"audio": {"sample_rate": 24000, "quality": "medium"}, "espeak": {"voice": espeak},
                   "language": {"code": locale, "family": locale[:2], "region": locale[3:], "name_native": native,
                                "name_english": english, "country_english": country},
                   "dataset": short[6:], "phoneme_type": "tiny_voca" if tiny else "paradee", "phoneme_id_map": ids,
                   "num_symbols": len(symbols), "num_speakers": 1, "speaker_id_map": {}, "default_speaker_id": index,
                   "hop_length": 256, "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8}}
            told = {"source": source.split(" (")[0], "voice": voice, "replace": replace}
            cfg["tiny_voca" if tiny else "paradee"] = {
                **told, **({"fallback": FALLBACK.get(model, {}), "stress": True} if tiny else {}), **({"reader": reader} if reader else {})}
            with open(os.path.join(OUT, key + ".onnx.json"), "w", encoding="utf-8", newline="\n") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=1)
                f.write("\n")
            patch[key] = {"key": key, "name": short[6:], "language": cfg["language"], "quality": "medium", "num_speakers": 1,
                          "base_url": c1.URL, "source": source, "license": licence,
                          "files": {f"{RELEASE}/{n}": c1.entry(n) for n in (model + ".onnx", key + ".onnx.json")}}
    english_styles(patch)
    first_voices(patch)
    portuguese(patch)
    path = OUT + "-catalog_patch.json"
    if only and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            patch = {**json.load(f), **patch}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(patch, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
