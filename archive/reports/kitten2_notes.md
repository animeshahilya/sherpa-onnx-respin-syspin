KittenTTS 2 Nano for English, German, Portuguese and Italian (https://huggingface.co/KittenML/kitten-tts-2-nano, commit 0843ae61, Apache-2.0): 17M-parameter StyleTTS 2 students, 24 kHz, one model per language.

- kitten-2-nano-<lang>.onnx (en, de, pt, it): KittenML's kitten_tts_2_nano_<lang>.onnx, unchanged (int8 weights). Shared by that language's voices. SHA-256 in NOTICE.txt.
- <code>-kitten_<voice>-medium.style.bin: each voice's style pack, KittenML's voices_<lang>.npz row table (510 x 256 float32, little-endian), unchanged data.
- <code>-kitten_<voice>-medium.onnx.json: one config per voice for the espeak-ng app (phoneme_type "kitten", build_kitten.py), with misaki's folds of tied eSpeak NG IPA ("replace").
- NOTICE.txt: source and licence.

Voices: English Eleanor, Martha, Serena, Iris, Grace, Edith, Otis, Vincent, Max, Danny; German Anna, Mia, Lukas, Paul; Portuguese (Brazil) Juliana, Larissa, Gustavo, Caio; Italian Francesca, Alessandro, Giorgio, Davide.

Graded by ASR on the app's corpora, fed the app's eSpeak NG IPA (PC), character errors: English Vincent 2.5 %, Max 3.6 %, Grace 4.0 % (HFC 6.2 %, Amy 6.5 %); German Lukas and Mia 9.6 % (Thorsten 14.2 %); Portuguese Juliana and Larissa 3.3 % (Faber 9.3 %); Italian Davide 5.7 % (Serena 6.8 %).
