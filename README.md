# eSpeak NG Advanced voices

The natural voices of [eSpeak NG Advanced](https://github.com/animeshahilya/espeak-ng), an Android text-to-speech app and NVDA add-on: the voice files, and the scripts that make them.

- [Listen to the voices](https://animeshahilya.github.io/sherpa-onnx-respin-syspin/)
- [All voices, with who made them and their licences](VOICES.md)
- [Get the app or the add-on](https://github.com/animeshahilya/espeak-ng/releases/latest), which download the voices for you

This project began with the RESPIN and SYSPIN voices, so its address still carries their names. The address stays: every released app and add-on downloads from it.

## Voice families

| Family | Languages | Releases | Made with |
|---|---|---|---|
| Piper | many | `int8-v1` to `int8-v9`, `fast-v1` (Natasha, Rapunzelina) | `build_small.py`, `build_refresh.py`, `build_piper_rest.py` |
| SYSPIN and Rasa | India | `int8-v1`, `piper-v2` (settings), `v1.0.0` (originals) | `export_respin_syspin_to_onnx.py`, `build_rasa_stock.py`, `build_compact.py`, `build_piper_configs.py` |
| tiny-voca | English, German, Spanish, French, Arabic, Russian, Portuguese, Turkish, Swahili, Urdu, Greek, Italian, Persian, Vietnamese, Japanese, Indian languages | `fast-v1`, `community-v1` to `community-v3`; settings in `tinyvoca-v1`, `tinyvc-v1`, `tinyvc-v2`, `tinyru-v1`, `tinyurdu-v1`, `tinyindic-v1`, `tinyvanya-v1`, `emma-v1` | `build_tiny*.py`, `build_community.py` (its Japanese dictionary: `build_japanese_dict.py`), `build_community2.py`, `build_kartoffel.py`, `build_emma.py`, `build_fast.py`, `fast_tinyvoca.py` |
| Kitten | English, German, Portuguese, Italian, Hindi | `kitten-v1`, `kitten-v2` | `build_kitten.py` |
| Kokoro | English | `kitten-v3` | `export_kokoro.py`, `build_kokoro.py` |
| Pocket | English | `pocket-v3` (app), `pocket-v2`, `fast-v1` (NVDA add-on) | `build_pocket*.py`, `fast_pocket.py` |
| Paradee | Brazilian Portuguese, Tamil | `fast-v1`; settings in `paradee-v1` | `build_paradee.py`, `fast_engines.py` |
| Vekol | Central Kurdish | `ckb-v1` | `build_vekol.py` |

`samples-v1` holds a recorded sample of each voice (`build_samples.py`).

## Folders

| Folder | What is in it |
|---|---|
| `builders/` | The scripts in use. They expect the app's project beside this one, as `../espeak-ng`. |
| `tokens/` | Letter tables and names of the SYSPIN and Rasa voices |
| `archive/` | Old experiments, reports and the first website |
| `work/` | Not in git: models and samples, one folder per release |

## Rules for releases

- A released file is never changed. A new or better model gets a new release name.
- Publish the files first, then the app's voice list that names them.
- Before deleting a release, check that no app version still in use downloads from it.
- After the app's lists change, run `python builders/build_site.py` and commit `index.html` and `VOICES.md`.

## Licences

Every voice keeps the licence of the people who made it; see [VOICES.md](VOICES.md) and the notice files in the releases. SYSPIN voices are by [SPIRE Lab, IISc Bengaluru](https://spire.ee.iisc.ac.in/), and Rasa voices by [AI4Bharat](https://ai4bharat.iitm.ac.in/).
