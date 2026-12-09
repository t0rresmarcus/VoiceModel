# VoiceModel

A local text-to-speech workbench that runs three open models on a single 8GB GPU, with one web UI for all of them.

| Model | What it does |
|---|---|
| [Qwen3-TTS 1.7B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | Voice cloning from a reference recording, 10 languages |
| [Qwen3-TTS 1.7B CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) | 9 preset speakers with style instructions |
| [Dia 1.6B](https://huggingface.co/nari-labs/Dia-1.6B-0626) | English dialogue (`[S1]`/`[S2]`, non-verbal cues like `(laughs)`), optional cloning |
| [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | Transcribes the reference audio automatically |

Only one model is kept on the GPU at a time; switching models swaps them automatically.

## Features

- **Unified web UI** (`tts_webui.py`): synthesize, compare models side by side, and browse saved results.
- **UI in 10 languages**: English (default), Korean, Chinese, Spanish, Portuguese, Russian, Japanese, French, Italian, German.
- **Reference input** from a local file path, an online URL, or upload / microphone, with Whisper auto-transcription.
- **CUDA Graph speed-ups** that keep the original weights and sampling rules:
  - `fast_qwen.py`: Qwen3 code predictor, RTF ~0.9-1.26 → ~0.37-0.45.
  - `fast_dia.py`: Dia decoder step plus a sync-free generation loop, RTF 2.64 → 1.60. Tokens are identical to Hugging Face at the same seed.
- **Results saved per model** as `.wav` plus a `.json` with settings and speed. Dia also records the seed actually used.
- **Download tools for unstable networks**: retrying, resuming, size-verified downloads, and a watchdog that restarts stalled downloads.

## Setup

```bash
conda create -n qwen3-tts python=3.12
conda activate qwen3-tts
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

python download_models.py          # all models (~16GB), retries until complete
# or: python download_watchdog.py  # same, restarting automatically if a download stalls
```

Gradio needs `ffmpeg` on `PATH` for non-WAV uploads (ogg/mp3/flac).

## Run

```bash
python tts_webui.py                # http://127.0.0.1:8020   (add --lang ko etc. for another UI language)
```

On Windows, `start_tts_webui.bat` does the same. Edit the conda and ffmpeg paths in the `.bat` files to match your machine.

Other entry points:

| File | Purpose |
|---|---|
| `clone_webui.py` | Older Qwen3 Base voice-clone UI (port 8012) |
| `synth_test_samples.py` | Batch: clone every voice in `test_samples/` with Qwen3 Base (Korean + English) and Dia (English) |
| `test_tts.py` | Smoke test for Qwen3-TTS CustomVoice and voice cloning |
| `download_retry.py` | Generic resumable URL / Hugging Face downloader |

## Project layout

```
tts_engines.py      engine wrappers + ModelManager (one model on the GPU at a time)
tts_webui.py        unified Gradio web UI
webui_i18n.py       UI translations
fast_qwen.py        Qwen3-TTS CUDA Graph speed-up
fast_dia.py         Dia CUDA Graph speed-up
test_samples/       reference voices used by the batch script
outputs/            generated audio (not in git)
```

## Notes

- Tested on Windows 11, RTX 4060 Laptop GPU (8GB), Python 3.12, CUDA 12.6.
- Dia speaks English only; the UI blocks non-Latin text for Dia.
- Set `QWEN_FAST=0` or `DIA_FAST=0` to turn the speed-ups off.
- Model weights are downloaded from Hugging Face and follow their own licenses.
