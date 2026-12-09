"""Qwen3-TTS Voice Clone web UI.

Takes the reference voice in 3 ways:
  - online link (URL)  : downloaded with automatic retries
  - local file path     : e.g. D:\\voice\\me.wav  (pasting with quotes is fine)
  - upload / microphone recording

Run:
  python clone_webui.py                                   # http://127.0.0.1:8012
  python clone_webui.py --model Qwen/Qwen3-TTS-12Hz-0.6B-Base --port 8012
"""

import argparse
import hashlib
import os
import re
import time
import urllib.request

import gradio as gr
import numpy as np
import torch
from qwen_tts import Qwen3TTSModel

HERE = os.path.dirname(os.path.abspath(__file__))
REF_CACHE = os.path.join(HERE, "ref_cache")  # where references from URLs are stored
OUT = os.path.join(HERE, "outputs", "webui_clone")

# the official Qwen sample (Alibaba OSS) is unreachable from this network → LibriSpeech sample on Hugging Face
SAMPLE_URL = "https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/1.flac"
SAMPLE_URL_TEXT = ("He hoped there would be stew for dinner, turnips and carrots and bruised potatoes "
                   "and fat mutton pieces to be ladled out in thick, peppered, flour-fattened sauce.")
LANGS = ["Auto", "Korean", "English", "Chinese", "Japanese", "German",
         "French", "Russian", "Portuguese", "Spanish", "Italian"]

MODEL: Qwen3TTSModel | None = None
_prompt_cache: dict[tuple, object] = {}  # (reference path, transcript, x-vector) → prompt


# ── reference preparation ──────────────────────────────────────────────────
def fetch_url(url: str, tries: int = 8) -> str:
    """Download a URL into ref_cache/ and return the local path. Reuses earlier downloads."""
    os.makedirs(REF_CACHE, exist_ok=True)
    ext = os.path.splitext(url.split("?")[0])[1] or ".wav"
    path = os.path.join(REF_CACHE, hashlib.sha1(url.encode()).hexdigest()[:16] + ext)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    last = None
    for i in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "qwen3-tts-clone-webui"})
            with urllib.request.urlopen(req, timeout=30) as r, open(path + ".part", "wb") as f:
                f.write(r.read())
            os.replace(path + ".part", path)
            return path
        except Exception as e:  # retry for unstable networks
            last = e
            time.sleep(min(2 ** i, 20))
    raise gr.Error(f"Failed to download the reference URL ({tries} tries): {last}")


# reference input modes (shown on screen and compared in code)
MODE_URL, MODE_LOCAL, MODE_UPLOAD = "Online link", "Local file path", "Upload / record"


def resolve_ref(mode: str, url: str, local_path: str, uploaded: str | None) -> str:
    if mode == MODE_URL:
        url = (url or "").strip()
        if not url.startswith(("http://", "https://")):
            raise gr.Error("Enter a link starting with http:// or https://.")
        return fetch_url(url)
    if mode == MODE_LOCAL:
        p = (local_path or "").strip().strip('"').strip("'")
        if not p:
            raise gr.Error("Enter a local file path.")
        if not os.path.isfile(p):
            raise gr.Error(f"File not found: {p}")
        return p
    if not uploaded:
        raise gr.Error("Upload or record a reference voice.")
    return uploaded


# ── sentence splitting (for batch generation) ─────────────────────────────────────────
MAX_BATCH = 8  # max sentences per batch given 8GB VRAM


def split_sentences(text: str, min_len: int = 12) -> list[str]:
    """Split on punctuation (. ! ? 。 ！ ？ …); pieces that are too short are joined to the previous sentence."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?。！？…])\s+|\n+", text) if p.strip()]
    out: list[str] = []
    for p in parts:
        if out and len(p) < min_len:
            out[-1] += " " + p
        else:
            out.append(p)
    return out or [text.strip()]


# ── generation ──────────────────────────────────────────────────────────
def generate(mode, url, local_path, uploaded, ref_text, x_vector_only, text, language, batch_split=True):
    if not (text or "").strip():
        raise gr.Error("Enter the text to synthesize.")
    ref_text = (ref_text or "").strip() or None
    x_vec = bool(x_vector_only) or ref_text is None  # no transcript → clone timbre only

    ref = resolve_ref(mode, url, local_path, uploaded)
    key = (os.path.abspath(ref), os.path.getmtime(ref), ref_text, x_vec)

    t0 = time.time()
    prompt = _prompt_cache.get(key)
    if prompt is None:
        prompt = MODEL.create_voice_clone_prompt(ref_audio=ref, ref_text=ref_text, x_vector_only_mode=x_vec)
        _prompt_cache[key] = prompt
        prompt_note = f"reference analysis {time.time() - t0:.1f}s"
    else:
        prompt_note = "reference analysis cached"

    t1 = time.time()
    sents = split_sentences(text) if batch_split else [text.strip()]
    pieces, sr = [], 24000
    # generate sentences together (batched) → sentences share the per-step GPU launch overhead
    for i in range(0, len(sents), MAX_BATCH):
        chunk = sents[i:i + MAX_BATCH]
        wavs, sr = MODEL.generate_voice_clone(
            text=chunk if len(chunk) > 1 else chunk[0],
            language=[language] * len(chunk) if len(chunk) > 1 else language,
            voice_clone_prompt=prompt * len(chunk) if len(chunk) > 1 else prompt,
        )
        pieces += [np.asarray(w, dtype=np.float32) for w in wavs]
    gap = np.zeros(int(sr * 0.15), dtype=np.float32)  # 0.15 s pause between sentences
    wav = np.concatenate([x for p in pieces for x in (p, gap)][:-1]) if len(pieces) > 1 else pieces[0]
    el = time.time() - t1
    dur = len(wav) / sr

    os.makedirs(OUT, exist_ok=True)
    import soundfile as sf
    out_path = os.path.join(OUT, time.strftime("clone_%Y%m%d_%H%M%S.wav"))
    sf.write(out_path, wav, sr)

    info = (f"Reference: {ref}\n"
            f"Mode: {'timbre only (x-vector)' if x_vec else 'transcript + timbre (full)'} · "
            f"{f'{len(sents)} sentences batched' if len(sents) > 1 else 'single pass'}\n"
            f"{prompt_note} · generated in {el:.1f}s · audio {dur:.1f}s · RTF {el / dur:.2f}\n"
            f"Saved: {out_path}\n"
            f"Peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    return (sr, wav), info


def build_ui(model_id: str) -> gr.Blocks:
    with gr.Blocks(title="Qwen3-TTS Voice Clone") as demo:
        gr.Markdown(f"## Qwen3-TTS Voice Clone\nModel: `{model_id}`")
        with gr.Row():
            with gr.Column():
                mode = gr.Radio([MODE_URL, MODE_LOCAL, MODE_UPLOAD], value=MODE_URL, label="Reference input")
                url = gr.Textbox(label="Online link (URL)", value=SAMPLE_URL)
                local_path = gr.Textbox(label="Local file path", placeholder=r"D:\voice\me.wav", visible=False)
                uploaded = gr.Audio(label="Upload or record with microphone", sources=["upload", "microphone"],
                                    type="filepath", visible=False)
                ref_text = gr.Textbox(label="Reference transcript (more accurate = better quality; "
                                            "leave empty to clone timbre only)",
                                      value=SAMPLE_URL_TEXT, lines=2)
                x_vec = gr.Checkbox(label="Clone timbre only (x-vector mode, no transcript needed)", value=False)
            with gr.Column():
                text = gr.Textbox(label="Text to synthesize", lines=4,
                                  value="Hello and welcome to tonight's drone light show. The show will begin shortly.")
                language = gr.Dropdown(LANGS, value="Auto", label="Language")
                batch_split = gr.Checkbox(value=True, label="Split into sentences and generate them together "
                                                            "(faster for long text)")
                btn = gr.Button("Generate", variant="primary")
                audio_out = gr.Audio(label="Result", type="numpy")
                info = gr.Textbox(label="Info", lines=5)

        def switch(m):
            return (gr.update(visible=m == MODE_URL),
                    gr.update(visible=m == MODE_LOCAL),
                    gr.update(visible=m == MODE_UPLOAD))

        mode.change(switch, mode, [url, local_path, uploaded])
        btn.click(generate, [mode, url, local_path, uploaded, ref_text, x_vec, text, language, batch_split],
                  [audio_out, info])
    return demo


def main():
    global MODEL
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    p.add_argument("--ip", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8012)
    a = p.parse_args()

    print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0))
    t = time.time()
    MODEL = Qwen3TTSModel.from_pretrained(a.model, device_map="cuda:0", dtype=torch.bfloat16)
    print(f"Model load {time.time() - t:.1f}s, VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GiB")

    demo = build_ui(a.model)
    demo.queue(default_concurrency_limit=1)  # 8GB VRAM: one at a time
    demo.launch(server_name=a.ip, server_port=a.port)


if __name__ == "__main__":
    main()
