"""Qwen3-TTS smoke test.

1) CustomVoice : English/Korean speech with preset speakers
2) Voice Clone : voice cloning from a reference (online URL, local file)  ← needs a -Base model

Results are saved to outputs/.

Examples:
  python test_tts.py                         # both 1) and 2)
  python test_tts.py --skip-custom           # Voice Clone only
  python test_tts.py --skip-clone            # CustomVoice only
  python test_tts.py --ref-audio "D:\\voice\\me.wav" --ref-text "the sentence actually spoken in the reference"
  python test_tts.py --clone-model Qwen/Qwen3-TTS-12Hz-0.6B-Base   # clone with the lighter model
"""

import argparse
import gc
import os
import time

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

CUSTOM_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
CLONE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")

# ── 1) CustomVoice test sentences ─────────────────────────────────────
CUSTOM_CASES = [
    ("en_ryan", "English", "Ryan",
     "Welcome to the drone light show! Tonight, five hundred drones will paint the sky above the river.", ""),
    ("en_aiden_happy", "English", "Aiden",
     "Hello everyone, thanks for joining the live room. Get ready, the show starts in ten seconds!", "Very happy and excited."),
    ("ko_sohee", "Korean", "Sohee",
     "안녕하세요, 드론 라이트 쇼에 오신 것을 환영합니다. 잠시 후 공연이 시작됩니다.", ""),
]

# ── 2) Voice Clone references ────────────────────────────────────────
# ref_text should match exactly what is spoken in the reference for good quality.
# (if unknown, ref_text=None → x_vector_only_mode clones timbre only, somewhat lower quality)
# the official Qwen sample (qianwen-res.oss-cn-beijing.aliyuncs.com/.../clone.wav) is unreachable from this network →
# use the LibriSpeech sample on Hugging Face (FLAC, about 10 s)
ONLINE_REF = {
    "name": "online",
    "audio": "https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/1.flac",
    "text": ("He hoped there would be stew for dinner, turnips and carrots and bruised potatoes "
             "and fat mutton pieces to be ladled out in thick, peppered, flour-fattened sauce."),
}
# local default: reuse en_ryan.wav from 1) as the reference (its sentence is known exactly)
LOCAL_REF = {
    "name": "local",
    "audio": os.path.join(OUT, "en_ryan.wav"),
    "text": CUSTOM_CASES[0][3],
}
# local OGG (Opus) reference: en_ryan.wav converted to OGG (tested only if present)
LOCAL_OGG_REF = {
    "name": "local_ogg",
    "audio": os.path.join(OUT, "ref_test_opus.ogg"),
    "text": CUSTOM_CASES[0][3],
}
CLONE_TEXTS = [
    ("en", "English", "This voice was cloned from a short reference clip. The drone show is about to begin."),
    ("ko", "Korean", "이 목소리는 짧은 참고 음성으로 복제되었습니다. 곧 드론 쇼가 시작됩니다."),
]


def fetch_url(url: str, tries: int = 10) -> str:
    """Download a reference URL into ref_cache/ with retries and return the local path (qwen-tts has no retries)."""
    import hashlib
    import urllib.request
    cache = os.path.join(HERE, "ref_cache")
    os.makedirs(cache, exist_ok=True)
    ext = os.path.splitext(url.split("?")[0])[1] or ".wav"
    path = os.path.join(cache, hashlib.sha1(url.encode()).hexdigest()[:16] + ext)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    for i in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "qwen3-tts-test"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
            with open(path, "wb") as f:
                f.write(data)
            return path
        except Exception as e:
            w = min(2 ** i, 20)
            print(f"  URL download failed ({i}/{tries}): {e} → retrying in {w}s")
            time.sleep(w)
    raise RuntimeError(f"Could not download the reference URL: {url}")


def vram() -> str:
    return f"{torch.cuda.memory_allocated() / 2**30:.2f} GiB"


def save(name: str, wav, sr: int, elapsed: float) -> None:
    dur = len(wav) / sr
    path = os.path.join(OUT, f"{name}.wav")
    sf.write(path, wav, sr)
    print(f"  [{name}] {dur:.1f}s audio, generated in {elapsed:.1f}s (RTF {elapsed / dur:.2f}) → {path}")


def load(model_id: str) -> Qwen3TTSModel:
    t = time.time()
    m = Qwen3TTSModel.from_pretrained(model_id, device_map="cuda:0", dtype=torch.bfloat16)
    print(f"Model load {model_id}: {time.time() - t:.1f}s, VRAM {vram()}")
    return m


def free(model) -> None:
    del model
    gc.collect()
    torch.cuda.empty_cache()


def run_custom() -> None:
    print("\n=== 1) CustomVoice ===")
    model = load(CUSTOM_MODEL)
    print("Supported speakers:", model.get_supported_speakers())
    for name, lang, spk, text, inst in CUSTOM_CASES:
        kw = dict(text=text, language=lang, speaker=spk)
        if inst:
            kw["instruct"] = inst
        t = time.time()
        wavs, sr = model.generate_custom_voice(**kw)
        save(name, wavs[0], sr, time.time() - t)
    free(model)  # free it so two models are never on the 8GB GPU at once


def run_clone(clone_model: str, refs: list[dict]) -> None:
    print("\n=== 2) Voice Clone ===")
    model = load(clone_model)
    for ref in refs:
        audio, text = ref["audio"], ref["text"]
        is_url = audio.startswith(("http://", "https://"))
        if not is_url and not os.path.exists(audio):
            print(f"  [{ref['name']}] no reference, skipping: {audio}")
            continue
        print(f"  reference ({ref['name']}): {audio}")
        if is_url:
            try:
                audio = fetch_url(audio)
            except RuntimeError as e:
                print(f"  [{ref['name']}] skipped: {e}")
                continue
            print(f"    → local cache: {audio}")
        t = time.time()
        # extract reference features once and reuse them for several sentences
        prompt = model.create_voice_clone_prompt(
            ref_audio=audio,  # URL, local path, base64 or (numpy, sr) all work
            ref_text=text,
            x_vector_only_mode=text is None,
        )
        print(f"  prompt built in {time.time() - t:.1f}s")
        for tag, lang, sentence in CLONE_TEXTS:
            t = time.time()
            wavs, sr = model.generate_voice_clone(text=sentence, language=lang, voice_clone_prompt=prompt)
            save(f"clone_{ref['name']}_{tag}", wavs[0], sr, time.time() - t)
    free(model)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--skip-custom", action="store_true")
    p.add_argument("--skip-clone", action="store_true")
    p.add_argument("--clone-model", default=CLONE_MODEL)
    p.add_argument("--ref-audio", help="local reference file (or URL); replaces the default local reference")
    p.add_argument("--ref-text", help="the reference's actual transcript; omit to clone timbre only (x-vector mode)")
    a = p.parse_args()

    os.makedirs(OUT, exist_ok=True)
    print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0))

    if not a.skip_custom:
        run_custom()
    if not a.skip_clone:
        local = dict(LOCAL_REF)
        if a.ref_audio:
            local = {"name": "local", "audio": a.ref_audio, "text": a.ref_text}
        run_clone(a.clone_model, [ONLINE_REF, local, LOCAL_OGG_REF])

    print(f"\nPeak VRAM: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
