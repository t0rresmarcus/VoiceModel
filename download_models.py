"""Download the required models file by file, retrying automatically until they succeed.

- Resumes from where it stopped after a disconnect (uses .incomplete files in the Hugging Face cache)
- Each finished file is verified against the size registered on Hugging Face
- Files already downloaded are not fetched again, so it is safe to re-run any number of times

Run:   python download_models.py            # all MODELS below
       python download_models.py dia whisper # only some
"""

import os
import sys
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")       # off: Xet can stall without raising an error
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")  # drop and retry after 60 s without response
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")

from fnmatch import fnmatch  # noqa: E402

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

MODELS = {
    "qwen_base": ("Qwen/Qwen3-TTS-12Hz-1.7B-Base", ["*"]),
    "qwen_custom": ("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", ["*"]),
    "dac": ("descript/dac_44khz", ["*.json", "*.safetensors"]),
    "dia": ("nari-labs/Dia-1.6B-0626", ["*.json", "*.safetensors"]),  # skip the duplicate .pth/.bin copies (12.9 GB)
    "whisper": ("openai/whisper-large-v3-turbo", ["*.json", "model.safetensors", "*.txt"]),
}
SKIP = [".gitattributes", "*.md"]


def retry(fn, what, max_wait=60):
    n = 0
    while True:
        n += 1
        try:
            return fn()
        except KeyboardInterrupt:
            raise
        except Exception as e:  # network errors come in many types, so catch broadly
            w = min(max_wait, 2 ** min(n, 6))
            print(f"    disconnected ({what}, attempt {n}): {type(e).__name__}: {str(e)[:120]} → retrying in {w}s", flush=True)
            time.sleep(w)


def fmt(n):
    return f"{n / 2**30:.2f}GB" if n > 2**30 else f"{n / 2**20:.1f}MB"


def download_repo(repo, patterns):
    api = HfApi()
    info = retry(lambda: api.model_info(repo, files_metadata=True), f"{repo} file list")
    files = [s for s in info.siblings
             if any(fnmatch(s.rfilename, p) for p in patterns) and not any(fnmatch(s.rfilename, p) for p in SKIP)]
    total = sum(s.size or 0 for s in files)
    print(f"\n■ {repo}: {len(files)} files, {fmt(total)}", flush=True)
    for i, s in enumerate(sorted(files, key=lambda s: s.size or 0), 1):
        t = time.time()
        path = retry(lambda: hf_hub_download(repo, s.rfilename), s.rfilename)
        size = os.path.getsize(path)
        ok = s.size is None or size == s.size
        speed = size / max(time.time() - t, 1e-6)
        print(f"  [{i}/{len(files)}] {'✅' if ok else '❌ size mismatch'} {s.rfilename} {fmt(size)}"
              f"{f'  ({fmt(speed)}/s)' if size > 50 * 2**20 else ''}", flush=True)
        if not ok:
            os.remove(path)
            raise SystemExit(f"Size mismatch: {s.rfilename} ({size} != {s.size}). Please run again.")
    print(f"  → {repo} done", flush=True)


def main():
    keys = sys.argv[1:] or list(MODELS)
    for k in keys:
        repo, patterns = MODELS[k]
        download_repo(repo, patterns)
    print("\nAll model downloads complete")


if __name__ == "__main__":
    main()
