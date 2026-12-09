"""Downloader that finishes even on an unstable network.

Two modes:
  1) URL mode : retries automatically, resuming from where it stopped (HTTP Range)
       python download_retry.py url <URL> -o <output path> [--sha256 HASH]
  2) HF mode  : retries automatically until a whole Hugging Face model is downloaded
       python download_retry.py hf <repo_id> [--local-dir DIR]
     (must be run with a Python that has huggingface_hub installed)

Common options: --max-attempts N (default 0 = unlimited), --max-wait seconds (cap on retry wait, default 60)
"""

import argparse
import hashlib
import os
import sys
import time
import urllib.error
import urllib.request

CHUNK = 1024 * 1024  # 1 MiB
TIMEOUT = 60  # socket no-response timeout (seconds)


def backoff(attempt: int, max_wait: int) -> int:
    return min(max_wait, 2 ** min(attempt, 6))


def fmt(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def remote_size(url: str) -> int | None:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        cl = r.headers.get("Content-Length")
        return int(cl) if cl else None


def download_once(url: str, part: str, total: int | None) -> None:
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if total is not None and have >= total:
        return
    req = urllib.request.Request(url)
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        if have and r.status != 206:  # server refused to resume → start over
            print("  Server does not support resuming; downloading from the start.")
            have = 0
            mode = "wb"
        else:
            mode = "ab"
        last = time.time()
        start_have, start_t = have, time.time()
        with open(part, mode) as f:
            while True:
                buf = r.read(CHUNK)
                if not buf:
                    break
                f.write(buf)
                have += len(buf)
                if time.time() - last >= 2:
                    speed = (have - start_have) / max(time.time() - start_t, 1e-6)
                    pct = f"{have / total * 100:5.1f}%" if total else ""
                    print(f"  {pct} {fmt(have)} / {fmt(total or 0)}  {fmt(speed)}/s", flush=True)
                    last = time.time()
    if total is not None and os.path.getsize(part) < total:
        raise ConnectionError("The connection dropped midway")


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def cmd_url(a) -> int:
    out = a.output or os.path.basename(urllib.request.unquote(a.url.split("?")[0]))
    part = out + ".part"
    attempt, total = 0, None
    if os.path.exists(out) and not os.path.exists(part):
        try:
            total = remote_size(a.url)
        except Exception:
            total = None
        if total is not None and os.path.getsize(out) >= total:
            print(f"Already exists: {out}")
            return 0
        # partial file left by another tool (curl etc.) → take it over for resuming
        print(f"Found an incomplete file ({fmt(os.path.getsize(out))}), resuming.")
        os.replace(out, part)
    fails = 0  # consecutive failures without progress (for the wait time)
    while True:
        attempt += 1
        before = os.path.getsize(part) if os.path.exists(part) else 0
        try:
            if total is None:
                total = remote_size(a.url)
            print(f"[attempt {attempt}] downloading {fmt(total or 0)} → {out}", flush=True)
            download_once(a.url, part, total)
            break
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            if a.max_attempts and attempt >= a.max_attempts:
                print(f"Failed: {e}")
                return 1
            now = os.path.getsize(part) if os.path.exists(part) else 0
            fails = 0 if now > before else fails + 1  # reset the wait if anything was received
            w = backoff(fails, a.max_wait)
            print(f"  disconnected: {e} → retrying in {w}s", flush=True)
            time.sleep(w)
    if a.sha256:
        print("Verifying SHA256...")
        got = sha256_of(part)
        if got.lower() != a.sha256.lower():
            print(f"Hash mismatch! expected {a.sha256}, got {got}. Delete the file and download again.")
            return 2
        print("Hash matches")
    os.replace(part, out)
    print(f"Done: {out} ({fmt(os.path.getsize(out))})")
    return 0


def cmd_hf(a) -> int:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("huggingface_hub is missing. Run with the python of the qwen3-tts environment.")
        return 1
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    attempt = 0
    while True:
        attempt += 1
        try:
            print(f"[attempt {attempt}] downloading {a.repo_id}...", flush=True)
            path = snapshot_download(a.repo_id, local_dir=a.local_dir, allow_patterns=a.include or None)
            print(f"Done: {path}")
            return 0
        except KeyboardInterrupt:
            raise
        except Exception as e:  # network errors come in many types, so catch broadly and retry
            if a.max_attempts and attempt >= a.max_attempts:
                print(f"Failed: {e}")
                return 1
            w = backoff(attempt, a.max_wait)
            print(f"  disconnected: {type(e).__name__}: {e} → retrying in {w}s (downloaded files are kept)", flush=True)
            time.sleep(w)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--max-attempts", type=int, default=0)
    p.add_argument("--max-wait", type=int, default=60)
    sub = p.add_subparsers(dest="mode", required=True)
    pu = sub.add_parser("url")
    pu.add_argument("url")
    pu.add_argument("-o", "--output")
    pu.add_argument("--sha256")
    ph = sub.add_parser("hf")
    ph.add_argument("repo_id")
    ph.add_argument("--local-dir")
    ph.add_argument("--include", nargs="*", help="only download files matching these patterns (e.g. *.json *.safetensors)")
    a = p.parse_args()
    return cmd_url(a) if a.mode == "url" else cmd_hf(a)


if __name__ == "__main__":
    sys.exit(main())
