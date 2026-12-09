"""Watchdog for download_models.py: catches connections that stall without an error (size stops growing) and restarts.

- If the *.incomplete file sizes in the Hugging Face cache and the progress output do not change for STALL_S seconds, kill and restart
- A restart resumes from what was already downloaded, so nothing is lost
- Exits when download_models.py exits with 0 (all done)

Run:   python download_watchdog.py dia qwen_base   (arguments are passed through to download_models.py)
"""

import glob
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
STALL_S = 120


def incomplete_sizes():
    out = {}
    for p in glob.glob(os.path.join(CACHE, "models--*", "blobs", "*.incomplete")):
        try:
            out[p] = os.path.getsize(p)
        except OSError:
            pass
    return out


def run_once(args):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    proc = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "download_models.py"), *args],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                            encoding="utf-8", errors="replace")
    last_activity = [time.time()]

    def pump():
        for line in proc.stdout:
            print(line, end="", flush=True)
            last_activity[0] = time.time()
    threading.Thread(target=pump, daemon=True).start()

    prev = incomplete_sizes()
    while proc.poll() is None:
        time.sleep(10)
        cur = incomplete_sizes()
        if cur != prev:
            last_activity[0] = time.time()
            prev = cur
        if time.time() - last_activity[0] > STALL_S:
            print(f"\n[watchdog] no progress for {STALL_S}s → restarting the download (resuming from what was received)", flush=True)
            proc.kill()
            proc.wait()
            return None
    return proc.returncode


def main():
    args = sys.argv[1:]
    n = 0
    while True:
        n += 1
        if n > 1:
            print(f"[watchdog] run #{n}", flush=True)
        rc = run_once(args)
        if rc == 0:
            print("[watchdog] all downloads complete", flush=True)
            return 0
        if rc is not None:
            print(f"[watchdog] download_models.py exit code {rc} → restarting in 10s", flush=True)
        time.sleep(10)


if __name__ == "__main__":
    sys.exit(main())
