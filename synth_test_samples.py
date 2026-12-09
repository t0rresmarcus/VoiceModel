"""Synthesize speech with Qwen3 Base (clone) and Dia from every reference in test_samples, saved per model.

Order: ① transcribe references with Whisper (cached)  ② Korean and English with Qwen3 Base  ③ English with Dia
Output: outputs/test_samples/<model key>/<sample>_<lang>.wav + .json,  outputs/test_samples/transcripts.json
Existing files are skipped, so re-running after an interruption continues where it left off.

Run:   python synth_test_samples.py                 # everything
       python synth_test_samples.py --engines dia  # only some
"""

import argparse
import glob
import json
import os
import sys

import torch

import tts_engines as te

SAMPLES_DIR = os.path.join(te.HERE, "test_samples")
OUT_ROOT = os.path.join(te.HERE, "outputs", "test_samples")
TEXTS = {
    "ko": ("Korean", "안녕하세요, 드론 라이트 쇼에 오신 것을 환영합니다. 오늘 밤하늘을 수놓을 특별한 공연을 끝까지 즐겨 주세요."),
    "en": ("English", "Hello and welcome to tonight's drone light show. Please sit back, relax, and enjoy the performance."),
}
AUDIO_EXT = (".wav", ".mp3", ".ogg", ".flac", ".m4a")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engines", nargs="*", default=["qwen3_base_clone", "dia_1.6b"])
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    samples = sorted(f for f in glob.glob(os.path.join(SAMPLES_DIR, "*")) if f.lower().endswith(AUDIO_EXT))
    print(f"{len(samples)} references: {', '.join(os.path.basename(s) for s in samples)}", flush=True)
    mgr = te.ModelManager()

    # ① transcription
    trans = {}
    for s in samples:
        r = mgr.transcribe(s)
        trans[os.path.basename(s)] = r
        print(f"  [transcribe] {os.path.basename(s)}: {r['text'][:80]}", flush=True)
    os.makedirs(OUT_ROOT, exist_ok=True)
    with open(os.path.join(OUT_ROOT, "transcripts.json"), "w", encoding="utf-8") as f:
        json.dump({k: v["text"] for k, v in trans.items()}, f, ensure_ascii=False, indent=2)

    summary = []
    for key in a.engines:
        eng = te.ENGINES[key]
        langs = ["en"] if key == "dia_1.6b" else ["ko", "en"]
        for s in samples:
            name = os.path.splitext(os.path.basename(s))[0]
            tr = trans[os.path.basename(s)]
            for lg in langs:
                out_name = f"{name}_{lg}"
                if os.path.exists(os.path.join(OUT_ROOT, eng.key, out_name + ".wav")):
                    print(f"  [skip] {eng.key}/{out_name}.wav already exists", flush=True)
                    continue
                language, text = TEXTS[lg]
                mgr.get(eng)
                torch.cuda.reset_peak_memory_stats()
                try:
                    res = eng.synth(text=text, language=language, ref_audio=s, ref_text=tr["text"],
                                    ref_chunks=tr.get("chunks"), seed=a.seed)
                except Exception as e:  # one failing sample must not stop the whole run
                    print(f"  ❌ {eng.key}/{out_name}: {type(e).__name__}: {e}", flush=True)
                    summary.append((eng.key, out_name, None))
                    continue
                peak = torch.cuda.max_memory_allocated() / 2**30
                path = te.save_output(res, eng, OUT_ROOT, out_name, {
                    "reference": s, "reference_text": tr["text"], "text": text, "language": language,
                    "seed": a.seed if key == "dia_1.6b" else None, "peak_vram_gib": round(peak, 2)})
                print(f"  ✅ {eng.key}/{out_name}.wav  {res.duration:.1f}s audio, generated in {res.gen_seconds:.1f}s "
                      f"(RTF {res.rtf:.2f}), peak VRAM {peak:.2f}GiB", flush=True)
                summary.append((eng.key, out_name, res.rtf))

    ok = [x for x in summary if x[2] is not None]
    print(f"\nDone: {len(ok)} succeeded / {len(summary)} attempted  → {OUT_ROOT}")
    for k in a.engines:
        r = [x[2] for x in ok if x[0] == k]
        if r:
            print(f"  {k}: mean RTF {sum(r) / len(r):.2f}")
    return 0 if len(ok) == len(summary) else 1


if __name__ == "__main__":
    sys.exit(main())
