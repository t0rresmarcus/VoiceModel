"""Engines that let several TTS models be used the same way.

- Qwen3-TTS Base        : voice cloning from a reference (10 languages)
- Qwen3-TTS CustomVoice : 9 preset speakers + style instructions
- Dia 1.6B              : English only, [S1]/[S2] dialogue, non-verbal cues like (laughs), reference cloning
- Whisper (helper)      : transcribes references → automatic transcripts for better cloning

With 8GB VRAM, ModelManager keeps only one model on the GPU at a time.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass, field

import numpy as np
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REF_CACHE = os.path.join(HERE, "ref_cache")            # references downloaded from URLs
TRANSCRIPT_CACHE = os.path.join(REF_CACHE, "transcripts")  # cache of Whisper transcriptions
DEVICE = "cuda:0"

QWEN_LANGS = ["Auto", "Korean", "English", "Chinese", "Japanese", "German",
              "French", "Russian", "Portuguese", "Spanish", "Italian"]


# ── common utilities ──────────────────────────────────────────────────────
def local_path(repo: str) -> str:
    """Return the local snapshot path if the model is already downloaded → no network at load time (unstable connection)."""
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(repo, local_files_only=True)
    except Exception:
        return repo


def free_gpu() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def fetch_url(url: str, tries: int = 8) -> str:
    """Download a reference from a URL into ref_cache/ with retries and return the local path."""
    os.makedirs(REF_CACHE, exist_ok=True)
    ext = os.path.splitext(url.split("?")[0])[1] or ".wav"
    path = os.path.join(REF_CACHE, hashlib.sha1(url.encode()).hexdigest()[:16] + ext)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    last = None
    for i in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "voicemodel-webui"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
            with open(path, "wb") as f:
                f.write(data)
            return path
        except Exception as e:  # unstable network
            last = e
            time.sleep(min(2 ** i, 20))
    raise RuntimeError(f"Failed to download the reference URL ({tries} tries): {last}")


def load_audio(path: str, sr: int | None = None) -> tuple[np.ndarray, int]:
    """wav/ogg/mp3/flac → mono float32. Resampled when sr is given."""
    wav, file_sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr and sr != file_sr:
        import librosa
        wav = librosa.resample(wav, orig_sr=file_sr, target_sr=sr)
        file_sr = sr
    return wav.astype(np.float32), file_sr


def split_sentences(text: str, min_len: int = 12) -> list[str]:
    """Split on sentence punctuation. Pieces that are too short are joined to the previous sentence."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?。！？…])\s+|\n+", text) if p.strip()]
    out: list[str] = []
    for p in parts:
        if out and len(p) < min_len:
            out[-1] += " " + p
        else:
            out.append(p)
    return out or [text.strip()]


def join_with_gap(pieces: list[np.ndarray], sr: int, gap_s: float = 0.15) -> np.ndarray:
    if len(pieces) == 1:
        return pieces[0]
    gap = np.zeros(int(sr * gap_s), dtype=np.float32)
    return np.concatenate([x for p in pieces for x in (p, gap)][:-1])


@dataclass
class Result:
    wav: np.ndarray
    sr: int
    gen_seconds: float
    info: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return len(self.wav) / self.sr

    @property
    def rtf(self) -> float:
        return self.gen_seconds / max(self.duration, 1e-6)


# ── engines ─────────────────────────────────────────────────────────
class Engine:
    key = ""          # also used as the output folder name
    label = ""
    model_id = ""
    needs_ref = False
    languages: list[str] = []

    def load(self):
        raise NotImplementedError

    def unload(self):
        for attr in ("model", "processor", "pipe"):
            if hasattr(self, attr):
                delattr(self, attr)
        free_gpu()


def _enable_fast(model):
    """Run the code predictor's 15-token generation as a CUDA Graph (fast_qwen.py). Falls back to the original on failure."""
    try:
        import fast_qwen
        if fast_qwen.enable(model) is not None:
            print("[speed-up] Qwen3 code predictor using CUDA Graph", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[speed-up] not used: {e}", flush=True)


class QwenBase(Engine):
    key = "qwen3_base_clone"
    label = "Qwen3-TTS 1.7B Base · Voice cloning"
    model_id = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    needs_ref = True
    languages = QWEN_LANGS
    MAX_BATCH = 8

    def load(self):
        from qwen_tts import Qwen3TTSModel
        self.model = Qwen3TTSModel.from_pretrained(local_path(self.model_id), device_map=DEVICE, dtype=torch.bfloat16)
        _enable_fast(self.model)
        self._prompts: dict = {}

    def synth(self, text, language="Auto", ref_audio=None, ref_text=None, xvec_only=False,
              batch_split=True, **_) -> Result:
        if not ref_audio:
            raise ValueError("Qwen3 Base needs a reference voice.")
        ref_text = (ref_text or "").strip() or None
        xvec = bool(xvec_only) or ref_text is None
        key = (os.path.abspath(ref_audio), os.path.getmtime(ref_audio), ref_text, xvec)
        t0 = time.time()
        prompt = self._prompts.get(key)
        if prompt is None:
            prompt = self.model.create_voice_clone_prompt(ref_audio=ref_audio, ref_text=ref_text, x_vector_only_mode=xvec)
            self._prompts[key] = prompt
        sents = split_sentences(text) if batch_split else [text.strip()]
        pieces, sr = [], 24000
        for i in range(0, len(sents), self.MAX_BATCH):  # sentence batching → about 3-4x faster
            chunk = sents[i:i + self.MAX_BATCH]
            n = len(chunk)
            wavs, sr = self.model.generate_voice_clone(
                text=chunk if n > 1 else chunk[0], language=[language] * n if n > 1 else language,
                voice_clone_prompt=prompt * n if n > 1 else prompt)
            pieces += [np.asarray(w, dtype=np.float32) for w in wavs]
        return Result(join_with_gap(pieces, sr), sr, time.time() - t0,
                      {"mode": "x-vector (timbre only)" if xvec else "ICL (transcript + timbre)", "sentences": len(sents)})


class QwenCustom(Engine):
    key = "qwen3_customvoice"
    label = "Qwen3-TTS 1.7B CustomVoice · Preset speakers"
    model_id = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    languages = QWEN_LANGS
    speakers = ["Sohee", "Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ryan", "Aiden", "Ono_Anna"]
    MAX_BATCH = 8

    def load(self):
        from qwen_tts import Qwen3TTSModel
        self.model = Qwen3TTSModel.from_pretrained(local_path(self.model_id), device_map=DEVICE, dtype=torch.bfloat16)
        _enable_fast(self.model)

    def synth(self, text, language="Auto", speaker="Sohee", instruct="", batch_split=True, **_) -> Result:
        t0 = time.time()
        sents = split_sentences(text) if batch_split else [text.strip()]
        pieces, sr = [], 24000
        for i in range(0, len(sents), self.MAX_BATCH):
            chunk = sents[i:i + self.MAX_BATCH]
            n = len(chunk)
            kw = dict(text=chunk if n > 1 else chunk[0], language=[language] * n if n > 1 else language,
                      speaker=[speaker] * n if n > 1 else speaker)
            if instruct and instruct.strip():
                kw["instruct"] = [instruct] * n if n > 1 else instruct
            wavs, sr = self.model.generate_custom_voice(**kw)
            pieces += [np.asarray(w, dtype=np.float32) for w in wavs]
        return Result(join_with_gap(pieces, sr), sr, time.time() - t0,
                      {"speaker": speaker, "instruct": instruct, "sentences": len(sents)})


class Dia(Engine):
    key = "dia_1.6b"
    label = "Dia 1.6B · English dialogue (cloning optional)"
    model_id = "nari-labs/Dia-1.6B-0626"
    languages = ["English"]
    SR = 44100
    TOKENS_PER_SEC = 86       # Dia: 86 tokens ≈ 1 second
    MAX_PROMPT_S = 10.0       # Dia recommends 5-10 s of reference audio

    def load(self):
        from transformers import AutoProcessor, DiaForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(local_path(self.model_id))
        self.processor.audio_tokenizer.to(DEVICE)
        self.model = DiaForConditionalGeneration.from_pretrained(local_path(self.model_id), torch_dtype=torch.bfloat16).to(DEVICE)
        try:  # decoder token step as CUDA Graph + sync-free generation loop (fast_dia.py, same result rules)
            import fast_dia
            if fast_dia.enable(self.model) is not None:
                print("[speed-up] Dia using CUDA Graph generation loop", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[speed-up] Dia not used: {e}", flush=True)

    @staticmethod
    def _tag(text: str) -> str:
        text = text.strip()
        return text if text.startswith("[S") else f"[S1] {text}"

    def synth(self, text, ref_audio=None, ref_text=None, ref_chunks=None, guidance_scale=3.0,
              temperature=1.8, top_p=0.90, top_k=45, seed=None, **_) -> Result:
        t0 = time.time()
        if seed is not None and seed >= 0:
            torch.manual_seed(int(seed))
        body = self._tag(text)
        audio = None
        used_prompt = ""
        if ref_audio:
            if not (ref_text or "").strip():
                raise ValueError("Cloning a voice with Dia needs the reference transcript (use Whisper transcription).")
            wav, _ = load_audio(ref_audio, self.SR)
            used_prompt = ref_text.strip()
            # long references are cut at about 10 s using Whisper word timestamps (transcript cut at the same point)
            if ref_chunks and len(wav) / self.SR > self.MAX_PROMPT_S + 0.5:
                cut = trim_words(ref_chunks, self.MAX_PROMPT_S)
                if cut:
                    end, used_prompt = cut
                    wav = wav[: int(min(end + 0.15, len(wav) / self.SR) * self.SR)]
            audio = wav
            full = f"{self._tag(used_prompt)} {body}"
        else:
            full = body
        inputs = self.processor(text=[full], audio=[audio] if audio is not None else None,
                                padding=True, return_tensors="pt").to(DEVICE)
        prompt_len = self.processor.get_audio_prompt_len(inputs["decoder_attention_mask"]) if audio is not None else None
        words = len(re.findall(r"\w+", body))
        est_s = max(5.0, words * 0.7 + 4.0)  # generous so slow speakers are not cut off (stops at EOS when done)
        used = inputs["decoder_attention_mask"].shape[1]
        max_new = int(min(est_s * self.TOKENS_PER_SEC, 3072 - used - 16))
        out = self.model.generate(**inputs, max_new_tokens=max_new, guidance_scale=guidance_scale,
                                  temperature=temperature, top_p=top_p, top_k=top_k, do_sample=True)
        audios = self.processor.batch_decode(out, audio_prompt_len=prompt_len)
        wav = audios[0].float().numpy().astype(np.float32)
        return Result(wav, self.SR, time.time() - t0,
                      {"text_sent": full, "prompt_seconds": round(len(audio) / self.SR, 1) if audio is not None else 0,
                       "max_new_tokens": max_new, "guidance_scale": guidance_scale, "temperature": temperature})


class WhisperASR(Engine):
    key = "whisper"
    label = "Whisper large-v3-turbo (transcription)"
    model_id = "openai/whisper-large-v3-turbo"

    def load(self):
        from transformers import pipeline
        self.pipe = pipeline("automatic-speech-recognition", model=local_path(self.model_id),
                             torch_dtype=torch.float16, device=DEVICE)

    def transcribe(self, path: str) -> dict:
        """text + word-level timestamps (chunks). Word mode is used to cut references exactly at word boundaries."""
        wav, sr = load_audio(path, 16000)
        out = self.pipe({"raw": wav, "sampling_rate": sr}, return_timestamps="word",
                        generate_kwargs={"task": "transcribe"})
        chunks = [{"text": c["text"], "start": c["timestamp"][0], "end": c["timestamp"][1]}
                  for c in out.get("chunks", [])]
        text = chunks_text(chunks) if chunks else out["text"].strip()
        return {"text": text, "chunks": chunks}


def chunks_text(chunks) -> str:
    return "".join(c["text"] for c in chunks).strip()


def trim_words(words, max_s: float, min_s: float = 4.0):
    """Pick an end point before max_s: prefer a word ending in punctuation (at least min_s), else the last word.
    Returns (end time, transcript up to it) or None."""
    ok = [i for i, w in enumerate(words) if w.get("end") is not None and w["end"] <= max_s]
    if not ok:
        return None
    sent = [i for i in ok if re.search(r"[.!?]$", words[i]["text"].strip()) and words[i]["end"] >= min_s]
    clause = [i for i in ok if re.search(r"[,;:]$", words[i]["text"].strip()) and words[i]["end"] >= min_s]
    i = (sent or clause or ok)[-1]
    return words[i]["end"], chunks_text(words[: i + 1])


ENGINES: dict[str, Engine] = {e.key: e for e in (QwenBase(), QwenCustom(), Dia())}
ASR = WhisperASR()


class ModelManager:
    """Keep only one model on the GPU at a time (8GB VRAM)."""

    def __init__(self):
        self.current: Engine | None = None

    def get(self, engine: Engine) -> Engine:
        if self.current is not engine:
            if self.current is not None:
                self.current.unload()
            t = time.time()
            engine.load()
            print(f"[model load] {engine.label}: {time.time() - t:.1f}s, "
                  f"VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
            self.current = engine
        return engine

    def transcribe(self, path: str) -> dict:
        """Transcribe a reference (cached by file content hash)."""
        os.makedirs(TRANSCRIPT_CACHE, exist_ok=True)
        with open(path, "rb") as f:
            h = hashlib.sha1(f.read()).hexdigest()[:16]
        cache = os.path.join(TRANSCRIPT_CACHE, h + "_w.json")  # _w: word-timestamp version
        if os.path.exists(cache):
            with open(cache, encoding="utf-8") as f:
                return json.load(f)
        res = self.get(ASR).transcribe(path)
        res["source"] = os.path.abspath(path)
        with open(cache, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        return res


def save_output(res: Result, engine: Engine, out_root: str, name: str, meta: dict) -> str:
    """Save outputs/<root>/<model key>/<name>.wav + a .json of the same name (settings, results)."""
    d = os.path.join(out_root, engine.key)
    os.makedirs(d, exist_ok=True)
    base, n = name, 2
    while os.path.exists(os.path.join(d, name + ".wav")):  # never overwrite an earlier result
        name, n = f"{base}_{n}", n + 1
    wav_path = os.path.join(d, name + ".wav")
    sf.write(wav_path, res.wav, res.sr)
    info = {"model": engine.model_id, "engine": engine.label, "audio_seconds": round(res.duration, 2),
            "gen_seconds": round(res.gen_seconds, 2), "rtf": round(res.rtf, 2), **meta, **res.info}
    with open(os.path.join(d, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    return wav_path
