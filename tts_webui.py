"""Unified TTS web UI — Qwen3-TTS (Base voice clone / CustomVoice) + Dia 1.6B.

- Multi-language UI (English / 한국어). Default English; switch at the top or with --lang ko.
- Only the options the selected model needs are shown.
- Reference voice: online URL / local file path / upload·record, with Whisper auto-transcription.
- Results are saved per model: outputs/webui/<model>/<time>.wav + .json (settings · speed).
- 8GB VRAM: one model on the GPU at a time, swapped automatically.

Run:  python tts_webui.py [--lang en|ko]   ->  http://127.0.0.1:8020
"""

import argparse
import glob
import json
import os
import random
import re
import time

import gradio as gr
import pandas as pd
import torch

import tts_engines as te

OUT_ROOT = os.path.join(te.HERE, "outputs", "webui")
COMPARE_DIR = os.path.join(OUT_ROOT, "_compare")
MANAGER = te.ModelManager()
SAMPLE_URL = "https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/1.flac"
# Non-Latin scripts Dia cannot speak: Greek, Cyrillic, Arabic, Hebrew, Thai, Hangul, kana, CJK
NON_LATIN = re.compile(r"[Ͱ-ϿЀ-ӿ֐-׿؀-ۿ฀-๿"
                       r"ᄀ-ᇿ぀-ヿ㐀-䶿一-鿿가-힯ｦ-ﾟ]")
GPU = dict(concurrency_id="gpu", concurrency_limit=1)  # every event that touches the GPU shares one queue
from webui_i18n import T, UI_LANGS

DEFAULT_LANG = "en"

DIA_DEFAULT_TEXT = "[S1] Welcome to the drone light show! [S2] Wow, look at that! (laughs) [S1] Enjoy the show, everyone."


def stamp():
    """Time stamp with milliseconds, so two results in the same second never share a name."""
    now = time.time()
    return time.strftime("%Y%m%d_%H%M%S", time.localtime(now)) + f"_{int(now * 1000) % 1000:03d}"


def resolve_seed(seed):
    """-1 = random: pick a real seed so the result can be reproduced from its .json."""
    seed = int(seed if seed is not None else -1)
    return seed if seed >= 0 else random.randrange(2**31)



def t(lang, key, **kw):
    s = T.get(lang, T[DEFAULT_LANG]).get(key, T[DEFAULT_LANG][key])
    return s.format(**kw) if kw else s


def model_name(lang, key):
    return t(lang, f"model.{key}")


def model_choices(lang):
    return [(model_name(lang, k), k) for k in te.ENGINES]


def ref_mode_choices(lang):
    return [(t(lang, "mode_local"), "local"), (t(lang, "mode_url"), "url"), (t(lang, "mode_upload"), "upload")]


def default_text_any(text):
    """True if text is empty or a built-in default sentence (safe to replace without losing user input)."""
    s = (text or "").strip()
    return not s or s == DIA_DEFAULT_TEXT or s in {T[l]["default_text"] for l in T}


# ---------------------------------------------------------------- handlers
def vram_status(lang) -> str:
    cur = next((model_name(lang, k) for k, e in te.ENGINES.items() if e is MANAGER.current), None)
    if cur is None:
        cur = MANAGER.current.label if MANAGER.current else t(lang, "none")
    free, total = torch.cuda.mem_get_info()
    return t(lang, "vram", cur=cur, free=free / 2**30, total=total / 2**30)


def resolve_ref(lang, mode, url, local_path, uploaded):
    if mode == "url":
        u = (url or "").strip()
        if not u:
            return None
        if not u.startswith(("http://", "https://")):
            raise gr.Error(t(lang, "err_url"))
        return te.fetch_url(u)
    if mode == "local":
        p = (local_path or "").strip().strip('"').strip("'")
        if not p:
            return None
        if not os.path.isfile(p):
            raise gr.Error(t(lang, "err_nofile", p=p))
        return p
    return uploaded or None


def on_model_change(key, lang, cur_text):
    eng = te.ENGINES[key]
    is_base, is_custom, is_dia = key == "qwen3_base_clone", key == "qwen3_customvoice", key == "dia_1.6b"
    return (
        gr.update(value=f"ℹ️ {t(lang, 'help.' + key)}"),
        gr.update(visible=not is_custom),
        gr.update(value=t(lang, "ref_required" if is_base else "ref_optional")),
        gr.update(visible=is_base),          # x-vector checkbox
        gr.update(visible=is_custom),        # speaker / instruction group
        gr.update(visible=is_dia),           # Dia options
        gr.update(visible=not is_dia),       # sentence batching
        gr.update(choices=eng.languages, value="English" if is_dia else "Auto", interactive=not is_dia),
        # only swap the sample sentence; never overwrite what the user typed
        gr.update(value=DIA_DEFAULT_TEXT if is_dia else t(lang, "default_text")) if default_text_any(cur_text)
        else gr.update(),
    )


def on_ref_mode(m):
    return gr.update(visible=m == "url"), gr.update(visible=m == "local"), gr.update(visible=m == "upload")


def do_transcribe(lang, mode, url, local_path, uploaded):
    ref = resolve_ref(lang, mode, url, local_path, uploaded)
    if not ref:
        raise gr.Error(t(lang, "err_noref"))
    s = time.time()
    res = MANAGER.transcribe(ref)
    gr.Info(t(lang, "asr_done", s=time.time() - s))
    return res["text"], res.get("chunks", []), os.path.abspath(ref), vram_status(lang)


def do_generate(lang, key, mode, url, local_path, uploaded, ref_text, chunks, ref_src, xvec, speaker, instruct,
                text, language, batch_split, cfg, temp, top_p, seed):
    if not (text or "").strip():
        raise gr.Error(t(lang, "err_notext"))
    eng = te.ENGINES[key]
    ref = None if key == "qwen3_customvoice" else resolve_ref(lang, mode, url, local_path, uploaded)
    if key == "qwen3_base_clone" and not ref:
        raise gr.Error(t(lang, "err_base_ref"))
    # The transcript came from Whisper for another file (reference was changed afterwards): transcribe the new one
    if ref and ref_src and os.path.abspath(ref) != ref_src:
        tr = MANAGER.transcribe(ref)
        ref_text, chunks, ref_src = tr["text"], tr.get("chunks", []), os.path.abspath(ref)
        gr.Info(t(lang, "ref_retranscribed"))
    is_dia = key == "dia_1.6b"
    if is_dia and NON_LATIN.search(text):
        raise gr.Error(t(lang, "err_dia_english"))
    if is_dia and ref and not (ref_text or "").strip():
        raise gr.Error(t(lang, "err_dia_reftext"))
    # Whisper chunks are used (to trim Dia references) only if the transcript was not edited by hand
    use_chunks = chunks if chunks and te.chunks_text(chunks) == (ref_text or "").strip() else None
    used_seed = resolve_seed(seed) if is_dia else None

    eng = MANAGER.get(eng)
    try:
        res = eng.synth(text=text, language=language, ref_audio=ref, ref_text=ref_text, ref_chunks=use_chunks,
                        xvec_only=xvec, speaker=speaker, instruct=instruct, batch_split=batch_split,
                        guidance_scale=cfg, temperature=temp, top_p=top_p, seed=used_seed)
    except ValueError as e:
        raise gr.Error(str(e))
    path = te.save_output(res, eng, OUT_ROOT, stamp(), {
        "text": text, "language": language, "reference": ref, "reference_text": ref_text,
        "speaker": speaker if key == "qwen3_customvoice" else None, "seed": used_seed})
    info = (t(lang, "info", model=model_name(lang, key), dur=res.duration, gen=res.gen_seconds, rtf=res.rtf)
            + (f"seed: {used_seed}\n" if is_dia else "")
            + "".join(f"{k}: {v}\n" for k, v in res.info.items() if k != "text_sent")
            + t(lang, "saved", path=path))
    return (res.sr, res.wav), info, vram_status(lang), ref_text, chunks, ref_src


def do_compare(lang, keys, mode, url, local_path, uploaded, text, language, speaker, seed):
    """Run several models in turn on the same text/reference (one model on the GPU at a time)."""
    if not keys:
        raise gr.Error(t(lang, "err_nomodels"))
    if not (text or "").strip():
        raise gr.Error(t(lang, "err_notext"))
    keys = [k for k in te.ENGINES if k in keys]  # stable order
    ref = resolve_ref(lang, mode, url, local_path, uploaded)
    ref_tr = MANAGER.transcribe(ref) if ref else None
    run_id = stamp()
    audios, rows = [], []
    for key in keys:
        name = model_name(lang, key)
        eng = te.ENGINES[key]
        if key == "qwen3_base_clone" and not ref:
            rows.append([name, t(lang, "skip_ref"), "", "", ""]); audios.append(None); continue
        is_dia = key == "dia_1.6b"
        if is_dia and NON_LATIN.search(text):
            rows.append([name, t(lang, "skip_dia"), "", "", ""]); audios.append(None); continue
        eng = MANAGER.get(eng)
        lng = "English" if is_dia else language
        use_ref = None if key == "qwen3_customvoice" else ref
        used_seed = resolve_seed(seed) if is_dia else None
        res = eng.synth(text=text, language=lng, ref_audio=use_ref,
                        ref_text=ref_tr["text"] if (use_ref and ref_tr) else None,
                        ref_chunks=ref_tr.get("chunks") if (use_ref and ref_tr) else None,
                        speaker=speaker, seed=used_seed)
        te.save_output(res, eng, COMPARE_DIR, f"{run_id}_{key}", {
            "text": text, "language": lng, "reference": use_ref,
            "speaker": speaker if key == "qwen3_customvoice" else None, "seed": used_seed})
        audios.append((res.sr, res.wav))
        rows.append([name, t(lang, "done"), f"{res.duration:.1f}s", f"{res.gen_seconds:.1f}s", f"{res.rtf:.2f}"])
    audios += [None] * (len(te.ENGINES) - len(audios))
    outs = [gr.update(value=a, label=f"{i + 1}. {model_name(lang, keys[i])}" if i < len(keys) else "-",
                      visible=i < len(keys))
            for i, a in enumerate(audios)]
    table = pd.DataFrame(rows, columns=t(lang, "cmp_headers"))
    return (*outs, table, vram_status(lang))


def result_folders(lang):
    """(display name, folder path): web UI / compare / test_samples batch results, per model."""
    groups = [("grp_webui", OUT_ROOT), ("grp_compare", COMPARE_DIR),
              ("grp_batch", os.path.join(te.HERE, "outputs", "test_samples"))]
    out = []
    for gkey, root in groups:
        for key in te.ENGINES:
            d = os.path.join(root, key)
            n = len(glob.glob(os.path.join(d, "*.wav")))
            out.append((f"[{t(lang, gkey)}] {model_name(lang, key)}  ({t(lang, 'count', n=n)})", d))
    return out


def list_results(d):
    files = sorted(glob.glob(os.path.join(d or "", "*.wav")), key=os.path.getmtime, reverse=True)
    names = [os.path.basename(f) for f in files]
    return gr.update(choices=names, value=names[0] if names else None), d


def show_result(d, name):
    if not d or not name:
        return None, ""
    wav = os.path.join(d, name)
    meta = os.path.splitext(wav)[0] + ".json"
    info = ""
    if os.path.exists(meta):
        with open(meta, encoding="utf-8") as f:
            info = json.dumps(json.load(f), ensure_ascii=False, indent=2)
    return wav, info


# ---------------------------------------------------------------- UI
CSS = """
/* Gradio's own Settings button: out of the footer, into the top-right corner of the page */
.gradio-container { position: relative; }
footer button.settings { position: absolute; top: 14px; right: 16px; z-index: 50; }
footer .record + .divider { display: none; }   /* the dot that separated Settings in the footer */
#app-title { padding-right: 110px; }           /* keep the title clear of the Settings button */
/* Interface language: bottom-right corner, just above the footer */
#ui-lang-row > .form { background: transparent; border: none; box-shadow: none; }
#ui-lang { flex: 0 0 220px !important; max-width: 220px; margin-left: auto !important; margin-right: 0 !important; }
"""


def build_ui(lang0=DEFAULT_LANG):
    with gr.Blocks(title="VoiceModel TTS") as demo:
        title = gr.Markdown(t(lang0, "title"), elem_id="app-title")
        # created first (every tab reads it), drawn at the bottom-right of the page
        ui_lang = gr.Dropdown(UI_LANGS, value=lang0, label=t(lang0, "ui_lang"), min_width=180,
                              elem_id="ui-lang", render=False)
        status = gr.Markdown(vram_status(lang0))
        with gr.Tab(t(lang0, "tab_synth")) as tab1:
            synth_tab(lang0, ui_lang, status)
        with gr.Tab(t(lang0, "tab_compare")) as tab2:
            compare_tab(lang0, ui_lang, status)
        with gr.Tab(t(lang0, "tab_library")) as tab3:
            library_tab(lang0, ui_lang)
        with gr.Row(elem_id="ui-lang-row"):
            ui_lang.render()

        ui_lang.change(lambda l: (gr.update(value=t(l, "title")), gr.update(label=t(l, "ui_lang")), vram_status(l),
                                  gr.update(label=t(l, "tab_synth")), gr.update(label=t(l, "tab_compare")),
                                  gr.update(label=t(l, "tab_library"))),
                       ui_lang, [title, ui_lang, status, tab1, tab2, tab3])
    return demo


def synth_tab(lang0, ui_lang, status):
    keys = list(te.ENGINES)
    with gr.Row():
        model = gr.Dropdown(model_choices(lang0), value=keys[0], label=t(lang0, "model"), scale=3)
        unload_btn = gr.Button(t(lang0, "unload"), scale=1)
    help_md = gr.Markdown(f"ℹ️ {t(lang0, 'help.' + keys[0])}")

    with gr.Row():
        # left: voice (reference / speaker)
        with gr.Column():
            with gr.Group(visible=True) as ref_group:
                ref_label = gr.Markdown(t(lang0, "ref_required"))
                ref_mode = gr.Radio(ref_mode_choices(lang0), value="local", label=t(lang0, "ref_mode"))
                local_path = gr.Textbox(label=t(lang0, "local_path"),
                                        placeholder=r"D:\Workspace\AI_Works\VoiceModel\test_samples\m2.wav")
                url = gr.Textbox(label=t(lang0, "url"), value=SAMPLE_URL, visible=False)
                uploaded = gr.Audio(label=t(lang0, "upload"), sources=["upload", "microphone"],
                                    type="filepath", visible=False)
                with gr.Row():
                    ref_text = gr.Textbox(label=t(lang0, "ref_text"), lines=3, scale=4,
                                          placeholder=t(lang0, "ref_text_ph"))
                asr_btn = gr.Button(t(lang0, "asr_btn"))
                with gr.Column(visible=True) as xvec_box:  # a Checkbox inside a Group won't hide directly
                    xvec = gr.Checkbox(label=t(lang0, "xvec"), value=False)
            with gr.Group(visible=False) as custom_group:
                speaker = gr.Dropdown(te.QwenCustom.speakers, value="Sohee", label=t(lang0, "speaker"))
                instruct = gr.Textbox(label=t(lang0, "instruct"), placeholder=t(lang0, "instruct_ph"))
        # right: text & generation
        with gr.Column():
            text = gr.Textbox(label=t(lang0, "text"), lines=5, value=t(lang0, "default_text"))
            language = gr.Dropdown(te.QWEN_LANGS, value="Auto", label=t(lang0, "language"))
            batch_split = gr.Checkbox(value=True, label=t(lang0, "batch_split"))
            with gr.Accordion(t(lang0, "dia_opts"), open=False, visible=False) as dia_opts:
                cfg = gr.Slider(1.0, 5.0, value=3.0, step=0.1, label=t(lang0, "cfg"))
                temp = gr.Slider(0.5, 2.0, value=1.8, step=0.05, label=t(lang0, "temp"))
                top_p = gr.Slider(0.5, 1.0, value=0.90, step=0.01, label="Top-p")
                seed = gr.Number(value=42, precision=0, label=t(lang0, "seed_dia"))
            gen_btn = gr.Button(t(lang0, "gen_btn"), variant="primary")
            audio_out = gr.Audio(label=t(lang0, "result"), type="numpy")
            info = gr.Textbox(label=t(lang0, "info_box"), lines=7)
    chunks = gr.State([])
    ref_src = gr.State("")  # the reference file the Whisper transcript belongs to

    model.change(on_model_change, [model, ui_lang, text],
                 [help_md, ref_group, ref_label, xvec_box, custom_group, dia_opts, batch_split, language, text])
    ref_mode.change(on_ref_mode, ref_mode, [url, local_path, uploaded])
    asr_btn.click(do_transcribe, [ui_lang, ref_mode, url, local_path, uploaded], [ref_text, chunks, ref_src, status],
                  **GPU)
    ref_text.input(lambda: [], None, chunks)  # editing by hand invalidates the Whisper chunks
    gen_btn.click(do_generate,
                  [ui_lang, model, ref_mode, url, local_path, uploaded, ref_text, chunks, ref_src, xvec, speaker,
                   instruct, text, language, batch_split, cfg, temp, top_p, seed],
                  [audio_out, info, status, ref_text, chunks, ref_src], **GPU)

    def unload(lang):
        if MANAGER.current:
            MANAGER.current.unload()
            MANAGER.current = None
        return vram_status(lang)
    unload_btn.click(unload, ui_lang, status, **GPU)  # waits for a running generation instead of pulling the model

    def relabel(l, key, cur_text):
        return (
            gr.update(choices=model_choices(l), label=t(l, "model")), gr.update(value=t(l, "unload")),
            gr.update(value=f"ℹ️ {t(l, 'help.' + key)}"),
            gr.update(value=t(l, "ref_required" if key == "qwen3_base_clone" else "ref_optional")),
            gr.update(choices=ref_mode_choices(l), label=t(l, "ref_mode")),
            gr.update(label=t(l, "local_path")), gr.update(label=t(l, "url")), gr.update(label=t(l, "upload")),
            gr.update(label=t(l, "ref_text"), placeholder=t(l, "ref_text_ph")), gr.update(value=t(l, "asr_btn")),
            gr.update(label=t(l, "xvec")), gr.update(label=t(l, "speaker")),
            gr.update(label=t(l, "instruct"), placeholder=t(l, "instruct_ph")),
            gr.update(label=t(l, "text"), **({"value": t(l, "default_text")} if default_text_any(cur_text) else {})),
            gr.update(label=t(l, "language")), gr.update(label=t(l, "batch_split")),
            gr.update(label=t(l, "dia_opts")), gr.update(label=t(l, "cfg")), gr.update(label=t(l, "temp")),
            gr.update(label=t(l, "seed_dia")), gr.update(value=t(l, "gen_btn")),
            gr.update(label=t(l, "result")), gr.update(label=t(l, "info_box")),
        )
    ui_lang.change(relabel, [ui_lang, model, text],
                   [model, unload_btn, help_md, ref_label, ref_mode, local_path, url, uploaded, ref_text, asr_btn,
                    xvec, speaker, instruct, text, language, batch_split, dia_opts, cfg, temp, seed, gen_btn,
                    audio_out, info])


def compare_tab(lang0, ui_lang, status):
    keys = list(te.ENGINES)
    intro = gr.Markdown(t(lang0, "cmp_intro"))
    with gr.Row():
        with gr.Column():
            models = gr.CheckboxGroup(model_choices(lang0), value=keys, label=t(lang0, "cmp_models"))
            mode = gr.Radio(ref_mode_choices(lang0), value="local", label=t(lang0, "ref_mode"))
            local_path = gr.Textbox(label=t(lang0, "local_path"), value=os.path.join(te.HERE, "test_samples", "m2.wav"))
            url = gr.Textbox(label=t(lang0, "url"), value=SAMPLE_URL, visible=False)
            uploaded = gr.Audio(label=t(lang0, "upload"), sources=["upload", "microphone"], type="filepath",
                                visible=False)
            mode.change(on_ref_mode, mode, [url, local_path, uploaded])
        with gr.Column():
            text = gr.Textbox(label=t(lang0, "cmp_text"), lines=4,
                              value="Hello and welcome to tonight's drone light show. Please sit back and enjoy the performance.")
            with gr.Row():
                language = gr.Dropdown(te.QWEN_LANGS, value="Auto", label=t(lang0, "cmp_lang"))
                speaker = gr.Dropdown(te.QwenCustom.speakers, value="Ryan", label=t(lang0, "cmp_speaker"))
                seed = gr.Number(value=42, precision=0, label=t(lang0, "cmp_seed"))
            btn = gr.Button(t(lang0, "cmp_btn"), variant="primary")
    players = [gr.Audio(label=f"{i + 1}. {model_name(lang0, k)}", type="numpy", interactive=False)
               for i, k in enumerate(keys)]
    table = gr.Dataframe(headers=t(lang0, "cmp_headers"), interactive=False)
    btn.click(do_compare, [ui_lang, models, mode, url, local_path, uploaded, text, language, speaker, seed],
              [*players, table, status], **GPU)

    def relabel(l, df):
        df = df if isinstance(df, pd.DataFrame) else pd.DataFrame(df)
        if df.shape[1] == 5:
            df = df.set_axis(t(l, "cmp_headers"), axis=1)
        return (gr.update(value=t(l, "cmp_intro")),
                gr.update(choices=model_choices(l), label=t(l, "cmp_models")),
                gr.update(choices=ref_mode_choices(l), label=t(l, "ref_mode")),
                gr.update(label=t(l, "local_path")), gr.update(label=t(l, "url")), gr.update(label=t(l, "upload")),
                gr.update(label=t(l, "cmp_text")), gr.update(label=t(l, "cmp_lang")),
                gr.update(label=t(l, "cmp_speaker")), gr.update(label=t(l, "cmp_seed")),
                gr.update(value=t(l, "cmp_btn")), df)
    ui_lang.change(relabel, [ui_lang, table], [intro, models, mode, local_path, url, uploaded, text, language, speaker, seed,
                                      btn, table])


def library_tab(lang0, ui_lang):
    intro = gr.Markdown(t(lang0, "lib_intro"))
    choices = result_folders(lang0)
    with gr.Row():
        folder = gr.Dropdown(choices, value=choices[0][1], label=t(lang0, "folder"), scale=3)
        refresh = gr.Button(t(lang0, "refresh"), scale=1)
    first, _ = list_results(choices[0][1])
    files = gr.Dropdown(first["choices"], value=first["value"], label=t(lang0, "files"))
    path_md = gr.Textbox(label=t(lang0, "folder_path"), value=choices[0][1], interactive=False)
    wav0, meta0 = show_result(choices[0][1], first["value"])
    player = gr.Audio(value=wav0, label=t(lang0, "play"), type="filepath", interactive=False)
    meta = gr.Code(value=meta0, label=t(lang0, "meta"), language="json")

    def do_refresh(l, cur):
        return gr.update(choices=result_folders(l), value=cur)
    refresh.click(do_refresh, [ui_lang, folder], folder).then(list_results, folder, [files, path_md])
    folder.change(list_results, folder, [files, path_md])
    files.change(show_result, [folder, files], [player, meta])

    def relabel(l, cur):
        return (gr.update(value=t(l, "lib_intro")),
                gr.update(choices=result_folders(l), value=cur, label=t(l, "folder")),
                gr.update(value=t(l, "refresh")), gr.update(label=t(l, "files")),
                gr.update(label=t(l, "folder_path")), gr.update(label=t(l, "play")), gr.update(label=t(l, "meta")))
    ui_lang.change(relabel, [ui_lang, folder], [intro, folder, refresh, files, path_md, player, meta])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ip", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8020)
    p.add_argument("--lang", default=DEFAULT_LANG, choices=[c for _, c in UI_LANGS], help="default UI language")
    a = p.parse_args()
    demo = build_ui(a.lang)
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_name=a.ip, server_port=a.port, show_error=True, css=CSS)


if __name__ == "__main__":
    main()
