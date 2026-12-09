@echo off
rem Unified TTS web UI (Qwen3 Base clone / Qwen3 CustomVoice / Dia 1.6B)  ->  http://127.0.0.1:8020
chcp 65001 >nul
call C:\Users\zla\anaconda3\Scripts\activate.bat qwen3-tts
set PYTHONIOENCODING=utf-8
rem clean conda-forge ffmpeg (Gradio needs it for non-WAV uploads)
set PATH=C:\Users\zla\anaconda3\envs\ffmpeg-cf\Library\bin;%PATH%
python -u "%~dp0tts_webui.py" --port 8020
pause
