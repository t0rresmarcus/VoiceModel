@echo off
rem Voice clone web UI (online URL / local path / upload)  ->  http://127.0.0.1:8012
chcp 65001 >nul
call C:\Users\zla\anaconda3\Scripts\activate.bat qwen3-tts
set PYTHONIOENCODING=utf-8
rem clean conda-forge ffmpeg (needed by Gradio for non-WAV uploads: ogg/mp3/flac/m4a)
set PATH=C:\Users\zla\anaconda3\envs\ffmpeg-cf\Library\bin;%PATH%
python -u "%~dp0clone_webui.py" --port 8012
pause
