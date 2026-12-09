@echo off
rem Qwen3-TTS Base official web UI (upload/mic voice clone)  ->  http://127.0.0.1:8011
chcp 65001 >nul
call C:\Users\zla\anaconda3\Scripts\activate.bat qwen3-tts
set PYTHONIOENCODING=utf-8
rem clean conda-forge ffmpeg (needed by Gradio for non-WAV uploads: ogg/mp3/flac/m4a)
set PATH=C:\Users\zla\anaconda3\envs\ffmpeg-cf\Library\bin;%PATH%
qwen-tts-demo Qwen/Qwen3-TTS-12Hz-1.7B-Base --ip 127.0.0.1 --port 8011 --no-flash-attn --concurrency 1
pause
