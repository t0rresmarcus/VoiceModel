@echo off
rem Qwen3-TTS CustomVoice web UI  ->  http://127.0.0.1:8010
chcp 65001 >nul
call C:\Users\zla\anaconda3\Scripts\activate.bat qwen3-tts
set PYTHONIOENCODING=utf-8
set PATH=C:\Users\zla\anaconda3\envs\ffmpeg-cf\Library\bin;%PATH%
qwen-tts-demo Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --ip 127.0.0.1 --port 8010 --no-flash-attn --concurrency 1
pause
