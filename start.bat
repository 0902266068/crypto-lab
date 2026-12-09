@echo off
cd /d D:\crypto-lab
start "" http://127.0.0.1:8000
D:\crypto-lab\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
pause
