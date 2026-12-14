@echo off
cd /d D:\crypto-lab
:loop
if exist "D:\crypto-lab\data\server.log" (
  for %%A in ("D:\crypto-lab\data\server.log") do if %%~zA GTR 5242880 (
    move /y "D:\crypto-lab\data\server.log" "D:\crypto-lab\data\server.log.old" >nul 2>&1
  )
)
echo [%date% %time%] Starting CryptoLab server... >> D:\crypto-lab\data\server.log
"D:\crypto-lab\.venv\Scripts\uvicorn.exe" backend.main:app --host 127.0.0.1 --port 8000 >> D:\crypto-lab\data\server.log 2>&1
echo [%date% %time%] Server exited, restarting in 5s... >> D:\crypto-lab\data\server.log
timeout /t 5 /nobreak >nul
goto loop
