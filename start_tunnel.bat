@echo off
cd /d D:\crypto-lab
:loop
D:\crypto-lab\tools\cloudflared.exe tunnel --no-autoupdate --url http://127.0.0.1:8000 --logfile D:\crypto-lab\data\tunnel.log
timeout /t 5 /nobreak > nul
goto loop
