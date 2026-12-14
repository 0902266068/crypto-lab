@echo off
echo ============================================================
echo  RTX 3080 Anti-Spike Power Cap (370W -> 250W)
echo  Please RIGHT-CLICK this file -> Run as Administrator
echo ============================================================
nvidia-smi -pl 250
echo.
nvidia-smi --query-gpu=name,power.draw,power.limit,temperature.gpu --format=csv
pause
