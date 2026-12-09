@echo off
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*backend.main:app*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"
echo CryptoLab server stopped.
pause
