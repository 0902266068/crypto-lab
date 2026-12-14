@echo off
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { ($_.Name -like 'cmd*' -and $_.CommandLine -like '*watchdog.bat*') -or ($_.Name -like 'python*' -and $_.CommandLine -like '*backend.main:app*') } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
echo CryptoLab server and watchdog stopped.
pause
