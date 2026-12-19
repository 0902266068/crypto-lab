@echo off
chcp 65001 >nul
echo ========================================================================
echo   Crypto-Lab 家用筆電 (Acer RTX 3050 4GB VRAM) 一鍵部署腳本
echo   - 本地輕量備援模型：qwen2.5:3b (1.9GB, 100%% GPU, 低溫省電)
echo   - 交易核心 / 毫秒巡檢 / 幣安實盤 / 手機遠端：100%% 滿速運行
echo   - LoRA 設定：筆電端靜音累積樣本 (LORA_AUTO_ENABLED=false)
echo ========================================================================
cd /d "%~dp0"

echo [1/4] 建立 Python 虛擬環境並安裝交易核心套件...
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
)
".venv\Scripts\python.exe" -m pip install --upgrade pip -q
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python 套件安裝失敗，請確認已安裝 Python 3.11+。
    pause
    exit /b 1
)

echo [2/4] 下載 RTX 3050 4GB 最佳輕量本地模型 qwen2.5:3b (~1.9GB)...
where ollama >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    ollama pull qwen2.5:3b
) else (
    echo [WARN] 尚未安裝 Ollama，系統仍會優先使用 FreeLLMAPI 雲端運行。
    echo        如需本地備援，請至 https://ollama.com 安裝後執行：ollama pull qwen2.5:3b
)

echo [3/4] 套用 RTX 3050 4GB 筆電專用參數至 .env ...
if not exist ".env" (
    type nul > .env
)
findstr /B /C:"BASE_OLLAMA_MODEL=" .env >nul 2>&1 || echo BASE_OLLAMA_MODEL=qwen2.5:3b>> .env
findstr /B /C:"OLLAMA_NUM_CTX=" .env >nul 2>&1 || echo OLLAMA_NUM_CTX=6144>> .env
findstr /B /C:"LORA_AUTO_ENABLED=" .env >nul 2>&1 || echo LORA_AUTO_ENABLED=false>> .env
findstr /B /C:"LORA_BASE_MODEL=" .env >nul 2>&1 || echo LORA_BASE_MODEL=Qwen/Qwen2.5-1.5B-Instruct>> .env

echo [4/4] 檢查完成！
echo.
echo ========================================================================
echo   下一步（30秒完成搬家）：
echo   1. 確認已從 3080 桌機拷貝這 4 個檔案到本資料夾：
echo      - .env (含 BINANCE_API_KEY / SECRET / FREELLMAPI_KEY / REMOTE_VIEW_PIN)
echo      - data\training_dataset.jsonl (繼承已累積的 572+ 筆潔淨樣本)
echo      - data\ai_memory.json
echo      - data\binance_cfg.json
echo   2. 把家裡的公網 IP 加進幣安 API 白名單。
echo   3. 在 Acer Care Center 開啟「電池充電限制 80%%」防 24H 插電膨脹。
echo   4. 雙擊 run_hidden.vbs 啟動 24H 全自動交易！
echo ========================================================================
pause
