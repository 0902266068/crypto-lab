@echo off
chcp 65001 >nul
echo ========================================================================
echo   Crypto-Lab RTX 3080 Auto-QLoRA Environment Installer (Python 3.12)
echo   Isolated venv: D:\crypto-lab\.lora_venv  (Zero impact on live server)
echo ========================================================================
cd /d D:\crypto-lab

where uv >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] uv not found. Please install uv or Python 3.12 first.
    pause
    exit /b 1
)

set UV_CACHE_DIR=D:\crypto-lab\data\uv_cache
echo [1/3] Creating isolated Python 3.12 venv at D:\crypto-lab\.lora_venv ...
if exist .lora_venv rmdir /s /q .lora_venv
uv venv .lora_venv --python 3.12
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Failed to create .lora_venv
    pause
    exit /b 1
)

echo [2/3] Installing PyTorch CUDA 12.6 (RTX 3080 Ampere) ...
uv pip install --python D:\crypto-lab\.lora_venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu126
if %ERRORLEVEL% NEQ 0 (
    echo [WARN] cu126 failed, retrying cu124 ...
    uv pip install --python D:\crypto-lab\.lora_venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu124
)

echo [3/3] Installing QLoRA stack (transformers, peft, bitsandbytes, accelerate, datasets, safetensors, httpx) ...
uv pip install --python D:\crypto-lab\.lora_venv\Scripts\python.exe transformers peft bitsandbytes accelerate datasets safetensors sentencepiece protobuf httpx
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Failed to install QLoRA packages.
    pause
    exit /b 1
)

echo [VERIFY] Testing RTX 3080 CUDA + QLoRA imports ...
D:\crypto-lab\.lora_venv\Scripts\python.exe -c "import torch, transformers, peft, bitsandbytes, accelerate, datasets, safetensors; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE', '| torch:', torch.__version__, '| peft:', peft.__version__, '| bnb:', bitsandbytes.__version__)"
echo ========================================================================
echo   Done! Once training samples reach 1,000, RTX 3080 QLoRA runs automatically.
echo ========================================================================
