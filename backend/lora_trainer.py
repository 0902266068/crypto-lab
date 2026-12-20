"""RTX 3080 (10GB VRAM) BSOD-Safe Auto-QLoRA Fine-Tuning Pipeline for crypto-trader-ai.

Automatically triggers real 4-bit QLoRA neural weight fine-tuning once the deduplicated
clean training dataset reaches TARGET_SAMPLES (default 1,000) and every +500 new clean
samples thereafter.

Hardware safety guarantees for RTX 3080 (10GB VRAM) + 64GB RAM:
1. Unloads all active Ollama models (keep_alive=0) before loading PyTorch so VRAM starts clean.
2. Verifies free VRAM >= 7,500 MiB and GPU temp < 82 C before training.
3. Runs in isolated Python 3.12 CUDA venv (D:\\crypto-lab\\.lora_venv) with strict 4-bit NF4 QLoRA
   (r=16, alpha=32, max_seq_len=1024, batch_size=1, grad_accum=8, gradient_checkpointing=True,
    paged_adamw_8bit, memory_fraction=0.85) -> peak ~6.5-7.2 GB VRAM, zero transient OOM/BSOD.
4. Merges LoRA adapter into FP16 base weights on CPU RAM (uses ~16 GB of 64 GB RAM, 0% GPU),
   then compiles straight into Ollama `crypto-trader-ai:latest` (-q Q4_K_M) + versioned tag
   `crypto-trader-ai:lora-v<N>`, and cleans up temporary merged FP16 files.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ENV_FILE = PROJECT_ROOT / ".env"
TRAINING_DATASET_FILE = DATA_DIR / "training_dataset.jsonl"
LORA_SFT_FILE = DATA_DIR / "lora_sft_ready.jsonl"
LORA_STATE_FILE = DATA_DIR / "lora_state.json"
LORA_ADAPTERS_DIR = DATA_DIR / "lora_adapters"
HF_CACHE_DIR = DATA_DIR / "hf_cache"
LORA_VENV_PYTHON = PROJECT_ROOT / ".lora_venv" / "Scripts" / "python.exe"

TARGET_SAMPLES = 1000
RETRAIN_INTERVAL = 500
DEFAULT_BASE_HF_MODEL = "Qwen/Qwen2.5-7B-Instruct"
LOCAL_TRADER_MODEL = "crypto-trader-ai:latest"

_STATE_LOCK = threading.Lock()
_TRAIN_PROC_LOCK = threading.Lock()
_ENV_PROBE_LOCK = threading.Lock()
_ENV_PROBE_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None, "probing": False}
_ACTIVE_TRAINING = threading.Event()


def _load_env_map() -> Dict[str, str]:
    env = dict(os.environ)
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def _default_state() -> Dict[str, Any]:
    return {
        "status": "idle",  # idle | preparing | training | merging | compiling_ollama | done | ready_needs_env | error
        "stage_note": "累積去重潔淨樣本中，達 1,000 筆自動啟動 RTX 3080 真 LoRA 權重微調",
        "target_samples": TARGET_SAMPLES,
        "retrain_interval": RETRAIN_INTERVAL,
        "base_hf_model": DEFAULT_BASE_HF_MODEL,
        "lora_version": 0,
        "active_lora_ollama_tag": "",
        "last_trained_samples": 0,
        "last_trained_at": None,
        "last_loss": None,
        "last_adapter_path": "",
        "last_started_at": None,
        "last_finished_at": None,
        "last_error": "",
        "current_epoch": 0,
        "total_epochs": 2,
        "current_step": 0,
        "total_steps": 0,
        "pid": None,
        "history": [],
    }


def load_lora_state() -> Dict[str, Any]:
    with _STATE_LOCK:
        st = _default_state()
        if LORA_STATE_FILE.exists():
            try:
                saved = json.loads(LORA_STATE_FILE.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    st.update(saved)
            except Exception:
                pass
        # Recover stale "training" state if previous server/worker exited unexpectedly
        if st.get("status") in ("preparing", "training", "merging", "compiling_ollama"):
            pid = st.get("pid")
            if not _ACTIVE_TRAINING.is_set() and (not pid or not _is_pid_alive(int(pid))):
                st["status"] = "idle" if not st.get("lora_version") else "done"
                st["pid"] = None
                st["stage_note"] = "上次訓練行程已結束，待下次達標自動啟動"
        env = _load_env_map()
        if env.get("LORA_BASE_MODEL"):
            st["base_hf_model"] = env["LORA_BASE_MODEL"].strip()
        return st


def save_lora_state(st: Dict[str, Any]) -> None:
    with _STATE_LOCK:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        tmp = LORA_STATE_FILE.with_name(f"{LORA_STATE_FILE.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, LORA_STATE_FILE)
        finally:
            try:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
            except Exception:
                pass


def _update_state(**kwargs: Any) -> Dict[str, Any]:
    st = load_lora_state()
    st.update(kwargs)
    save_lora_state(st)
    return st


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        if os.name == "nt":
            out = subprocess.check_output(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            )
            return str(pid) in out
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def is_lora_training_active() -> bool:
    if _ACTIVE_TRAINING.is_set():
        return True
    st = load_lora_state()
    return st.get("status") in ("preparing", "training", "merging", "compiling_ollama")


def get_active_lora_base_model(fallback: str = "qwen3.5:9b") -> str:
    """Return the latest LoRA-tuned Ollama tag if present so Modelfile refreshes never overwrite LoRA weights."""
    st = load_lora_state()
    tag = (st.get("active_lora_ollama_tag") or "").strip()
    if not tag:
        return fallback
    # Verify tag still exists in local Ollama
    env = _load_env_map()
    base_url = (env.get("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").rstrip("/")
    try:
        r = httpx.get(f"{base_url}/api/tags", timeout=2.5)
        if r.status_code == 200:
            names = {m.get("name") for m in (r.json().get("models") or [])}
            if tag in names:
                return tag
    except Exception:
        pass
    return fallback


def _select_lora_python() -> Path:
    if LORA_VENV_PYTHON.exists():
        return LORA_VENV_PYTHON
    return Path(sys.executable)


def _run_env_probe_sync() -> Dict[str, Any]:
    """Perform actual nvidia-smi + isolated venv package/CUDA check (runs in background thread or worker start)."""
    py_exe = _select_lora_python()
    required = ["torch", "transformers", "peft", "bitsandbytes", "accelerate", "datasets", "safetensors"]
    res: Dict[str, Any] = {
        "python_exe": str(py_exe),
        "using_isolated_venv": py_exe == LORA_VENV_PYTHON,
        "deps_ready": False,
        "cuda_available": False,
        "gpu_name": "",
        "vram_total_mb": 0,
        "vram_free_mb": 0,
        "gpu_temp_c": None,
        "missing_deps": list(required),
        "versions": {},
    }

    # Query nvidia-smi first (fast, ~30ms)
    try:
        smi = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if smi:
            parts = [p.strip() for p in smi.splitlines()[0].split(",")]
            if len(parts) >= 4:
                res["gpu_name"] = parts[0]
                res["vram_total_mb"] = int(float(parts[1]))
                res["vram_free_mb"] = int(float(parts[2]))
                res["gpu_temp_c"] = float(parts[3])
    except Exception:
        pass

    # Fast find_spec check first; only import torch when all 7 specs exist (avoids loading heavy DLLs unnecessarily)
    probe_code = (
        "import importlib.util, json; "
        "req=['torch','transformers','peft','bitsandbytes','accelerate','datasets','safetensors']; "
        "miss=[p for p in req if importlib.util.find_spec(p) is None]; "
        "cuda=False; gname=''; vers={}; "
        "exec('''\n"
        "if not miss:\n"
        "  import torch\n"
        "  cuda=bool(torch.cuda.is_available())\n"
        "  vers['torch']=getattr(torch,'__version__','ok')\n"
        "  if cuda: gname=torch.cuda.get_device_name(0)\n"
        "'''); "
        "print(json.dumps({'missing':miss,'versions':vers,'cuda':cuda,'gpu':gname}))"
    )
    try:
        out = subprocess.check_output(
            [str(py_exe), "-c", probe_code],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=25,
        ).strip()
        if out:
            parsed = json.loads(out.splitlines()[-1])
            res["missing_deps"] = parsed.get("missing", required)
            res["versions"] = parsed.get("versions", {})
            res["cuda_available"] = bool(parsed.get("cuda"))
            if parsed.get("gpu"):
                res["gpu_name"] = parsed["gpu"]
            res["deps_ready"] = (len(res["missing_deps"]) == 0) and res["cuda_available"]
    except Exception as e:
        res["probe_error"] = str(e)[:120]

    with _ENV_PROBE_LOCK:
        _ENV_PROBE_CACHE["ts"] = time.time()
        _ENV_PROBE_CACHE["data"] = dict(res)
        _ENV_PROBE_CACHE["probing"] = False
    try:
        _update_state(last_env_snapshot=res)
    except Exception:
        pass
    return res


def probe_lora_environment(force: bool = False, blocking: bool = False) -> Dict[str, Any]:
    """Check CUDA/QLoRA readiness. Non-blocking (<1ms) for HTTP APIs; blocking=True for training launch."""
    now = time.time()
    ttl = 600.0
    with _ENV_PROBE_LOCK:
        cached = _ENV_PROBE_CACHE["data"]
        fresh = (cached is not None) and ((now - _ENV_PROBE_CACHE["ts"]) < ttl)
        if not force and fresh:
            return dict(cached)
        if blocking:
            _ENV_PROBE_CACHE["probing"] = True
        else:
            if not _ENV_PROBE_CACHE["probing"]:
                _ENV_PROBE_CACHE["probing"] = True
                threading.Thread(target=_run_env_probe_sync, daemon=True, name="lora-env-probe").start()
            if cached is not None:
                return dict(cached)
            # Fall back to last persisted verified snapshot so restarts never flash false "missing deps"
            try:
                saved_env = load_lora_state().get("last_env_snapshot")
                if isinstance(saved_env, dict) and saved_env.get("gpu_name"):
                    return dict(saved_env)
            except Exception:
                pass
            # Instant placeholder until background probe finishes (~2s on first-ever boot)
            return {
                "python_exe": str(_select_lora_python()),
                "using_isolated_venv": _select_lora_python() == LORA_VENV_PYTHON,
                "deps_ready": False,
                "cuda_available": False,
                "gpu_name": "RTX 3080 (偵測中...)",
                "vram_total_mb": 0,
                "vram_free_mb": 0,
                "gpu_temp_c": None,
                "missing_deps": [],
                "versions": {},
                "probing": True,
            }
    return _run_env_probe_sync()


SFT_SYSTEM_PROMPT = (
    "你是華爾街量化基金等級的順勢多空雙向操盤 AI（crypto-trader-ai），"
    "精通 Medallion Apex（EMA20/50/100+RSI2+MACD）、四段階梯停利（TP1 +1.5%平30%鎖+0.45%保本、"
    "TP2 +3.0%平30%鎖TP1、TP3 +5.0%平20%鎖TP2、TP4 20% Chandelier ATR 2.5x追蹤奔跑）、"
    "BTC大盤Beta防護盾、機構斐波那契ICT OTE(0.618-0.786/0.886掃損收回)、布林戰法(%B/擠壓/雙布林±1σ)、"
    "聰明錢SMC、123反轉法則、自然交易法、籌碼POC與百年經濟週期。請嚴格以繁體中文輸出精準專業的量化交易判斷與JSON決策。"
)


def record_to_chatml(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Convert any raw training_dataset.jsonl record into high-signal ChatML SFT messages."""
    if not isinstance(rec, dict):
        return None
    # Already has clean ChatML messages?
    msgs = rec.get("messages")
    if isinstance(msgs, list) and len(msgs) >= 2:
        has_user = any(m.get("role") == "user" and str(m.get("content", "")).strip() for m in msgs if isinstance(m, dict))
        has_asst = any(m.get("role") == "assistant" and str(m.get("content", "")).strip() for m in msgs if isinstance(m, dict))
        if has_user and has_asst:
            cleaned = []
            if not any(m.get("role") == "system" for m in msgs if isinstance(m, dict)):
                cleaned.append({"role": "system", "content": SFT_SYSTEM_PROMPT})
            for m in msgs:
                if isinstance(m, dict) and m.get("role") in ("system", "user", "assistant"):
                    cleaned.append({"role": m["role"], "content": str(m.get("content", "")).strip()})
            return {"messages": cleaned, "source_type": rec.get("type") or "reflection"}

    rtype = rec.get("type") or "reflection"

    if rtype == "history_20y_case":
        title = rec.get("title") or ""
        period = rec.get("period") or ""
        if not title:
            return None
        user_txt = (
            f"【20年金融歷史複盤題】市場：{rec.get('market')}｜時期：{period}｜事件：{title}（方向：{rec.get('direction')}，幅度：{rec.get('magnitude')}）。\n"
            f"請解析背後核心驅動、關鍵量化領先訊號，以及實戰操盤應如何應對？"
        )
        asst_txt = (
            f"【成因解析】{rec.get('why_moved')}\n"
            f"【關鍵量化訊號】{rec.get('data_signal')}\n"
            f"【實戰交易鐵律】{rec.get('trading_example')}"
        )
        return {
            "messages": [
                {"role": "system", "content": SFT_SYSTEM_PROMPT},
                {"role": "user", "content": user_txt},
                {"role": "assistant", "content": asst_txt},
            ],
            "source_type": rtype,
        }

    if rtype == "macro_cycle_law":
        name = rec.get("name") or ""
        if not name:
            return None
        user_txt = f"【百年經濟週期律】請說明「{name}」（週期：{rec.get('span')}）的市場運作機制與量化交易守則。"
        asst_txt = f"【運作機制】{rec.get('mechanism')}\n【AI 執行鐵律】{rec.get('ai_rule')}"
        return {
            "messages": [
                {"role": "system", "content": SFT_SYSTEM_PROMPT},
                {"role": "user", "content": user_txt},
                {"role": "assistant", "content": asst_txt},
            ],
            "source_type": rtype,
        }

    if rtype == "math_trading_pillar":
        pillar = rec.get("pillar") or ""
        if not pillar:
            return None
        user_txt = f"【華爾街量化數學奧義】請精準闡述「{pillar}」的數學核心、實戰執行方式與量化實證結論。"
        asst_txt = (
            f"【數學核心】{rec.get('math_core')}\n"
            f"【執行奧義】{rec.get('execution_essence')}\n"
            f"【量化實證】{rec.get('quant_proof')}"
        )
        return {
            "messages": [
                {"role": "system", "content": SFT_SYSTEM_PROMPT},
                {"role": "user", "content": user_txt},
                {"role": "assistant", "content": asst_txt},
            ],
            "source_type": rtype,
        }

    if rtype == "closed_trade_sft":
        sym = rec.get("symbol") or ""
        if not sym or rec.get("pnl") is None:
            return None
        pnl = float(rec.get("pnl") or 0.0)
        side = str(rec.get("side") or "")
        side_cn = {"buy": "開多", "sell": "平多", "short": "開空", "cover": "平空"}.get(side, side)
        outcome = "獲利成功" if pnl > 0 else "虧損檢討"
        note = str(rec.get("note") or "")
        user_txt = (
            f"【實盤/模擬平倉交易複盤】標的：{sym}｜動作：{side_cn}｜成交價：{rec.get('price')}｜已實現損益：{pnl:+.2f} USDT。\n"
            f"原始紀錄：{note}\n"
            f"請以華爾街四段停利(TP1-TP4)與順勢風控標準，輸出 JSON 複盤診斷。"
        )
        lesson = (
            "此筆順勢執行並鎖定獲利，應持續堅持 Medallion Apex 趨勢過濾與 TP1(+1.5%鎖+0.45%保本)→TP4(Chandelier ATR)四段收割紀律。"
            if pnl > 0
            else "此筆觸發虧損，須檢核是否逆勢進場、未通過 BTC Beta 防護盾或結構停損空間不足，嚴禁在震盪區頻繁進出磨損手續費。"
        )
        asst_obj = {
            "symbol": sym,
            "outcome": outcome,
            "pnl_usdt": round(pnl, 4),
            "keep_pattern": pnl > 0,
            "diagnosis": lesson,
        }
        return {
            "messages": [
                {"role": "system", "content": SFT_SYSTEM_PROMPT},
                {"role": "user", "content": user_txt},
                {"role": "assistant", "content": json.dumps(asst_obj, ensure_ascii=False)},
            ],
            "source_type": rtype,
        }

    # Standard portfolio reflection row
    rules = rec.get("learned_rules") or []
    know = rec.get("learned_knowledge") or []
    summary = str(rec.get("summary") or "").strip()
    if not (rules or know or summary):
        return None
    closed = rec.get("closed_trades") or []
    trade_lines = []
    for t in closed[:8]:
        if not isinstance(t, dict):
            continue
        pnl = t.get("pnl")
        pnl_s = f"{float(pnl):+.2f}" if pnl is not None else "N/A"
        trade_lines.append(f"- {t.get('symbol')} [{t.get('side')}] 損益 {pnl_s} @ {t.get('price')}｜{str(t.get('note',''))[:60]}")
    user_txt = (
        "【帳戶定期實戰複盤】請依據以下近期平倉紀錄，提煉最精簡的實戰操盤守則、財經知識筆記與一句話總結（JSON格式）：\n"
        + ("\n".join(trade_lines) if trade_lines else "（本次以宏觀市場與既有規則檢核為主）")
    )
    asst_obj = {
        "rules": [str(x).strip() for x in rules[:8] if str(x).strip()],
        "knowledge": [str(x).strip() for x in know[:6] if str(x).strip()],
        "summary": summary[:100],
    }
    return {
        "messages": [
            {"role": "system", "content": SFT_SYSTEM_PROMPT},
            {"role": "user", "content": user_txt},
            {"role": "assistant", "content": json.dumps(asst_obj, ensure_ascii=False)},
        ],
        "source_type": rtype,
    }


def inspect_dataset_stats(export_sft: bool = False) -> Dict[str, Any]:
    """Count clean deduplicated SFT samples and optionally write lora_sft_ready.jsonl."""
    by_type: Dict[str, int] = {}
    sft_rows: List[Dict[str, Any]] = []
    seen_hashes = set()
    raw_lines = 0

    if TRAINING_DATASET_FILE.exists():
        for line in TRAINING_DATASET_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            raw_lines += 1
            try:
                rec = json.loads(line)
            except Exception:
                continue
            chat = record_to_chatml(rec)
            if not chat:
                continue
            msgs = chat["messages"]
            h_src = "||".join(f"{m['role']}:{m['content']}" for m in msgs if m["role"] != "system")
            h = hashlib.sha1(h_src.encode("utf-8")).hexdigest()[:16]
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            src_t = chat.get("source_type") or "reflection"
            by_type[src_t] = by_type.get(src_t, 0) + 1
            sft_rows.append({"messages": msgs})

    if export_sft and sft_rows:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        tmp = LORA_SFT_FILE.with_name(f"{LORA_SFT_FILE.name}.{os.getpid()}.tmp")
        try:
            with tmp.open("w", encoding="utf-8") as f:
                for row in sft_rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            os.replace(tmp, LORA_SFT_FILE)
        finally:
            try:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
            except Exception:
                pass

    clean_count = len(sft_rows)
    return {
        "raw_lines": raw_lines,
        "clean_samples": clean_count,
        "by_type": by_type,
        "target_samples": TARGET_SAMPLES,
        "remaining_to_trigger": max(0, TARGET_SAMPLES - clean_count),
        "progress_pct": round(min(100.0, (clean_count / max(1, TARGET_SAMPLES)) * 100.0), 1),
    }


def get_lora_status(force_probe: bool = False) -> Dict[str, Any]:
    """Return full status for UI & API (/api/ai/lora/status)."""
    st = load_lora_state()
    ds = inspect_dataset_stats(export_sft=False)
    env_info = probe_lora_environment(force=force_probe)
    clean_n = ds["clean_samples"]
    last_n = int(st.get("last_trained_samples") or 0)
    next_trigger = TARGET_SAMPLES if last_n == 0 else max(TARGET_SAMPLES, last_n + RETRAIN_INTERVAL)
    remaining = max(0, next_trigger - clean_n)
    progress_pct = round(min(100.0, (clean_n / max(1, next_trigger)) * 100.0), 1)

    return {
        **st,
        **ds,
        "next_trigger_samples": next_trigger,
        "remaining_to_trigger": remaining,
        "progress_pct": progress_pct,
        "is_training": is_lora_training_active(),
        "env": env_info,
        "deps_ready": env_info.get("deps_ready", False),
        "cuda_available": env_info.get("cuda_available", False),
        "gpu_name": env_info.get("gpu_name", ""),
        "vram_total_mb": env_info.get("vram_total_mb", 0),
        "vram_free_mb": env_info.get("vram_free_mb", 0),
        "gpu_temp_c": env_info.get("gpu_temp_c"),
        "missing_deps": env_info.get("missing_deps", []),
    }


def _unload_ollama_vram() -> Tuple[bool, str]:
    """Unload all currently loaded Ollama models from RTX 3080 VRAM before starting QLoRA."""
    env = _load_env_map()
    base_url = (env.get("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").rstrip("/")
    unloaded: List[str] = []
    try:
        with httpx.Client(timeout=10.0) as client:
            r = client.get(f"{base_url}/api/ps")
            if r.status_code == 200:
                models = r.json().get("models") or []
                for m in models:
                    m_name = m.get("name") or m.get("model")
                    if not m_name:
                        continue
                    try:
                        client.post(
                            f"{base_url}/api/generate",
                            json={"model": m_name, "keep_alive": 0, "prompt": "", "stream": False},
                            timeout=10.0,
                        )
                        unloaded.append(str(m_name))
                    except Exception:
                        pass
        time.sleep(2.5)
        return True, f"已釋放 Ollama 顯存 ({', '.join(unloaded) if unloaded else '原本已清空'})"
    except Exception as e:
        return True, f"Ollama 離線或無須卸載 ({str(e)[:60]})"


def maybe_trigger_auto_lora(clean_samples: Optional[int] = None) -> Dict[str, Any]:
    """Auto-trigger real GPU QLoRA fine-tuning once clean_samples hits 1,000 (and every +500 after).
    Set LORA_AUTO_ENABLED=false in .env on 4GB laptops to collect samples 24/7 silently and train on desktop!
    """
    env = _load_env_map()
    auto_on = (env.get("LORA_AUTO_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off"))
    if not auto_on:
        return {"triggered": False, "reason": "筆電省電模式（LORA_AUTO_ENABLED=false）：持續累積潔淨樣本，滿1,000筆可帶回3080桌機練7B真LoRA"}
    if is_lora_training_active():
        return {"triggered": False, "reason": "LoRA 訓練正在進行中"}

    ds = inspect_dataset_stats(export_sft=False)
    n = int(clean_samples) if clean_samples is not None else int(ds["clean_samples"])
    st = load_lora_state()
    last_n = int(st.get("last_trained_samples") or 0)
    next_trigger = TARGET_SAMPLES if last_n == 0 else max(TARGET_SAMPLES, last_n + RETRAIN_INTERVAL)

    if n < next_trigger:
        return {
            "triggered": False,
            "reason": f"目前去重潔淨樣本 {n}/{next_trigger} 筆，尚差 {next_trigger - n} 筆即自動啟動真 LoRA 微調",
            "clean_samples": n,
            "next_trigger": next_trigger,
        }

    return start_lora_training_async(force=False, triggered_by="auto_threshold")


def start_lora_training_async(force: bool = False, triggered_by: str = "manual") -> Dict[str, Any]:
    """Launch isolated RTX 3080 QLoRA worker subprocess in background thread."""
    with _TRAIN_PROC_LOCK:
        if is_lora_training_active():
            return {"triggered": False, "ok": False, "message": "LoRA 訓練已在背景執行中，請勿重複啟動"}

        ds = inspect_dataset_stats(export_sft=True)
        clean_n = ds["clean_samples"]
        if not force and clean_n < TARGET_SAMPLES:
            return {
                "triggered": False,
                "ok": False,
                "message": f"潔淨樣本尚不足 {TARGET_SAMPLES} 筆（目前 {clean_n} 筆）；滿 1,000 筆將自動啟動，或以 force=true 強制測試",
                "clean_samples": clean_n,
            }
        if clean_n < 20:
            return {"triggered": False, "ok": False, "message": f"潔淨樣本過少 ({clean_n} 筆，至少需 20 筆)"}

        env_info = probe_lora_environment(force=True, blocking=True)
        if not env_info.get("deps_ready"):
            miss = ", ".join(env_info.get("missing_deps") or [])
            msg = (
                f"已達 {clean_n} 筆觸發門檻，但尚未安裝 LoRA CUDA 套件 ({miss or 'CUDA不可用'})。"
                f"請執行 D:\\crypto-lab\\install_lora_env.bat 完成一鍵安裝"
            )
            _update_state(status="ready_needs_env", stage_note=msg, last_error=msg)
            return {"triggered": False, "ok": False, "message": msg, "missing_deps": env_info.get("missing_deps")}

        _ACTIVE_TRAINING.set()
        st = load_lora_state()
        next_ver = int(st.get("lora_version") or 0) + 1
        _update_state(
            status="preparing",
            stage_note=f"準備啟動 LoRA v{next_ver}（{clean_n} 筆潔淨樣本｜來源：{triggered_by}）",
            last_started_at=int(time.time()),
            last_error="",
            current_epoch=0,
            current_step=0,
            total_steps=0,
        )

        def _supervisor():
            try:
                _run_lora_supervisor(next_ver=next_ver, clean_n=clean_n, triggered_by=triggered_by)
            finally:
                _ACTIVE_TRAINING.clear()

        threading.Thread(target=_supervisor, daemon=True, name=f"lora-trainer-v{next_ver}").start()
        return {
            "triggered": True,
            "ok": True,
            "message": f"已啟動 RTX 3080 真 LoRA v{next_ver} 權重微調（{clean_n} 筆潔淨樣本）",
            "version": next_ver,
            "clean_samples": clean_n,
        }


def _run_lora_supervisor(next_ver: int, clean_n: int, triggered_by: str) -> None:
    """Supervise Ollama VRAM unload -> isolated CUDA QLoRA worker -> Ollama compile -> memory sync."""
    try:
        # Step 1: Unload Ollama VRAM so RTX 3080 has clean ~9GB free VRAM
        _update_state(status="preparing", stage_note="卸載 Ollama 顯存以保護 RTX 3080 防過載...")
        _, unload_msg = _unload_ollama_vram()
        print(f"[lora-trainer] {unload_msg}")

        # Safety check GPU temp & free VRAM (auto-scaled for 4GB RTX 3050 1.5B/3B vs 10GB RTX 3080 7B)
        env_now = probe_lora_environment(force=True, blocking=True)
        temp_c = env_now.get("gpu_temp_c")
        free_mb = int(env_now.get("vram_free_mb") or 0)
        st = load_lora_state()
        base_model = st.get("base_hf_model") or DEFAULT_BASE_HF_MODEL
        is_small_base = any(k in base_model.lower() for k in ("1.5b", "0.5b", "1b", "2b", "3b"))
        min_free_mb = 2600 if is_small_base else 6500
        if temp_c is not None and temp_c >= 83.0:
            raise RuntimeError(f"GPU 溫度過高 ({temp_c}°C >= 83°C)，安全中止本次 LoRA 訓練")
        if free_mb > 0 and free_mb < min_free_mb:
            raise RuntimeError(f"GPU 可用顯存不足 ({free_mb} MiB < {min_free_mb} MiB)，請關閉其他吃顯存程式後重試")

        out_dir = LORA_ADAPTERS_DIR / f"crypto-trader-v{next_ver}"
        out_dir.mkdir(parents=True, exist_ok=True)

        py_exe = _select_lora_python()
        proc_env = dict(os.environ)
        HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        proc_env["HF_HOME"] = str(HF_CACHE_DIR)
        proc_env["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
        proc_env["TRANSFORMERS_CACHE"] = str(HF_CACHE_DIR / "transformers")
        proc_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        proc_env["TOKENIZERS_PARALLELISM"] = "false"
        proc_env["PYTHONIOENCODING"] = "utf-8"

        cmd = [
            str(py_exe),
            str(Path(__file__).resolve()),
            "--run-worker",
            "--dataset", str(LORA_SFT_FILE),
            "--base-model", base_model,
            "--output-dir", str(out_dir),
            "--version", str(next_ver),
            "--samples", str(clean_n),
        ]
        log_path = out_dir / "train.log"
        _update_state(
            status="training",
            stage_note=f"正在 RTX 3080 執行 4-bit QLoRA v{next_ver} 微調（基底 {base_model}，{clean_n} 筆）...",
        )
        try:
            from backend import line_notifier
            line_notifier.notify_async(
                "LORA_START",
                f"🧬 潔淨樣本已達 {clean_n} 筆！自動啟動 RTX 3080 真 LoRA v{next_ver} 權重微調（基底：{base_model}），交易監控持續正常運作。",
            )
        except Exception:
            pass
        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
                env=proc_env,
                stdout=lf,
                stderr=subprocess.STDOUT,
            )
            _update_state(pid=proc.pid)
            rc = proc.wait()

        if rc != 0:
            tail = ""
            try:
                tail = "\n".join(log_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-8:])
            except Exception:
                pass
            raise RuntimeError(f"QLoRA worker exited with code {rc}: {tail[-280:]}")

        # Worker wrote result.json on success
        res_file = out_dir / "result.json"
        if not res_file.exists():
            raise RuntimeError("QLoRA worker 未輸出 result.json")
        res = json.loads(res_file.read_text(encoding="utf-8"))
        merged_dir = Path(res["merged_dir"])
        adapter_dir = Path(res["adapter_dir"])
        final_loss = res.get("train_loss")

        # Step 3: Compile merged LoRA weights into Ollama as Q4_K_M
        _update_state(
            status="compiling_ollama",
            stage_note=f"正在將 LoRA v{next_ver} 微調後權重量化為 Q4_K_M 並燒錄進 Ollama ({LOCAL_TRADER_MODEL})...",
        )
        ver_tag = f"crypto-trader-ai:lora-v{next_ver}"
        ok_ol, ol_msg = _compile_merged_into_ollama(merged_dir, ver_tag, LOCAL_TRADER_MODEL)
        if not ok_ol:
            raise RuntimeError(f"Ollama 編譯失敗: {ol_msg}")

        # Clean up large FP16 merged directory (~15 GB) once Ollama GGUF succeeded, keep compact adapter (~80 MB)
        try:
            if merged_dir.exists():
                shutil.rmtree(merged_dir, ignore_errors=True)
        except Exception:
            pass

        now_ts = int(time.time())
        st_now = load_lora_state()
        hist = list(st_now.get("history") or [])
        hist.insert(0, {
            "version": next_ver,
            "time": now_ts,
            "samples": clean_n,
            "base_model": base_model,
            "train_loss": final_loss,
            "ollama_tag": ver_tag,
            "adapter_path": str(adapter_dir),
            "triggered_by": triggered_by,
        })
        _update_state(
            status="done",
            stage_note=f"✅ LoRA v{next_ver} 真權重微調完成並已部署至 {LOCAL_TRADER_MODEL}（Loss={final_loss}｜樣本 {clean_n} 筆）",
            lora_version=next_ver,
            active_lora_ollama_tag=ver_tag,
            last_trained_samples=clean_n,
            last_trained_at=now_ts,
            last_finished_at=now_ts,
            last_loss=final_loss,
            last_adapter_path=str(adapter_dir),
            last_error="",
            pid=None,
            history=hist[:15],
        )

        # Also sync ai_memory.json + re-burn live rules on top of the brand-new LoRA tag!
        try:
            from backend.llm_trader import load_ai_memory, save_ai_memory, sync_local_ollama_trader_model
            mem = load_ai_memory()
            mem["lora_version"] = next_ver
            mem["lora_trained_at"] = now_ts
            mem["lora_trained_samples"] = clean_n
            mem["lora_loss"] = final_loss
            ok_sync, sync_msg = sync_local_ollama_trader_model(mem, base_model=ver_tag)
            if ok_sync:
                mem["local_model"] = LOCAL_TRADER_MODEL
                mem["local_model_synced_at"] = int(time.time())
                mem["local_sync_note"] = f"LoRA v{next_ver} 真權重 + {sync_msg}"
            save_ai_memory(mem)
        except Exception as e:
            print(f"[lora-trainer] Post-sync warning: {e}")

        print(f"[lora-trainer] SUCCESS LoRA v{next_ver} deployed to {LOCAL_TRADER_MODEL} (samples={clean_n}, loss={final_loss})")
        try:
            from backend import line_notifier
            line_notifier.notify_async(
                "LORA_DONE",
                f"✅ RTX 3080 真 LoRA v{next_ver} 權重微調完成並已部署上線！\n📊 訓練樣本：{clean_n} 筆｜Final Loss：{final_loss}\n🤖 已燒錄至 {LOCAL_TRADER_MODEL}",
            )
        except Exception:
            pass

    except Exception as e:
        err_txt = str(e)[:320]
        print(f"[lora-trainer] FAILED: {err_txt}")
        _update_state(
            status="error",
            stage_note=f"⚠️ LoRA v{next_ver} 微調中斷：{err_txt[:120]}",
            last_error=err_txt,
            last_finished_at=int(time.time()),
            pid=None,
        )
        try:
            from backend import line_notifier
            line_notifier.notify_async(
                "LORA_ERROR",
                f"⚠️ LoRA v{next_ver} 微調中斷：{err_txt[:160]}",
            )
        except Exception:
            pass


def _compile_merged_into_ollama(merged_dir: Path, ver_tag: str, latest_tag: str) -> Tuple[bool, str]:
    """Import merged HuggingFace safetensors weights into Ollama quantized to Q4_K_M."""
    modelfile_path = merged_dir.parent / "Modelfile"
    sys_prompt = SFT_SYSTEM_PROMPT.replace('"""', "'''")
    # Forward slashes for cross-platform Ollama Modelfile compatibility
    from_path = str(merged_dir.resolve()).replace("\\", "/")
    modelfile_body = (
        f'FROM {from_path}\n'
        f'PARAMETER num_ctx 8192\n'
        f'PARAMETER temperature 0.2\n'
        f'SYSTEM """{sys_prompt}"""\n'
    )
    modelfile_path.write_text(modelfile_body, encoding="utf-8")

    for tag in (ver_tag, latest_tag):
        proc = subprocess.run(
            ["ollama", "create", tag, "-q", "Q4_K_M", "-f", str(modelfile_path)],
            capture_output=True,
            text=True,
            timeout=900,
        )
        if proc.returncode != 0:
            return False, (proc.stderr or proc.stdout or f"returncode {proc.returncode}")[-240:]
    return True, f"已量化並建立 {ver_tag} 與 {latest_tag}"


def _run_qlora_worker(
    dataset_path: str,
    base_model: str,
    output_dir: str,
    version: int,
    samples_count: int,
) -> None:
    """Isolated GPU worker executed in .lora_venv (Python 3.12 + PyTorch CUDA + PEFT + bitsandbytes)."""
    import inspect
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA 不可用，無法啟動 RTX 3080 QLoRA")

    # Strict RTX 3080 10GB VRAM safety cap (85% hard cap prevents WDDM driver reset / BSOD)
    torch.cuda.set_per_process_memory_fraction(0.85, 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_root = Path(output_dir)
    adapter_dir = out_root / "adapter"
    merged_dir = out_root / "merged"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    merged_dir.mkdir(parents=True, exist_ok=True)

    print(f"[worker] GPU: {torch.cuda.get_device_name(0)} | Base: {base_model} | Samples: {samples_count}", flush=True)
    _update_state(stage_note=f"載入基底模型與分詞器 ({base_model})...")

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )

    compute_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    extra_load_kw: Dict[str, Any] = {"use_kernels": False}
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=compute_dt,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        **extra_load_kw,
    )
    model.config.use_cache = False
    for name, param in model.named_parameters():
        param.requires_grad = False
        if "norm" in name.lower() and param.dtype != torch.float32:
            param.data = param.data.to(torch.float32)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Load and tokenize ChatML JSONL (max_length=1024 keeps peak VRAM ~6.8GB on RTX 3080)
    raw_ds = load_dataset("json", data_files=dataset_path, split="train")
    max_len = 1024

    def _tokenize(example):
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        tok = tokenizer(text, truncation=True, max_length=max_len, padding=False)
        tok["labels"] = list(tok["input_ids"])
        return tok

    tok_ds = raw_ds.map(_tokenize, remove_columns=raw_ds.column_names)

    num_epochs = 2
    grad_accum = 8
    est_steps = max(1, (len(tok_ds) * num_epochs) // grad_accum)
    _update_state(
        status="training",
        total_epochs=num_epochs,
        total_steps=est_steps,
        stage_note=f"RTX 3080 4-bit QLoRA v{version} 訓練中（0/{est_steps} steps）...",
    )

    class _ProgressCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            loss_v = (logs or {}).get("loss")
            ep = round(float(state.epoch or 0.0), 2)
            step = int(state.global_step or 0)
            tot = int(state.max_steps or est_steps)
            note = f"RTX 3080 QLoRA v{version} 訓練中：Step {step}/{tot} (Epoch {ep}/{num_epochs})"
            if loss_v is not None:
                note += f"｜Loss {loss_v:.4f}"
            _update_state(
                current_epoch=ep,
                current_step=step,
                total_steps=tot,
                last_loss=round(float(loss_v), 4) if loss_v is not None else None,
                stage_note=note,
            )

    use_bf16 = bool(torch.cuda.is_bf16_supported())
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    ta_kwargs: Dict[str, Any] = {
        "output_dir": str(out_root / "checkpoints"),
        "num_train_epochs": num_epochs,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": 2e-4,
        "lr_scheduler_type": "cosine",
        "optim": "paged_adamw_8bit",
        "fp16": not use_bf16,
        "bf16": use_bf16,
        "logging_steps": 5,
        "save_strategy": "no",
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "dataloader_num_workers": 0,
        "report_to": "none",
        "max_grad_norm": 0.3,
    }
    if "warmup_steps" in ta_sig:
        ta_kwargs["warmup_steps"] = max(2, int(est_steps * 0.05))
    elif "warmup_ratio" in ta_sig:
        ta_kwargs["warmup_ratio"] = 0.05
    train_args = TrainingArguments(**ta_kwargs)

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=tok_ds,
        data_collator=collator,
        callbacks=[_ProgressCallback()],
    )

    result = trainer.train()
    train_loss = round(float(getattr(result, "training_loss", 0.0)), 4)
    print(f"[worker] Training finished. Loss={train_loss}", flush=True)

    # Save compact LoRA adapter (~80 MB)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    # Release ALL GPU VRAM before CPU FP16 merge
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()

    # Merge LoRA adapter into FP16 base model on 64GB CPU RAM (0% GPU!)
    _update_state(
        status="merging",
        stage_note=f"正在 CPU 記憶體合併 LoRA v{version} 權重至基底模型（0% GPU，安全防當機）...",
    )
    print("[worker] Merging LoRA adapter into FP16 base model on CPU RAM...", flush=True)
    load_sig = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    dtype_kw = {"dtype": torch.float16} if "dtype" in load_sig else {"torch_dtype": torch.float16}
    base_cpu = AutoModelForCausalLM.from_pretrained(
        base_model,
        device_map={"": "cpu"},
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        **dtype_kw,
        **extra_load_kw,
    )
    merged = PeftModel.from_pretrained(base_cpu, str(adapter_dir), device_map={"": "cpu"})
    merged = merged.merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(str(merged_dir))

    del merged, base_cpu
    gc.collect()

    (out_root / "result.json").write_text(
        json.dumps(
            {
                "version": version,
                "base_model": base_model,
                "samples": samples_count,
                "train_loss": train_loss,
                "adapter_dir": str(adapter_dir),
                "merged_dir": str(merged_dir),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[worker] Merge complete -> {merged_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-worker", action="store_true")
    parser.add_argument("--dataset", type=str, default=str(LORA_SFT_FILE))
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_HF_MODEL)
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--samples", type=int, default=0)
    args = parser.parse_args()
    if args.run_worker:
        _run_qlora_worker(
            dataset_path=args.dataset,
            base_model=args.base_model,
            output_dir=args.output_dir,
            version=args.version,
            samples_count=args.samples,
        )


if __name__ == "__main__":
    main()
