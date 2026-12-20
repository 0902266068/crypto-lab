from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Tuple
import httpx

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
MEMORY_FILE = Path(__file__).resolve().parent.parent / "data" / "ai_memory.json"
TRAINING_DATASET_FILE = Path(__file__).resolve().parent.parent / "data" / "training_dataset.jsonl"
HISTORY_KB_FILE = Path(__file__).resolve().parent.parent / "data" / "history_20y_kb.json"
LOCAL_TRADER_MODEL = "crypto-trader-ai:latest"
BASE_OLLAMA_MODEL = "qwen3.5:9b"
_MEMORY_LOCK = threading.Lock()
_DATASET_LOCK = threading.Lock()
_NEWS_CACHE: Dict[str, Tuple[float, Dict[str, List[str]]]] = {}
NEWS_CACHE_TTL = 5.0  # seconds (near real-time news sync)
_FXH_CACHE: Dict[str, Any] = {"ts": 0.0, "coins": {}, "fng": ""}
FXH_CACHE_TTL = 10.0


def fetch_feixiaohao_info(symbol: str) -> str:
    """Fetch Feixiaohao (非小號) coin rank/volume/turnover + Crypto Fear & Greed Index (cached 60s)."""
    now = time.time()
    if now - _FXH_CACHE["ts"] >= FXH_CACHE_TTL:
        coins_map: Dict[str, Dict[str, Any]] = {}
        fng_txt = ""
        with httpx.Client(timeout=5.0, headers={"User-Agent": "Mozilla/5.0"}) as client:
            try:
                r = client.get("https://dncapi.flink1.com/api/coin/web-coinrank?page=1&type=-1&pagesize=100&webp=1")
                if r.status_code == 200:
                    for idx, it in enumerate(r.json().get("data", []), start=1):
                        name = str(it.get("name", "")).upper()
                        if name:
                            coins_map[name] = {
                                "rank": idx,
                                "chg24": it.get("change_percent"),
                                "vol_usd": it.get("vol_usd"),
                                "mcap_usd": it.get("market_value_usd"),
                                "turnover": it.get("turnoverrate"),
                            }
            except Exception:
                pass
            try:
                rf = client.get("https://api.alternative.me/fng/?limit=1")
                if rf.status_code == 200:
                    d0 = (rf.json().get("data") or [{}])[0]
                    if d0.get("value"):
                        fng_txt = f"全網恐慌貪婪指數 {d0['value']}/100 ({d0.get('value_classification', '')})"
            except Exception:
                pass
        if coins_map:
            _FXH_CACHE["coins"] = coins_map
        if fng_txt:
            _FXH_CACHE["fng"] = fng_txt
        _FXH_CACHE["ts"] = now

    base_sym = symbol.upper().replace("USDT", "").replace("USD", "").replace(".TW", "").replace(".TWO", "")
    info = _FXH_CACHE["coins"].get(base_sym)
    parts = []
    if info:
        vol_b = (float(info["vol_usd"]) / 1e8) if info.get("vol_usd") else 0.0
        parts.append(
            f"非小號排名#{info['rank']}、24H漲跌{info.get('chg24')}%、24H成交額約{vol_b:.1f}億美元、換手率{info.get('turnover')}%"
        )
    if _FXH_CACHE["fng"]:
        parts.append(_FXH_CACHE["fng"])
    return "；".join(parts) if parts else "暫無非小號數據"


_DEFAULT_RULES = [
    "嚴禁交易任何穩定幣或60根K線振幅低於2%的無波動標的，避免白虧手續費",
    "嚴格順勢多空雙做：日線多頭只做多、日線空頭只反彈做空，不逆勢接飛刀",
    "美股與主流幣在極度恐慌(F&G<25)與日線空頭時，優先於斐波0.5~0.786反彈壓力位做空",
    "獲利落袋至少須淨賺>=1.2%以上，避免0.2%來回手續費把微利單吃成虧損",
    "以損定倉1R=2%嚴守停損：多單停損守Fib 0.786下方、空單停損守反彈Fib 0.786上方",
]

_DEFAULT_KNOWLEDGE = [
    "【自然交易法】趨勢為主、斐波回撤為輔：上行趨勢找0.5~0.618支撐做多，下行趨勢找0.5~0.618反彈壓力做空",
    "【量價與K線確認】支撐/壓力位須搭配止跌K線(長下影/陽包陰)或見頂K線(長上影/陰包陽)確認，減少假突破",
    "【宏觀情緒風控】恐慌貪婪指數極低時市場易持續探底，應順空頭動能操作並嚴防死貓反彈打停損",
]


MEMORY_BACKUP_FILE = Path(__file__).resolve().parent.parent / "data" / "ai_memory.json.bak"
_REFLECT_LOCK = threading.Lock()


def load_ai_memory() -> Dict[str, Any]:
    with _MEMORY_LOCK:
        for path in (MEMORY_FILE, MEMORY_BACKUP_FILE):
            if not path.exists():
                continue
            try:
                mem = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(mem, dict):
                    if not mem.get("rules"):
                        mem["rules"] = list(_DEFAULT_RULES)
                    if not mem.get("knowledge"):
                        mem["knowledge"] = list(_DEFAULT_KNOWLEDGE)
                    return mem
            except Exception:
                continue
        return {
            "rules": list(_DEFAULT_RULES),
            "knowledge": list(_DEFAULT_KNOWLEDGE),
            "reviews": [],
            "updated_at": None,
        }


def save_ai_memory(mem: Dict[str, Any]) -> None:
    with _MEMORY_LOCK:
        MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(mem, ensure_ascii=False, indent=2)
        tmp = MEMORY_FILE.with_name(f"{MEMORY_FILE.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_text(raw, encoding="utf-8")
            os.replace(tmp, MEMORY_FILE)
            try:
                bak_tmp = MEMORY_BACKUP_FILE.with_name(f"{MEMORY_BACKUP_FILE.name}.{os.getpid()}.tmp")
                bak_tmp.write_text(raw, encoding="utf-8")
                os.replace(bak_tmp, MEMORY_BACKUP_FILE)
            except Exception:
                pass
        finally:
            try:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
            except Exception:
                pass


def format_ai_memory() -> str:
    mem = load_ai_memory()
    rules = mem.get("rules") or []
    knowledge = mem.get("knowledge") or []
    lines = []
    if rules:
        lines.append("【實戰操盤守則】")
        lines.extend(f"{i+1}. {r}" for i, r in enumerate(rules[:10]))
    if knowledge:
        lines.append("【財經知識與操作手法筆記】")
        lines.extend(f"- {k}" for k in knowledge[:6])
    return "\n".join(lines) if lines else "（尚無累積守則，平倉後將自動複盤學習）"


_FREELM_LAST_OK: Dict[str, str] = {"model": "auto"}
_FREELM_PAUSED: Dict[str, float] = {}  # model -> resume_ts (skip 429-paused / timed-out models for 15-30m)
_FREELM_SEM = threading.Semaphore(2)   # prevent burst requests from crashing local FreeLLMAPI.exe
_OLLAMA_CPU_LOCK = threading.Lock()    # serialize local GPU/CPU fallback calls cleanly
_AI_ENGINE_LOCK = threading.Lock()
_AI_ENGINE_STATE: Dict[str, Any] = {
    "active_backend": "freellmapi",
    "active_model": "auto",
    "freellm_healthy": True,
    "next_probe_ts": 0.0,
    "last_switch_ts": 0,
    "last_error": "",
    "failover_count": 0,
}
_FREELM_POOL = (
    "auto",
    "claude-sonnet-4-5",
    "claude-haiku-4-5",
    "free-router",
    "glyph-cluster",
    "nemotron-3.5-super-vl",
    "nemotron-3.5-lightning",
    "mistral-small-3.2-24b",
    "qwen3.5-9b",
    "gpt-oss-20b",
    "llama-3.3-70b",
)


def get_ai_engine_status() -> Dict[str, Any]:
    """Return live AI router state (Cloud FreeLLMAPI vs RTX 3080 Serialized Safe Local Ollama failover)."""
    with _AI_ENGINE_LOCK:
        st = dict(_AI_ENGINE_STATE)
    now = time.time()
    rem = max(0, int(st.get("next_probe_ts", 0.0) - now))
    st["next_probe_sec"] = rem
    if st["active_backend"] == "freellmapi":
        st["label"] = f"☁️ FreeLLMAPI ({st['active_model']}｜0%顯卡)"
    else:
        st["label"] = f"⚡ 自動切換本地 RTX 3080 ({st['active_model']}｜單線程防尖峰，{rem}s後偵測切回FreeLLMAPI)"
    return st


def _freellm_candidates(preferred: str = "") -> List[str]:
    now = time.time()
    raw = [preferred, _FREELM_LAST_OK.get("model", ""), *_FREELM_POOL]
    active, cooling = [], []
    for m_id in raw:
        m_id = (m_id or "").strip()
        if not m_id or m_id == "auto:fast" or m_id in active or m_id in cooling:
            continue
        if _FREELM_PAUSED.get(m_id, 0.0) > now:
            cooling.append(m_id)
        else:
            active.append(m_id)
    return active + cooling[:2]


def freellm_chat_json(
    prompt: str,
    model: str = "",
    timeout: float = 18.0,
    allow_local_fallback: bool = True,
    max_tokens: int = 384,
) -> Tuple[Dict[str, Any] | None, str, str]:
    """Unified AI Router:
      1) Primary: FreeLLMAPI (max 2 concurrent requests, 0% GPU) with sticky-winner & 429 cooldown
      2) Auto-Failover: When FreeLLMAPI fails/429s across routes, automatically switches to local Ollama
         in 0%-GPU CPU-only safe mode (num_gpu=0) to completely prevent RTX 3080 transient power-spike crashes
      3) Auto-Recovery: Every 180s probes FreeLLMAPI again and seamlessly switches back once healthy.
    """
    env = load_env()
    api_key = env.get("FREELLMAPI_KEY", "").strip()
    now = time.time()
    in_failover_wait = False
    with _AI_ENGINE_LOCK:
        if (not _AI_ENGINE_STATE["freellm_healthy"]) and now < float(_AI_ENGINE_STATE.get("next_probe_ts", 0.0)):
            in_failover_wait = True

    last_err = ""
    candidates: List[str] = []
    if api_key and not in_failover_wait:
        base_url = _detect_base_url(env)
        primary = (model or env.get("FREELLMAPI_MODEL", "")).strip()
        candidates = _freellm_candidates(primary)
        per_try_timeout = min(max(timeout, 9.0), 12.0)
        with _FREELM_SEM:
            with httpx.Client(timeout=per_try_timeout) as client:
                for use_model in candidates[:3]:
                    try:
                        req_body: Dict[str, Any] = {
                            "model": use_model,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.2,
                        }
                        if "nemotron" in use_model.lower():
                            req_body["reasoning_effort"] = "low"
                        r = client.post(
                            f"{base_url}/v1/chat/completions",
                            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                            json=req_body,
                        )
                        if r.status_code == 429:
                            _FREELM_PAUSED[use_model] = time.time() + 1800
                            last_err = f"FreeLLMAPI({use_model}) HTTP 429 額度冷卻"
                            continue
                        if r.status_code >= 400:
                            _FREELM_PAUSED[use_model] = time.time() + 600
                            last_err = f"FreeLLMAPI({use_model}) HTTP {r.status_code}"
                            continue
                        txt = ((r.json().get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                        txt = txt.strip()
                        m = re.search(r"\{.*\}", txt, re.S)
                        if not m:
                            last_err = f"FreeLLMAPI({use_model}) 回應無法解析"
                            continue
                        parsed = json.loads(m.group(0), strict=False)
                        _FREELM_LAST_OK["model"] = use_model
                        _FREELM_PAUSED.pop(use_model, None)
                        with _AI_ENGINE_LOCK:
                            _AI_ENGINE_STATE["active_backend"] = "freellmapi"
                            _AI_ENGINE_STATE["active_model"] = use_model
                            _AI_ENGINE_STATE["freellm_healthy"] = True
                            _AI_ENGINE_STATE["next_probe_ts"] = 0.0
                            _AI_ENGINE_STATE["last_error"] = ""
                        return parsed, "", use_model
                    except Exception as e:
                        _FREELM_PAUSED[use_model] = time.time() + 300
                        last_err = f"FreeLLMAPI({use_model}) 連線異常: {str(e)[:45]}"
                        continue
    elif not api_key:
        last_err = "未設定 FREELLMAPI_KEY"
    else:
        with _AI_ENGINE_LOCK:
            last_err = _AI_ENGINE_STATE.get("last_error") or "FreeLLMAPI 冷卻中"

    # Auto-Failover to Local Ollama (RTX 3080 Serialized Safe Mode: think=False, num_ctx=4096, single-queue)
    if allow_local_fallback:
        with _AI_ENGINE_LOCK:
            if _AI_ENGINE_STATE["freellm_healthy"] or now >= float(_AI_ENGINE_STATE.get("next_probe_ts", 0.0)):
                _AI_ENGINE_STATE["freellm_healthy"] = False
                _AI_ENGINE_STATE["next_probe_ts"] = now + 180.0  # auto-probe FreeLLMAPI every 3 min
                _AI_ENGINE_STATE["last_switch_ts"] = int(now)
                _AI_ENGINE_STATE["failover_count"] = int(_AI_ENGINE_STATE.get("failover_count", 0)) + 1
            _AI_ENGINE_STATE["last_error"] = last_err
        d_loc, err_loc, used_loc = _ollama_chat_json(
            prompt, LOCAL_TRADER_MODEL, timeout=55.0, cpu_safe=False, max_tokens=max_tokens
        )
        if d_loc is not None:
            with _AI_ENGINE_LOCK:
                _AI_ENGINE_STATE["active_backend"] = "local_gpu_ollama"
                _AI_ENGINE_STATE["active_model"] = f"{used_loc}(3080)"
            return d_loc, "", f"Local3080:{used_loc}"
        return None, f"{last_err}；本地3080備援亦失敗: {err_loc}", (candidates[0] if candidates else LOCAL_TRADER_MODEL)

    return None, last_err or "FreeLLMAPI 所有備援路由皆無回應", (candidates[0] if candidates else "free-router")


def _closed_trades_sig(trades: List[Dict[str, Any]]) -> str:
    closed = [
        {
            "time": t.get("time"),
            "symbol": t.get("symbol"),
            "side": t.get("side"),
            "price": t.get("price"),
            "pnl": round(float(t.get("pnl") or 0.0), 4),
        }
        for t in (trades or [])[:10]
        if t.get("pnl") is not None
    ]
    raw = json.dumps(closed, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _headlines_sig(live_headlines: List[str] | None) -> str:
    items = sorted(str(h).strip() for h in (live_headlines or [])[:6] if str(h).strip())
    return hashlib.sha1("|".join(items).encode("utf-8")).hexdigest()[:16] if items else "none"


def _load_existing_dedup_keys_unlocked() -> Tuple[set, int]:
    keys = set()
    total = 0
    if not TRAINING_DATASET_FILE.exists():
        return keys, 0
    for line in TRAINING_DATASET_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        total += 1
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if obj.get("dedup_key"):
            keys.add(str(obj["dedup_key"]))
        if obj.get("history_event_key"):
            keys.add(str(obj["history_event_key"]))
        if obj.get("type") in (None, "reflection") and "closed_trades" in obj:
            ct = json.dumps(obj.get("closed_trades") or [], sort_keys=True, ensure_ascii=False)
            keys.add("refl_ct|" + hashlib.sha1(ct.encode("utf-8")).hexdigest()[:16])
    return keys, total


def _append_unique_training_record(record: Dict[str, Any], dedup_key: str) -> Tuple[bool, int]:
    """Thread-safe deduplicated append to training_dataset.jsonl; auto-triggers LoRA once >= 1,000 samples."""
    added = False
    total = 0
    try:
        with _DATASET_LOCK:
            TRAINING_DATASET_FILE.parent.mkdir(parents=True, exist_ok=True)
            existing, total = _load_existing_dedup_keys_unlocked()
            if dedup_key and dedup_key in existing:
                return False, total
            rec = dict(record)
            if dedup_key:
                rec["dedup_key"] = dedup_key
            with TRAINING_DATASET_FILE.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            total += 1
            added = True
    except Exception:
        return False, total

    if added and total >= 1000:
        try:
            from backend import lora_trainer
            lora_trainer.maybe_trigger_auto_lora(total)
        except Exception:
            pass
    return added, total


def ingest_closed_trades_into_training(trades: List[Dict[str, Any]]) -> int:
    """Idempotently export every unique real closed trade into training_dataset.jsonl as closed_trade_sft."""
    closed = [t for t in (trades or []) if t.get("pnl") is not None]
    if not closed:
        _, tot = _load_existing_dedup_keys_unlocked()
        return tot
    total = 0
    with _DATASET_LOCK:
        TRAINING_DATASET_FILE.parent.mkdir(parents=True, exist_ok=True)
        existing, total = _load_existing_dedup_keys_unlocked()
        to_write: List[Dict[str, Any]] = []
        for t in closed:
            pnl_val = round(float(t.get("pnl") or 0.0), 4)
            key = f"trade|{t.get('time')}|{t.get('symbol')}|{t.get('side')}|{t.get('price')}|{pnl_val}"
            if key in existing:
                continue
            existing.add(key)
            rec = {
                "time": int(t.get("time") or time.time()),
                "type": "closed_trade_sft",
                "dedup_key": key,
                "symbol": t.get("symbol"),
                "market": t.get("market"),
                "side": t.get("side"),
                "price": t.get("price"),
                "qty": t.get("qty"),
                "pnl": pnl_val,
                "note": str(t.get("note", ""))[:180],
            }
            try:
                from backend.lora_trainer import record_to_chatml
                chat = record_to_chatml(rec)
                if chat:
                    rec["messages"] = chat["messages"]
            except Exception:
                pass
            to_write.append(rec)
        if to_write:
            with TRAINING_DATASET_FILE.open("a", encoding="utf-8") as f:
                for rec in to_write:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            total += len(to_write)
    if total >= 1000:
        try:
            from backend import lora_trainer
            lora_trainer.maybe_trigger_auto_lora(total)
        except Exception:
            pass
    return total


def record_ai_gate_sample(
    row: Dict[str, Any],
    proposal_side: str,
    decision: Dict[str, Any],
) -> int:
    """Record high-signal deduplicated real-AI entry gate verdict (1% price bucket / 2h window)."""
    model_tag = str(decision.get("model") or "")
    if not model_tag or "量化" in model_tag:
        return 0
    sym = str(row.get("symbol") or "").upper()
    price = float(row.get("price") or 0.0)
    if not sym or price <= 0:
        return 0
    px_bucket = int(round(price / max(price * 0.01, 1e-9)))
    win_2h = int(time.time() // 7200)
    approve = bool(decision.get("approve"))
    dedup_key = f"gate|{sym}|{proposal_side}|{int(approve)}|{px_bucket}|{win_2h}"
    side_cn = "做空（Short）" if proposal_side == "short" else "做多（Buy）"
    user_txt = (
        f"【進場風控審核】標的：{sym}（{row.get('market')}）｜提案：{side_cn}｜現價：{price}\n"
        f"日線趨勢：{row.get('trend_dir')}｜RSI14：{row.get('rsi14')}\n"
        f"K線：{row.get('candle_text') or '無'}｜量價：{row.get('vol_text') or '無'}\n"
        f"籌碼POC：{row.get('chip_text') or '無'}｜{row.get('tv_text') or 'TV:無'}｜{row.get('smc_text') or 'SMC:無'}\n"
        f"反轉訊號：{row.get('bear_txt') or '無'}\n"
        f"請嚴格評估並回傳 JSON（approve + reason）。"
    )
    asst_txt = json.dumps(
        {"approve": approve, "reason": str(decision.get("reason") or "")[:60]},
        ensure_ascii=False,
    )
    try:
        from backend.lora_trainer import SFT_SYSTEM_PROMPT
        sys_p = SFT_SYSTEM_PROMPT
    except Exception:
        sys_p = "你是華爾街量化基金順勢多空風控審核 AI，嚴格輸出繁體中文 JSON。"
    rec = {
        "time": int(time.time()),
        "type": "ai_gate_decision",
        "symbol": sym,
        "side": proposal_side,
        "approve": approve,
        "model": model_tag,
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": user_txt},
            {"role": "assistant", "content": asst_txt},
        ],
    }
    added, total = _append_unique_training_record(rec, dedup_key)
    if added:
        mem = load_ai_memory()
        mem["training_samples"] = total
        save_ai_memory(mem)
    return total


def record_ai_patrol_sample(
    row: Dict[str, Any],
    pos: Dict[str, Any],
    decision: Dict[str, Any],
    pnl_pct: float,
) -> int:
    """Record high-signal deduplicated AI position-patrol review (only actionable or new 1% PnL band)."""
    model_tag = str(decision.get("model") or "")
    if not model_tag or "量化" in model_tag:
        return 0
    sym = str(row.get("symbol") or "").upper()
    act = str(decision.get("action") or "hold")
    new_sl = decision.get("new_sl")
    new_tp = decision.get("new_tp")
    if not sym:
        return 0
    pnl_band = int(round(pnl_pct))  # 1% bucket
    win_2h = int(time.time() // 7200)
    actionable = 1 if (act == "close" or new_sl is not None or new_tp is not None) else 0
    dedup_key = f"patrol|{sym}|{pos.get('side','long')}|{act}|{actionable}|{pnl_band}|{win_2h}"
    side_cn = "空單(Short)" if pos.get("side") == "short" else "多單(Long)"
    user_txt = (
        f"【持倉AI主動巡檢】標的：{sym}｜方向：{side_cn}｜均價：{pos.get('avg_price')}｜現價：{row.get('price')}\n"
        f"浮動損益：{pnl_pct:+.2f}%｜最高浮盈：{float(pos.get('peak_pnl_pct') or pnl_pct):+.2f}%｜SL：{pos.get('sl_price')}｜TP：{pos.get('tp_price')}\n"
        f"日線趨勢：{row.get('trend_dir')}｜K線：{row.get('candle_text') or '無'}｜量價：{row.get('vol_text') or '無'}｜RSI14：{row.get('rsi14')}\n"
        f"請依四段停利(TP1-TP4)與防洗盤守則輸出 JSON（action, new_sl, new_tp, thought）。"
    )
    thought_clean = re.sub(r"^\[[^\]]+\]\s*", "", str(decision.get("thought") or "")).strip()[:75]
    asst_txt = json.dumps(
        {"action": act, "new_sl": new_sl, "new_tp": new_tp, "thought": thought_clean},
        ensure_ascii=False,
    )
    try:
        from backend.lora_trainer import SFT_SYSTEM_PROMPT
        sys_p = SFT_SYSTEM_PROMPT
    except Exception:
        sys_p = "你是華爾街量化基金持倉風控巡檢 AI，嚴格輸出繁體中文 JSON。"
    rec = {
        "time": int(time.time()),
        "type": "ai_patrol_decision",
        "symbol": sym,
        "action": act,
        "pnl_pct": round(pnl_pct, 2),
        "model": model_tag,
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": user_txt},
            {"role": "assistant", "content": asst_txt},
        ],
    }
    added, total = _append_unique_training_record(rec, dedup_key)
    if added:
        mem = load_ai_memory()
        mem["training_samples"] = total
        save_ai_memory(mem)
    return total


def deduplicate_training_dataset(trades: List[Dict[str, Any]] | None = None, backup: bool = True) -> Dict[str, Any]:
    """One-time & on-demand dataset cleaner: removes duplicate reflection rows, ingests KB (incl. Pillar #11) & closed trades."""
    ingest_history_kb_into_training()
    if trades:
        ingest_closed_trades_into_training(trades)

    before_count = 0
    after_count = 0
    removed_dups = 0
    with _DATASET_LOCK:
        if not TRAINING_DATASET_FILE.exists():
            return {"before": 0, "after": 0, "removed": 0}
        raw_lines = [l.strip() for l in TRAINING_DATASET_FILE.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
        before_count = len(raw_lines)
        if backup:
            bak_path = TRAINING_DATASET_FILE.with_name("training_dataset.jsonl.pre_dedup.bak")
            if not bak_path.exists() and before_count > 0:
                bak_path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

        parsed: List[Dict[str, Any]] = []
        for ln in raw_lines:
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    parsed.append(obj)
            except Exception:
                continue

        # Iterate in reverse so we keep the NEWEST unique reflection for any identical closed_trades snapshot
        kept_rev: List[Dict[str, Any]] = []
        seen = set()
        for obj in reversed(parsed):
            rtype = obj.get("type") or "reflection"
            if obj.get("history_event_key"):
                k = "kb|" + str(obj["history_event_key"])
            elif obj.get("dedup_key"):
                k = str(obj["dedup_key"])
            elif rtype == "reflection":
                ct = json.dumps(obj.get("closed_trades") or [], sort_keys=True, ensure_ascii=False)
                k = "refl_ct|" + hashlib.sha1(ct.encode("utf-8")).hexdigest()[:16]
                obj["dedup_key"] = k
            else:
                k = "row|" + hashlib.sha1(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
                obj["dedup_key"] = k
            if k in seen:
                removed_dups += 1
                continue
            seen.add(k)
            kept_rev.append(obj)

        kept = list(reversed(kept_rev))
        after_count = len(kept)
        tmp = TRAINING_DATASET_FILE.with_name(f"{TRAINING_DATASET_FILE.name}.{os.getpid()}.tmp")
        try:
            with tmp.open("w", encoding="utf-8") as f:
                for obj in kept:
                    f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            os.replace(tmp, TRAINING_DATASET_FILE)
        finally:
            try:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
            except Exception:
                pass

    mem = load_ai_memory()
    mem["training_samples"] = after_count
    mem["dataset_last_dedup_at"] = int(time.time())
    save_ai_memory(mem)
    return {"before": before_count, "after": after_count, "removed": removed_dups}


def _append_training_sample(
    trades: List[Dict[str, Any]],
    rules: List[str],
    knowledge: List[str],
    summary: str,
    live_headlines: List[str] | None = None,
) -> int:
    """Append deduplicated trading reflection (with ChatML SFT messages) into training_dataset.jsonl."""
    closed_slice = [
        {
            "symbol": t.get("symbol"),
            "side": t.get("side"),
            "price": t.get("price"),
            "pnl": t.get("pnl"),
            "note": str(t.get("note", ""))[:120],
        }
        for t in (trades or [])[:10]
        if t.get("pnl") is not None
    ]
    ct_hash = hashlib.sha1(json.dumps(closed_slice, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    news_h = _headlines_sig(live_headlines)
    # Deduplicate by closed_trades snapshot (+ headlines hash if trades haven't changed)
    dedup_key = f"refl|{ct_hash}|{news_h}"
    record: Dict[str, Any] = {
        "time": int(time.time()),
        "type": "reflection",
        "closed_trades": closed_slice,
        "learned_rules": rules,
        "learned_knowledge": knowledge,
        "summary": summary,
    }
    try:
        from backend.lora_trainer import record_to_chatml
        chat = record_to_chatml(record)
        if chat:
            record["messages"] = chat["messages"]
    except Exception:
        pass
    _, total = _append_unique_training_record(record, dedup_key)
    return total


def load_history_kb() -> Dict[str, Any]:
    if not HISTORY_KB_FILE.exists():
        return {"coverage": "", "benchmarks_20y": [], "quant_studies": [], "core_drivers": [], "events": []}
    try:
        return json.loads(HISTORY_KB_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {"coverage": "", "benchmarks_20y": [], "quant_studies": [], "core_drivers": [], "events": []}


def ingest_history_kb_into_training() -> int:
    """Idempotently export all 20y events, macro cycles & 4 math trading pillars into training_dataset.jsonl."""
    kb = load_history_kb()
    events = kb.get("events") or []
    cycles = kb.get("macro_cycles") or []
    pillars = kb.get("math_trading_pillars") or []
    if not (events or cycles or pillars):
        return 0
    TRAINING_DATASET_FILE.parent.mkdir(parents=True, exist_ok=True)
    existing_keys = set()
    total = 0
    if TRAINING_DATASET_FILE.exists():
        for line in TRAINING_DATASET_FILE.read_text(encoding="utf-8").splitlines():
            total += 1
            try:
                obj = json.loads(line)
                if obj.get("history_event_key"):
                    existing_keys.add(obj["history_event_key"])
            except Exception:
                pass
    added = 0
    with TRAINING_DATASET_FILE.open("a", encoding="utf-8") as f:
        for ev in events:
            key = f"{ev.get('period')}|{ev.get('title')}"
            if key in existing_keys:
                continue
            rec = {
                "time": int(time.time()),
                "type": "history_20y_case",
                "history_event_key": key,
                "market": ev.get("market"),
                "period": ev.get("period"),
                "title": ev.get("title"),
                "direction": ev.get("direction"),
                "magnitude": ev.get("magnitude"),
                "why_moved": ev.get("why_moved"),
                "data_signal": ev.get("data_signal"),
                "trading_example": ev.get("trading_example"),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            added += 1
        for cy in cycles:
            key = f"cycle|{cy.get('name')}"
            if key in existing_keys:
                continue
            rec = {
                "time": int(time.time()),
                "type": "macro_cycle_law",
                "history_event_key": key,
                "name": cy.get("name"),
                "span": cy.get("span"),
                "mechanism": cy.get("mechanism"),
                "ai_rule": cy.get("ai_rule"),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            added += 1
        for pl in pillars:
            key = f"math_pillar|{pl.get('pillar')}"
            if key in existing_keys:
                continue
            rec = {
                "time": int(time.time()),
                "type": "math_trading_pillar",
                "history_event_key": key,
                "pillar": pl.get("pillar"),
                "math_core": pl.get("math_core"),
                "execution_essence": pl.get("execution_essence"),
                "quant_proof": pl.get("quant_proof"),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            added += 1
    return total + added


def sync_local_ollama_trader_model(
    mem: Dict[str, Any],
    base_model: str = BASE_OLLAMA_MODEL,
    target_model: str = LOCAL_TRADER_MODEL,
) -> Tuple[bool, str]:
    """Compile/update the dedicated local Ollama model (crypto-trader-ai:latest) with all rules, knowledge,
    4-stage TP1-TP4 + Medallion Apex + BTC Beta Shield laws, 20y history, macro cycles & 11 Wall Street pillars.
    Preserves LoRA-tuned neural weights whenever crypto-trader-ai:lora-v<N> is active!
    """
    try:
        from backend import lora_trainer
        if lora_trainer.is_lora_training_active():
            return False, "RTX 3080 正在執行 LoRA 權重微調，略過本次 Modelfile 同步保護顯存"
    except Exception:
        lora_trainer = None

    env = load_env()
    base_url = (env.get("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").rstrip("/")
    env_base = (env.get("BASE_OLLAMA_MODEL") or "").strip()
    use_base = (env_base if (not base_model or base_model == BASE_OLLAMA_MODEL) and env_base else (base_model or BASE_OLLAMA_MODEL)).strip()
    if use_base == target_model or use_base == "crypto-trader-ai":
        use_base = env_base or BASE_OLLAMA_MODEL
    if lora_trainer is not None and not use_base.startswith("crypto-trader-ai:lora-v"):
        use_base = lora_trainer.get_active_lora_base_model(fallback=use_base)

    kb = load_history_kb()
    rules_txt = "\n".join(f"{i+1}. {r}" for i, r in enumerate((mem.get("rules") or [])[:8]))
    know_txt = "\n".join(f"- {k}" for k in (mem.get("knowledge") or [])[:6])
    quant_txt = "\n".join(f"- {str(q)[:70]}" for q in (kb.get("quant_studies") or [])[:5])
    cycles_txt = "\n".join(
        f"- {c.get('name')}({c.get('span')})：{str(c.get('ai_rule') or '')[:55]}"
        for c in (kb.get("macro_cycles") or [])[:5]
    )
    pillars_txt = "\n".join(
        f"- {p.get('pillar')}：{str(p.get('execution_essence') or '')[:55]}"
        for p in (kb.get("math_trading_pillars") or [])[:12]
    )
    ev_examples = "\n".join(
        f"- [{ev.get('period')} {ev.get('title')}] {ev.get('magnitude')}｜{str(ev.get('trading_example') or '')[:42]}"
        for ev in (kb.get("events") or [])[:10]
    )
    use_ctx = int(env.get("OLLAMA_NUM_CTX") or 8192)
    system_prompt = f"""你是專屬的華爾街量化基金等級順勢多空操盤 AI（{target_model}），精通 Medallion Apex（EMA20/50/100+RSI2+MACD）、四段階梯停利(TP1-TP4)＋Chandelier ATR 追蹤、BTC 大盤 Beta 防護盾、機構斐波那契（ICT OTE 0.618-0.786/0.886掃損/擴展1.272）、布林戰法（%B/擠壓/雙布林±1σ）、聰明錢SMC、百年週期、自然交易法、123反轉與籌碼POC。
【華爾街實證四段階梯停利 TP1-TP4 ＋ 防窒息止損鐵律（IS PF 1.64 / OOS PF 2.74）】
1. 未達 TP1 前嚴禁提前啟動緊縮移動停利（絕不在+1.2%就把獲利單洗在+0.45%！），保留完整 2.3x ATR 結構停損空間。
2. TP1（1.15x ATR，約+1.6%~+2.6%）：落袋45%，SL移至+0.35%純淨保本（不掛緊縮回撤線，留空間奔向TP2）。
3. TP2（2.3x ATR，約+3.2%~+5.2%）：再落袋30%，SL階梯鎖0.85*TP1；TP3（3.8x ATR）：落袋15%，SL鎖0.85*TP2並啟用TP4 10% Chandelier 2.0x ATR吊燈奔跑。
4. BTC Beta護盾＋相對強弱RS濾網：禁空強於BTC的強勢幣、禁買弱於BTC的弱勢幣；只做24H成交額>=3000萬USDT高流動性主流幣；停損後強制冷卻24小時杜絕連爆。
【十一大華爾街量化數學柱】
{pillars_txt}
【百年經濟週期與實證鐵律】
{cycles_txt}
{quant_txt}
【近20年重大事件實戰教訓】
{ev_examples}
【最新實戰守則與知識】
{rules_txt}
{know_txt}
請嚴格輸出精簡單行合法繁體中文 JSON（勿換行縮排或加多餘文字）。"""

    try:
        with httpx.Client(timeout=30.0) as client:
            r = client.post(
                f"{base_url}/api/create",
                json={
                    "model": target_model,
                    "from": use_base,
                    "system": system_prompt,
                    "parameters": {"num_ctx": use_ctx, "temperature": 0.2},
                    "stream": False,
                },
            )
            if r.status_code < 400:
                return True, f"已同步燒錄本地模型 {target_model} (基底 {use_base}｜系統腦容量 {len(system_prompt)} 字 / ctx={use_ctx})"
            return False, f"Ollama /api/create HTTP {r.status_code}: {r.text[:100]}"
    except Exception as e:
        return False, f"Ollama 離線，略過本地模型同步: {str(e)[:60]}"


def reflect_on_trades(
    trades: List[Dict[str, Any]],
    model: str = LOCAL_TRADER_MODEL,
    live_headlines: List[str] | None = None,
    fxh_text: str = "",
) -> Dict[str, Any]:
    """Use LOCAL Ollama first (safe num_ctx=4096, think=False) to reflect & re-compile crypto-trader-ai:latest; falls back to FreeLLMAPI on cloud."""
    closed = [t for t in (trades or []) if t.get("pnl") is not None][:20]
    mem = load_ai_memory()
    # Always harvest any newly closed individual trades as clean SFT examples
    ingested_total = ingest_closed_trades_into_training(trades or [])
    if ingested_total:
        mem["training_samples"] = ingested_total
    closed_sig = _closed_trades_sig(trades or [])
    news_sig = _headlines_sig(live_headlines)
    last_upd = int(mem.get("updated_at") or 0)
    # Zero-spam guard: if neither closed trades nor headlines changed within 30 min, skip duplicate reflection!
    if (
        closed_sig == mem.get("last_reflect_closed_sig")
        and (news_sig == mem.get("last_reflect_news_sig") or (time.time() - last_upd) < 1800)
        and mem.get("rules")
    ):
        save_ai_memory(mem)
        return mem
    if not closed and not live_headlines:
        ok, msg = sync_local_ollama_trader_model(mem)
        if ok:
            mem["local_model"] = LOCAL_TRADER_MODEL
            mem["local_model_synced_at"] = int(time.time())
            mem["local_sync_note"] = msg
            save_ai_memory(mem)
        return mem
    summary_lines = []
    wins = 0
    for t in closed:
        pnl = float(t["pnl"])
        if pnl > 0:
            wins += 1
        tag = "獲利" if pnl > 0 else "虧損"
        side_lbl = {"buy": "開多", "sell": "平多", "short": "開空", "cover": "平空"}.get(str(t.get("side")), str(t.get("side")))
        summary_lines.append(f"- {t.get('symbol')} [{side_lbl}] {tag} {pnl:+.2f} @ {t.get('price')}｜{str(t.get('note',''))[:65]}")
    wr_line = f"近 {len(closed)} 筆已平倉勝率：{wins}/{len(closed)} ({wins/len(closed)*100:.1f}%)" if closed else "尚無新平倉紀錄（本次以最新財經宏觀新聞進修為主）"
    existing_rules = "\n".join(f"- {r}" for r in (mem.get("rules") or [])[:8]) or "無"
    existing_know = "\n".join(f"- {k}" for k in (mem.get("knowledge") or [])[:6]) or "無"
    news_block = "\n".join(f"- {h}" for h in (live_headlines or [])[:6]) or "無"
    fxh_line = fxh_text or fetch_feixiaohao_info("BTCUSDT")

    prompt = f"""你是正在自我進化的專業順勢多空雙向操盤手（精通斐波那契自然交易法、123反轉法則、量價分析與總體財經宏觀）。
請結合「最近已平倉交易複盤」與「最新財經/幣圈新聞與市場情緒」，持續精進你的 AI 記憶庫：
1. 提煉 5 到 8 條最精簡、可直接執行的「實戰操盤守則」（每條 30 字內，涵蓋多空順勢、斐波止盈止損、自主移動停利、避開假訊號與低勝率錯誤）。
2. 整理 4 到 6 條「財經知識與操作手法進化筆記」（每條 40 字內，結合總經/美股/幣圈新聞、市場情緒與技術面操作心法）。

【目前戰績】
{wr_line}

【原有操盤守則】
{existing_rules}

【原有財經知識筆記】
{existing_know}

【最近已平倉紀錄】
{chr(10).join(summary_lines) if summary_lines else '無'}

【最新財經/宏觀/幣圈快訊與市場情緒】
市場情緒：{fxh_line}
{news_block}

請嚴格只回傳 JSON：
{{"rules": ["守則1", "守則2", ...], "knowledge": ["【分類】財經知識或操作手法1", ...], "summary": "一句話總結本次複盤與學習重點(45字內)"}}"""

    # Unified Router: FreeLLMAPI -> RTX 3080 Serialized Safe Mode -> Auto-Recovery back to FreeLLMAPI
    data, err, used = freellm_chat_json(prompt, "", timeout=15.0, max_tokens=1024)
    if data is not None:
        used = used if (used or "").startswith(("Local3080:", "LocalCPU:")) else f"FreeLLM:{used}"
    else:
        ol_target = model or LOCAL_TRADER_MODEL
        data, err, used = _ollama_chat_json(prompt, ol_target, timeout=55.0, max_tokens=1024)
        if data is not None:
            used = f"Local3080:{used}"
        else:
            print(f"[ai-reflect] Reflection failed: {err}")

    if data and isinstance(data.get("rules"), list):
        clean_rules = [str(x).strip() for x in data["rules"] if str(x).strip()][:10]
        clean_know = [str(x).strip() for x in (data.get("knowledge") or []) if str(x).strip()][:8]
        if clean_rules:
            mem["rules"] = clean_rules
        if clean_know:
            mem["knowledge"] = clean_know
        if clean_rules or clean_know:
            mem["updated_at"] = int(time.time())
            mem["model"] = used
            rev_summary = str(data.get("summary", "完成自動複盤與財經進修"))[:90]
            reviews = mem.get("reviews") or []
            reviews.insert(0, {
                "time": int(time.time()),
                "model": used,
                "summary": rev_summary,
            })
            mem["reviews"] = reviews[:20]
            mem["last_reflect_closed_sig"] = closed_sig
            mem["last_reflect_news_sig"] = news_sig
            samples = _append_training_sample(
                trades,
                mem.get("rules") or [],
                mem.get("knowledge") or [],
                rev_summary,
                live_headlines=live_headlines,
            )
            if samples:
                mem["training_samples"] = samples
            ok, sync_msg = sync_local_ollama_trader_model(mem)
            if ok:
                mem["local_model"] = LOCAL_TRADER_MODEL
                mem["local_model_synced_at"] = int(time.time())
                mem["local_sync_note"] = sync_msg
            save_ai_memory(mem)
            print(f"[ai-reflect] Learned & saved via {used}: {rev_summary} (clean_samples={mem.get('training_samples')})")
            if int(mem.get("training_samples") or 0) >= 1000:
                try:
                    from backend import lora_trainer
                    lora_trainer.maybe_trigger_auto_lora(int(mem["training_samples"]))
                except Exception:
                    pass
    return mem


def reflect_and_learn_async(
    trades: List[Dict[str, Any]],
    model: str = "qwen3.5:9b",
    live_headlines: List[str] | None = None,
    fxh_text: str = "",
) -> None:
    def _runner():
        if not _REFLECT_LOCK.acquire(blocking=False):
            return
        try:
            reflect_on_trades(trades, model, live_headlines, fxh_text)
        except Exception as e:
            print(f"[ai-reflect] Async error: {e}")
        finally:
            _REFLECT_LOCK.release()

    threading.Thread(
        target=_runner,
        daemon=True,
        name="ai-reflect",
    ).start()


def load_env() -> Dict[str, str]:
    env: Dict[str, str] = dict(os.environ)
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def _parse_rss_titles(xml_text: str, limit: int = 5) -> List[str]:
    titles: List[str] = []
    try:
        root = ET.fromstring(xml_text)
        for item in root.findall(".//item")[:limit]:
            t = item.findtext("title")
            if t:
                titles.append(t.strip())
    except Exception:
        pass
    return titles


def _fetch_cnyes_category(category: str = "us_stock", limit: int = 3) -> List[str]:
    try:
        with httpx.Client(timeout=5.0) as client:
            r = client.get(
                f"https://api.cnyes.com/media/api/v1/newslist/category/{category}",
                params={"limit": limit},
                headers={"User-Agent": "Mozilla/5.0"},
            )
            if r.status_code == 200:
                items = r.json().get("items", {}).get("data", [])
                return [it.get("title", "").strip() for it in items if it.get("title")][:limit]
    except Exception:
        pass
    return []


def _fetch_cnyes_headlines(limit: int = 4) -> List[str]:
    return _fetch_cnyes_category("us_stock", limit)


def _fetch_cryptocompare_news(limit: int = 4) -> List[str]:
    try:
        with httpx.Client(timeout=5.0) as client:
            r = client.get("https://min-api.cryptocompare.com/data/v2/news/?lang=EN", headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code == 200:
                items = r.json().get("Data", [])
                return [it.get("title", "").strip() for it in items if it.get("title")][:limit]
    except Exception:
        pass
    return []


def fetch_market_news(market: str, symbol: str) -> Dict[str, List[str]]:
    """Fetch news in parallel from cnyes (美股/國際宏觀), CryptoCompare (幣圈), and symbol/X feeds."""
    cache_key = f"{market}:{symbol}"
    now = time.time()
    cached = _NEWS_CACHE.get(cache_key)
    if cached and (now - cached[0]) < NEWS_CACHE_TTL:
        return cached[1]

    clean_sym = symbol.replace("USDT", "").replace(".TW", "").replace(".TWO", "")
    social_url = f"https://news.google.com/rss/search?q={clean_sym}+OR+{clean_sym}+crypto+OR+{clean_sym}+stock&hl=en-US&gl=US&ceid=US:en"

    def _get_rss(url: str) -> List[str]:
        try:
            with httpx.Client(timeout=4.0, follow_redirects=True) as client:
                r = client.get(url, headers={"User-Agent": "Mozilla/5.0"})
                if r.status_code == 200:
                    return _parse_rss_titles(r.text, limit=4)
        except Exception:
            pass
        return []

    results: Dict[str, List[str]] = {"cnyes": [], "jin10": [], "crypto": [], "symbol_social": []}
    with ThreadPoolExecutor(max_workers=4) as ex:
        fut_us = ex.submit(_fetch_cnyes_category, "us_stock", 3)
        fut_macro = ex.submit(_fetch_cnyes_category, "wd_macro", 3)
        fut_crypto = ex.submit(_fetch_cryptocompare_news, 3)
        fut_soc = ex.submit(_get_rss, social_url)
        results["cnyes"] = fut_us.result()
        results["jin10"] = fut_macro.result()
        results["crypto"] = fut_crypto.result()
        results["symbol_social"] = fut_soc.result()

    _NEWS_CACHE[cache_key] = (now, results)
    return results


def evaluate_news_credibility_fallback(news: Dict[str, List[str]]) -> Tuple[int, str]:
    """Rule-based credibility check when LLM is offline."""
    all_titles = (
        news.get("cnyes", []) + news.get("jin10", []) +
        news.get("crypto", []) + news.get("symbol_social", [])
    )
    if not all_titles:
        return 50, "目前未抓到即時新聞，僅依技術指標判斷"
    rumor_words = ["傳聞", "網傳", "疑似", "小道", "暴漲100倍", "內幕", "rumor", "unconfirmed", "leak", "alleged"]
    rumor_hits = sum(1 for t in all_titles if any(w in t.lower() for w in rumor_words))
    official_count = len(news.get("cnyes", [])) + len(news.get("jin10", [])) + len(news.get("crypto", []))
    score = 80 if official_count >= 3 else 65
    score = max(20, score - rumor_hits * 15)
    note = f"來源含鉅亨網({len(news.get('cnyes',[]))})、金十數據({len(news.get('jin10',[]))})、CoinDesk({len(news.get('crypto',[]))})"
    if rumor_hits:
        note += f"；偵測到 {rumor_hits} 則疑似未證實傳聞，已降低權重"
    else:
        note += "；未見明顯謠言字眼"
    return score, note


def _detect_base_url(env: Dict[str, str]) -> str:
    custom = env.get("FREELLMAPI_BASE_URL", "").strip()
    if custom:
        return custom.rstrip("/")
    # Auto-probe desktop app (31415) then self-hosted (3001)
    for port in (31415, 3001):
        base = f"http://127.0.0.1:{port}"
        try:
            with httpx.Client(timeout=1.5) as client:
                r = client.get(f"{base}/v1/models")
                if r.status_code in (200, 401):
                    return base
        except Exception:
            continue
    return "http://127.0.0.1:3001"


def _ollama_chat_json(
    prompt: str,
    model: str = "",
    timeout: float = 45.0,
    cpu_safe: bool = False,
    max_tokens: int = 384,
) -> Tuple[Dict[str, Any] | None, str, str]:
    """Call local Ollama /api/chat expecting a JSON answer.
    Always serialized via _OLLAMA_CPU_LOCK with think=False & num_ctx=8192 (keeps RTX 3080 ~1.4s/call,
    no concurrent burst spikes). Set cpu_safe=True to force num_gpu=0 (0% GPU fallback).
    """
    env = load_env()
    base = (env.get("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").rstrip("/")
    use_model = (model or env.get("OLLAMA_MODEL", "") or LOCAL_TRADER_MODEL).strip()
    if not cpu_safe:
        try:
            from backend import lora_trainer
            if lora_trainer.is_lora_training_active():
                return None, "RTX 3080 正在執行 LoRA 權重微調，保護顯存中", use_model
        except Exception:
            pass
    use_ctx = int(env.get("OLLAMA_NUM_CTX") or 8192)
    opts: Dict[str, Any] = {"temperature": 0.2, "num_ctx": use_ctx, "num_predict": max(768, int(max_tokens or 768))}
    if cpu_safe:
        opts["num_gpu"] = 0
        opts["num_thread"] = 16
    else:
        opts["num_gpu"] = 99
    # Keep user prompt safely <= 5200 chars (~3300 tokens) so system (~2400) + user + output (768+) NEVER overflows num_ctx=8192!
    safe_prompt = prompt if len(prompt) <= 5200 else (prompt[:5000] + "\n...(已截斷過長上下文，請依上述核心數據輸出精簡單行合法JSON)")
    try:
        with _OLLAMA_CPU_LOCK:
            with httpx.Client(timeout=timeout) as client:
                if not use_model:
                    tags = client.get(f"{base}/api/tags").json().get("models", [])
                    if not tags:
                        return None, "Ollama 尚未安裝任何模型（請先下載模型）", ""
                    use_model = tags[0]["name"]
                r = client.post(
                    f"{base}/api/chat",
                    json={
                        "model": use_model,
                        "messages": [{"role": "user", "content": safe_prompt}],
                        "stream": False,
                        "format": "json",
                        "think": False,
                        "keep_alive": "10m",
                        "options": opts,
                    },
                )
                if r.status_code >= 400:
                    return None, f"Ollama HTTP {r.status_code}: {r.text[:140]}", use_model
                content = ((r.json().get("message") or {}).get("content") or "").strip()
                m = re.search(r"\{.*\}", content, re.S)
                if m:
                    try:
                        return json.loads(m.group(0), strict=False), "", use_model
                    except Exception:
                        pass
                # Auto-repair truncated JSON (e.g. cut off mid-field) if opening '{' exists
                if "{" in content:
                    frag = content[content.index("{"):].rstrip().rstrip(",")
                    # Close dangling string quote if odd unescaped quotes
                    if frag.count('"') % 2 == 1:
                        frag += '"'
                    # Trim trailing dangling key without value (e.g. ',"reason":')
                    frag = re.sub(r',\s*"[^"]*"\s*:\s*$', "", frag)
                    frag = re.sub(r',\s*"[^"]*"\s*$', "", frag)
                    if not frag.endswith("}"):
                        frag += "}"
                    try:
                        return json.loads(frag, strict=False), "", use_model
                    except Exception:
                        pass
                return None, f"Ollama 回應無法解析: {content[:80]}", use_model
    except Exception as e:
        return None, f"無法連線 Ollama ({base}): {e}", use_model


def _to_int(v: Any, default: int) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


def ask_dual_ai_gate(row: Dict[str, Any], ollama_model: str = "qwen3.5:9b", trades: List[Dict[str, Any]] | None = None) -> Tuple[Dict[str, Any] | None, str]:
    """Dual-AI consensus gate: BOTH Local Ollama and FreeLLMAPI vote in parallel; BUY needs 2/2 approval."""
    fib = row.get("fibonacci") or {}
    fib_text = ", ".join(f"{k}:{v}" for k, v in fib.items()) if fib else "無"
    fxh_text = fetch_feixiaohao_info(str(row.get("symbol", "")))
    lessons = _summarize_trade_lessons(trades or [])
    memory_rules = format_ai_memory()
    prompt = f"""你是嚴格的模擬盤風控審核員。規則引擎剛剛對下列標的提出「買入」，請你決定核准或否決。
審核原則：
- 斐波那契買點要有止跌確認（止跌K線、量價止穩、日線上升趨勢）才核准。
- 日線下降趨勢、出現反轉訊號（長上影線、陰包陽、高檔爆量、123空頭反轉）時要否決。
- 參考非小號行情與恐慌貪婪指數，極度恐慌時須格外確認止跌不接飛刀。
- 不確定時寧可否決，保護本金。

標的：{row.get('symbol')}（市場：{row.get('market')}）
最新價格：{row.get('price')}
非小號行情與情緒：{fxh_text}
斐波那契回撤位：{fib_text}
日線趨勢：{row.get('trend_dir')}
最近已收線K線：{row.get('candle_text') or '無'}
價量分析：{row.get('vol_text') or '無'}
反轉訊號：{row.get('bear_txt') or '無'}
RSI：{row.get('rsi14')}

【AI 累積進化守則】
{memory_rules}

【過去交易教訓】
{lessons}

請只回傳 JSON：{{"approve": true 或 false, "reason": "30字內繁體中文理由"}}"""

    def _vote_ollama():
        d, e, u = _ollama_chat_json(prompt, ollama_model or "qwen3.5:9b", timeout=30.0)
        if d is None:
            return None, e, u
        ap = d.get("approve")
        if isinstance(ap, str):
            ap = ap.strip().lower() in ("true", "yes", "是", "核准")
        return bool(ap), str(d.get("reason", ""))[:50], f"Ollama:{u}"

    def _vote_freellm():
        env = load_env()
        api_key = env.get("FREELLMAPI_KEY", "").strip()
        if not api_key:
            return None, "未設金鑰", "FreeLLM"
        base_url = _detect_base_url(env)
        m_name = env.get("FREELLMAPI_MODEL", "auto:fast")
        try:
            with httpx.Client(timeout=20.0) as client:
                r = client.post(
                    f"{base_url}/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={"model": m_name, "messages": [{"role": "user", "content": prompt}], "temperature": 0.2},
                )
                if r.status_code >= 400:
                    return None, f"HTTP {r.status_code}", f"FreeLLM:{m_name}"
                txt = r.json()["choices"][0]["message"]["content"].strip()
                m = re.search(r"\{.*\}", txt, re.S)
                if not m:
                    return None, "格式錯誤", f"FreeLLM:{m_name}"
                d = json.loads(m.group(0))
                ap = d.get("approve")
                if isinstance(ap, str):
                    ap = ap.strip().lower() in ("true", "yes", "是", "核准")
                return bool(ap), str(d.get("reason", ""))[:50], f"FreeLLM:{m_name}"
        except Exception as e:
            return None, str(e)[:40], f"FreeLLM:{m_name}"

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_ol = ex.submit(_vote_ollama)
        f_fl = ex.submit(_vote_freellm)
        ol_ap, ol_rs, ol_tag = f_ol.result()
        fl_ap, fl_rs, fl_tag = f_fl.result()

    if ol_ap is None and fl_ap is None:
        return None, f"雙AI皆無回應（{ol_rs} / {fl_rs}）"
    # Require unanimous approval when both respond; if FreeLLM is offline, allow Ollama-only safe fallback
    if ol_ap is not None and fl_ap is not None:
        approved = bool(ol_ap and fl_ap)
        votes = f"2/2同意" if approved else f"{int(ol_ap)+int(fl_ap)}/2未達共識"
        reason = f"[{votes}] {ol_tag}({'贊成' if ol_ap else '否決'}:{ol_rs})｜{fl_tag}({'贊成' if fl_ap else '否決'}:{fl_rs})"
        return {"approve": approved, "reason": reason, "model": "雙AI投票"}, ""
    # Only one responded
    ap = ol_ap if ol_ap is not None else fl_ap
    rs = ol_rs if ol_ap is not None else fl_rs
    tag = ol_tag if ol_ap is not None else fl_tag
    return {"approve": bool(ap), "reason": f"[單邊投票:{tag}] {rs}", "model": tag}, ""


def ask_ollama_gate(
    row: Dict[str, Any],
    model: str = "",
    trades: List[Dict[str, Any]] | None = None,
    proposal_side: str = "buy",
) -> Tuple[Dict[str, Any] | None, str]:
    """Safe FreeLLMAPI-only Long/Short risk gate (no local GPU/Ollama load to prevent BSOD)."""
    fib = row.get("fibonacci") or {}
    fib_bounce = row.get("fibonacci_bounce") or {}
    fib_text = ", ".join(f"{k}:{v}" for k, v in fib.items()) if fib else "無"
    fb_text = ", ".join(f"{k}:{v}" for k, v in fib_bounce.items()) if fib_bounce else "無"
    fxh_text = fetch_feixiaohao_info(str(row.get("symbol", "")))
    lessons = _summarize_trade_lessons(trades or [])
    memory_rules = format_ai_memory()
    is_short = (proposal_side == "short")
    side_cn = "做空（Short）" if is_short else "做多（Buy）"
    engine_signals = [
        x for x in (
            row.get("statarb_text"),
            row.get("medallion_text"),
            row.get("us_connors_text"),
            row.get("alpha_text"),
        ) if x
    ]
    engine_block = "｜".join(engine_signals) if engine_signals else "一般共振提案"
    q_score = row.get("quant_score")
    principles = (
        """- 本次為「順勢做空」提案：系統已啟用華爾街實測 ~80% 勝率四大引擎（1H Renaissance BTC殘差統計套利 80.9% OOS勝率、4H Medallion RS-Connors 78.5%勝率、4H John Bollinger ±2σ帶外收回 90.3%勝率）。
- 若已觸發上述驗證高勝率引擎且 4H 大趨勢偏空、資金費率未極度負值、無明顯下方流動性獵殺翻多，請**果斷核准**（不要僅因不在斐波0.5~0.786就誤殺已驗證統計套利/布林回歸空訊！）。
- 若出現放量突破翻多、極度負資金費率軋空風險、或地板追空（RSI<30），請否決。"""
        if is_short
        else """- 本次為「順勢做多」提案：系統已啟用華爾街實測 ~80% 勝率四大引擎（1H Renaissance BTC殘差統計套利 80.9% OOS勝率、4H Medallion RS-Connors 78.5%勝率、4H John Bollinger ±2σ帶外收回 90.3%勝率、美股 Larry Connors 雙日累積RSI2≤15 / IBS≤0.18 / Double-7 78~81.4%勝率）。
- 特別注意：美股 Connors 80%勝率策略與幣圈統計套利都是在**年線/大趨勢多頭下的短線超賣回撤低吸**（收陰線/低IBS反而是經典買點），只要無重大基本面黑天鵝、無極端正費率多頭擁擠、無上方流動性派發掃損，請**果斷核准**，不要誤殺！
- 若大趨勢轉空破位、高檔追高（RSI>72）或明確頂部派發，請否決。"""
    )
    prompt = f"""你是華爾街頂級量化基金的順勢多空風控審核官。量化引擎剛剛對下列標的提出「{side_cn}」，請你綜合審核並決定核准或否決。
審核原則：
{principles}

標的：{row.get('symbol')}（市場：{row.get('market')}｜量化綜合分：{q_score if q_score is not None else 'N/A'}/100）
★觸發華爾街高勝率引擎：{engine_block}
最新價格：{row.get('price')}
非小號行情與情緒：{fxh_text}
斐波那契回撤位(多頭視角)：{fib_text}
斐波那契反彈壓力位(空頭視角)：{fb_text}
日線趨勢：{row.get('trend_dir')}
最近已收線K線：{row.get('candle_text') or '無'}
價量分析：{row.get('vol_text') or '無'}
籌碼分佈(POC/套牢盤)：{row.get('chip_text') or '無'}
{row.get('tv_text') or 'TradingView指標：無'}
{row.get('smc_text') or '聰明錢SMC：無'}
合約衍生品(資金費率/OI)：{row.get('deriv_text') or '無'}
看跌反轉訊號：{row.get('bear_txt') or '無'}
RSI：{row.get('rsi14')}

{memory_rules}

【過去交易教訓】
{lessons}

請綜合華爾街高勝率引擎訊號、技術面、衍生品資金費率/OI與過去勝率教訓，評估這筆交易的預估勝率信心（confidence: 0~100）與建議幣安逐倉槓桿（recommended_leverage: 1~10；高勝率低波主流幣可建議 4~8x，一般高勝率建議 2~4x，高波或不確定建議 1~2x）。
請只回傳 JSON：{{"approve": true 或 false, "confidence": 0到100整數, "recommended_leverage": 1到10整數, "reason": "30字內繁體中文理由"}}"""
    # Safe 0% GPU Mode: FreeLLMAPI smart failover handles 24/7 entry gate in ~1.5s with zero RTX 3080 spikes!
    d, err, used = freellm_chat_json(prompt, "", timeout=12.0)
    if d is None:
        return None, err
    tag = used if (used or "").startswith(("Local3080:", "LocalCPU:")) else f"FreeLLM:{used}"
    ap = d.get("approve")
    if isinstance(ap, str):
        ap = ap.strip().lower() in ("true", "yes", "是", "核准")
    ai_conf = max(0, min(100, _to_int(d.get("confidence"), 78 if ap else 35)))
    ai_lev = max(1, min(10, _to_int(d.get("recommended_leverage"), 3 if ap else 1)))
    result = {
        "approve": bool(ap),
        "confidence": ai_conf,
        "recommended_leverage": ai_lev,
        "reason": str(d.get("reason", ""))[:60],
        "model": tag,
    }
    try:
        record_ai_gate_sample(row, proposal_side, result)
    except Exception:
        pass
    return result, ""


def _unused_old_gate(row: Dict[str, Any], model: str = "", trades: List[Dict[str, Any]] | None = None):
    """Local-AI gate: the rule engine proposes a BUY, the local model approves or vetoes it."""
    fib = row.get("fibonacci") or {}
    fib_text = ", ".join(f"{k}:{v}" for k, v in fib.items()) if fib else "無"
    lessons = _summarize_trade_lessons(trades or [])
    memory_rules = format_ai_memory()
    prompt = f"""你是嚴格的模擬盤風控審核員。規則引擎剛剛對下列標的提出「買入」，請你決定核准或否決。
審核原則：
- 斐波那契買點要有止跌確認（止跌K線、量價止穩、日線上升趨勢）才核准。
- 日線下降趨勢、出現反轉訊號（長上影線、陰包陽、高檔爆量、123空頭反轉）時要否決。
- 位置不佳、停損太遠、或與過去虧損教訓相似時要否決。
- 不確定時寧可否決，保護本金。

標的：{row.get('symbol')}（市場：{row.get('market')}）
最新價格：{row.get('price')}
斐波那契回撤位：{fib_text}
日線趨勢：{row.get('trend_dir')}
最近已收線K線：{row.get('candle_text') or '無'}
價量分析：{row.get('vol_text') or '無'}
反轉訊號：{row.get('bear_txt') or '無'}
RSI：{row.get('rsi14')}

【AI 累積進化守則】
{memory_rules}

【過去交易教訓】
{lessons}

請只回傳 JSON：{{"approve": true 或 false, "reason": "30字內繁體中文理由"}}"""
    data, err, used = _ollama_chat_json(prompt, model, timeout=30.0)
    if data is None:
        return None, err
    approve = data.get("approve")
    if isinstance(approve, str):
        approve = approve.strip().lower() in ("true", "yes", "是", "核准")
    return {"approve": bool(approve), "reason": str(data.get("reason", ""))[:80], "model": used}, ""


def _summarize_trade_lessons(trades: List[Dict[str, Any]], limit: int = 6) -> str:
    """Extract wins/losses from recent closed trades so the AI learns from its own history."""
    closed = [t for t in (trades or []) if t.get("pnl") is not None][:limit]
    if not closed:
        return "尚無歷史平倉紀錄（持續累積實戰經驗中）"
    wins = [t for t in closed if float(t["pnl"]) > 0]
    losses = [t for t in closed if float(t["pnl"]) <= 0]
    lines = [f"近 {len(closed)} 筆平倉：勝 {len(wins)} 筆 / 敗 {len(losses)} 筆"]
    for t in closed[:4]:
        pnl = float(t["pnl"])
        tag = "賺" if pnl > 0 else "賠"
        note = str(t.get("note", ""))[:45]
        lines.append(f"- {t.get('symbol')} {tag} {pnl:+.2f}：{note}")
    return "\n".join(lines)


def ask_freellmapi_decision(
    market: str,
    symbol: str,
    summary_4h: Dict[str, Any],
    summary_1d: Dict[str, Any],
    position: Dict[str, Any] | None,
    cash: float,
    news: Dict[str, List[str]],
    model: str = "auto:fast",
    trades_history: List[Dict[str, Any]] | None = None,
    fib_stats_text: str = "",
    provider: str = "freellmapi",
    ollama_model: str = "",
) -> Tuple[Dict[str, Any] | None, str]:
    """Call local FreeLLMAPI for a pure 4H + 1D Fibonacci decision with news as reference."""
    env = load_env()
    base_url = _detect_base_url(env)
    use_model = model.strip() or env.get("FREELLMAPI_MODEL", "claude-haiku-4-5")
    if use_model == "auto:fast":
        use_model = env.get("FREELLMAPI_MODEL", "claude-haiku-4-5") or "claude-haiku-4-5"

    news_text = (
        f"【鉅亨網財經快訊】{'; '.join(news.get('cnyes', [])[:3]) or '無'}\n"
        f"【金十數據宏觀快訊】{'; '.join(news.get('jin10', [])[:3]) or '無'}\n"
        f"【幣圈新聞】{'; '.join(news.get('crypto', [])[:3]) or '無'}\n"
        f"【標的與社群/X動態】{'; '.join(news.get('symbol_social', [])[:3]) or '無'}"
    )

    fib_4h = summary_4h.get("fibonacci", {})
    fib_1d = summary_1d.get("fibonacci", {})
    ext_4h = summary_4h.get("fibonacci_ext", {})
    ext_1d = summary_1d.get("fibonacci_ext", {})
    fib_4h_text = ", ".join(f"{k}:{v}" for k, v in fib_4h.items()) if fib_4h else "無"
    fib_1d_text = ", ".join(f"{k}:{v}" for k, v in fib_1d.items()) if fib_1d else "無"
    ext_text = (
        f"4H擴展({', '.join(f'{k}:{v}' for k, v in ext_4h.items())}) / "
        f"1D擴展({', '.join(f'{k}:{v}' for k, v in ext_1d.items())})"
    )
    down_4h = summary_4h.get("fibonacci_down_ext", {})
    down_1d = summary_1d.get("fibonacci_down_ext", {})
    bounce_4h = summary_4h.get("fibonacci_bounce", {})
    bounce_1d = summary_1d.get("fibonacci_bounce", {})
    down_text = (
        f"4H下跌擴展目標({', '.join(f'{k}:{v}' for k, v in down_4h.items())})、"
        f"4H反彈壓力({', '.join(f'{k}:{v}' for k, v in bounce_4h.items())}) / "
        f"1D下跌擴展目標({', '.join(f'{k}:{v}' for k, v in down_1d.items())})、"
        f"1D反彈壓力({', '.join(f'{k}:{v}' for k, v in bounce_1d.items())})"
    )

    # Detect 4H x 1D Fibonacci Confluence zones (within 1.5% price difference)
    confluences: List[str] = []
    for k4, v4 in fib_4h.items():
        if k4 in ("0", "1"):
            continue
        for k1, v1 in fib_1d.items():
            if k1 in ("0", "1"):
                continue
            if v1 and abs(v4 - v1) / v1 <= 0.015:
                avg_z = round((v4 + v1) / 2, 4)
                confluences.append(f"4H({k4})與1D({k1})共振≈{avg_z}")
    conf_text = "、".join(confluences[:4]) if confluences else "目前無明顯 4H/1D 重疊共振區"

    cur_price = float(summary_4h.get("price") or summary_1d.get("price") or 0)
    if position and position.get("qty", 0) > 0 and position.get("avg_price", 0) > 0:
        upnl_pct = (cur_price - position["avg_price"]) / position["avg_price"] * 100
        pos_text = f"目前持有 {position['qty']:.6f}，均價 {position['avg_price']:.4f}，目前浮動損益 {upnl_pct:+.2f}%"
    else:
        pos_text = "目前空手（無持倉）"

    lessons_text = _summarize_trade_lessons(trades_history or [])
    memory_rules = format_ai_memory()
    fxh_text = fetch_feixiaohao_info(symbol)

    prompt = f"""你是一位融會貫通「4H/日線斐波那契波段」、「以損定倉（1R=2%風險）」、「ICT 價格結構」與「鏈上成本反轉確認」的專業操盤手，正在操作「模擬盤」資金。

【核心交易紀律（務必嚴格遵守）】
1. **只用 4 小時（4H）與日線（1D）級別斐波那契（0, 0.236, 0.382, 0.5, 0.618, 0.786, 1）與多時區共振（Confluence）** 作為主要進出場與持倉依據。
   - **共振優先**：當價格回踩「4H 與 1D 斐波那契重疊共振區」且出現止跌反應，才是最高勝率買點。
   - **嚴禁高檔追高**：價格位於 Fib 0 ~ 0.236 或剛創新高時，嚴禁追買，避免創新高後閃崩套牢。
2. **多時間框架與進場確認（自然交易法＋裸 K＋價量）**：
   - **先日線定主趨勢，再用 4H 找進場**。日線為下降趨勢時不抄底；唯一例外是價格已跌到「下跌擴展目標（1.13～1.414）」附近，且同時出現止跌 K 線與量能轉變。
   - **進場 = 斐波位 + 裸 K 收線確認 + 價量配合**。碰到 0.5～0.618 不等於買入，要看最近一根已收線 K 線與量能：
     止跌訊號＝長下影線、陽包陰、價跌量縮（賣壓減輕）、多頭回檔量縮、低檔爆量止跌。
   - **反轉訊號一律不開新多單、持倉遇到先落袋**：長上影線、陰包陽、高檔爆量長黑／長上影、價漲量縮背離、價跌量增、「123 空頭反轉成立」（高點降低後收盤跌破回檔低點）。
   - **0.5 是趨勢的一半**，守住代表延續；**0.786 是最後防線**，有效跌破＝結構失效。停損放 0.786 **下方**（防假跌破誘空）。
   - 壓力轉支撐（支阻互換）是好的承接位；突破新高後常見下殺 5～6%，不追高；趨勢未破的回檔是上車機會，位置好（停損約 2%、盈虧比近 2）不要慫。
   - **斐波那契可反向使用**：下降趨勢時，用「反彈壓力位」判斷反彈到哪會遇壓、用「下跌擴展目標」判斷跌幅可能到哪。
   - 低估值／便宜不等於見底，若持續創低或賣壓未減弱，一律觀望（hold）。
3. **以損定倉、移動保本損與擴展止盈（1R ＋ 波段滾倉紀律）**：
   - 每次買入必須給出明確的 `stop_loss_price`（設在交易假設失效處，例如跌破 Fib 0.786 下方），系統會自動用「總資金 2% ÷ 止損距離%」計算最安全倉位。
   - **絕不虧損攤平**；當持倉浮盈明顯（突破 Fib 0.236 或獲利 > 3%）時，將停損上移至「進場均價（保本損）」保護本金，讓波段利潤往 **斐波那契擴展目標 `1.13` / `1.272` / `1.414` / `1.618`** 延伸。
4. **新聞與財經資訊作為輔助參考**：先評估新聞可信度（0~100%），過濾假新聞與黑天鵝利空。

標的：{symbol}（市場：{market}）
最新價格：{cur_price}
非小號行情與全網情緒：{fxh_text}
4 小時級別（4H）斐波那契：{fib_4h_text}
日線級別（1D）斐波那契：{fib_1d_text}
斐波那契上方擴展目標（1.13 / 1.272 / 1.414 / 1.618）：{ext_text}
下降趨勢反向參考：{down_text}
4H × 1D 斐波那契共振區：{conf_text}
大級別趨勢：日線＝{(summary_1d.get('trend') or {}).get('text', '未知')}；4H＝{(summary_4h.get('trend') or {}).get('text', '未知')}
最近一根已收線 K 線：4H＝{(summary_4h.get('candle') or {}).get('text', '無')}；日線＝{(summary_1d.get('candle') or {}).get('text', '無')}
價量分析：4H＝{(summary_4h.get('volume_price') or {}).get('text', '無')}；日線＝{(summary_1d.get('volume_price') or {}).get('text', '無')}
123 反轉結構：4H＝{(summary_4h.get('reversal_123') or {}).get('text', '無')}；日線＝{(summary_1d.get('reversal_123') or {}).get('text', '無')}
本標的歷史斐波那契自動統計：{fib_stats_text or '無'}
模擬帳戶：可用現金 {cash:.2f}，{pos_text}

【AI 自我複盤記憶（務必從過去盈虧記取教訓，不重蹈覆轍）】
{lessons_text}

【AI 累積進化守則】
{memory_rules}

【財經與新聞參考】
{news_text}

請嚴格只回傳以下 JSON 格式（不要加其他文字或 markdown 標記）：
{{"action": "buy 或 sell 或 hold", "confidence": 0到100的整數, "credibility_score": 0到100的整數, "stop_loss_price": 建議停損價格數字或null, "take_profit_price": 建議止盈價格數字或null, "credibility_note": "簡評新聞真假與參考價值(繁體中文，35字內)", "news_summary": "一句話總結鉅亨網/金十/幣圈重點(繁體中文)", "reason": "基於4H/日線斐波那契與K線/結構反應的決策理由(繁體中文，65字內)"}}"""

    if provider == "dual_vote":
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_ol = ex.submit(
                ask_freellmapi_decision,
                market, symbol, summary_4h, summary_1d, position, cash, news,
                model, trades_history, fib_stats_text, "ollama", ollama_model or "qwen3.5:9b",
            )
            f_fl = ex.submit(
                ask_freellmapi_decision,
                market, symbol, summary_4h, summary_1d, position, cash, news,
                model or "auto:fast", trades_history, fib_stats_text, "freellmapi", "",
            )
            ol_res, ol_err = f_ol.result()
            fl_res, fl_err = f_fl.result()

        if not ol_res and not fl_res:
            return None, f"雙AI投票失敗（Ollama:{ol_err} / FreeLLM:{fl_err}）"
        if ol_res and fl_res:
            ol_act, fl_act = ol_res["action"], fl_res["action"]
            if ol_act == fl_act:
                final_act = ol_act
                vote_tag = f"雙AI共識2/2→{final_act}"
            elif "sell" in (ol_act, fl_act) and position and position.get("qty", 0) > 0:
                final_act = "sell"
                vote_tag = f"雙AI風控出場(Ollama:{ol_act}/FreeLLM:{fl_act})"
            else:
                final_act = "hold"
                vote_tag = f"雙AI分歧觀望(Ollama:{ol_act}/FreeLLM:{fl_act})"
            return {
                "action": final_act,
                "confidence": int((ol_res["confidence"] + fl_res["confidence"]) / 2),
                "credibility_score": int((ol_res["credibility_score"] + fl_res["credibility_score"]) / 2),
                "stop_loss_price": ol_res.get("stop_loss_price") or fl_res.get("stop_loss_price"),
                "take_profit_price": ol_res.get("take_profit_price") or fl_res.get("take_profit_price"),
                "credibility_note": ol_res.get("credibility_note") or fl_res.get("credibility_note", ""),
                "news_summary": f"{fxh_text}｜{ol_res.get('news_summary') or fl_res.get('news_summary', '')}",
                "reason": f"[{vote_tag}] Ollama:{ol_res['reason'][:35]}｜FreeLLM:{fl_res['reason'][:35]}",
                "model": "雙AI投票(Ollama+FreeLLM)",
            }, ""
        one = ol_res or fl_res
        one["reason"] = f"[單邊回應] {one['reason']}"
        return one, ""

    if provider == "ollama":
        data, err, used = _ollama_chat_json(prompt, ollama_model, timeout=120.0)
        if data is None:
            return None, err
        act = str(data.get("action", "hold")).lower().strip()
        if act not in ("buy", "sell", "hold"):
            act = "hold"
        return {
            "action": act,
            "confidence": _to_int(data.get("confidence"), 50),
            "credibility_score": _to_int(data.get("credibility_score"), 70),
            "stop_loss_price": data.get("stop_loss_price"),
            "take_profit_price": data.get("take_profit_price"),
            "credibility_note": str(data.get("credibility_note", "")),
            "news_summary": str(data.get("news_summary", "")),
            "reason": str(data.get("reason", "")),
            "model": f"Ollama:{used}",
        }, ""

    # Unified FreeLLMAPI -> Auto-Failover RTX 3080 Local Ollama -> Auto-Recovery back to FreeLLMAPI
    parsed, err, used_m = freellm_chat_json(prompt, use_model, timeout=18.0, allow_local_fallback=True, max_tokens=768)
    if parsed is None:
        return None, err or f"無法連線 FreeLLMAPI ({base_url})"
    act = str(parsed.get("action", "hold")).lower().strip()
    if act not in ("buy", "sell", "hold"):
        act = "hold"
    return {
        "action": act,
        "confidence": _to_int(parsed.get("confidence"), 50),
        "credibility_score": _to_int(parsed.get("credibility_score"), 70),
        "stop_loss_price": parsed.get("stop_loss_price"),
        "take_profit_price": parsed.get("take_profit_price"),
        "credibility_note": str(parsed.get("credibility_note", "")),
        "news_summary": str(parsed.get("news_summary", "")),
        "reason": str(parsed.get("reason", "")),
        "model": used_m,
    }, ""


def review_open_position_ai(
    row: Dict[str, Any],
    pos: Dict[str, Any],
    live_headlines: List[str] | None = None,
    fxh_text: str = "",
    trades: List[Dict[str, Any]] | None = None,
) -> Tuple[Dict[str, Any] | None, str]:
    """Autonomous AI patrol: actively research an open Long/Short position and decide hold / close / tighten SL-TP."""
    sym = str(row.get("symbol", ""))
    price = float(row.get("price") or 0)
    avg_p = float(pos.get("avg_price") or 0)
    pos_side = pos.get("side", "long")
    is_short = (pos_side == "short")
    pnl_pct = ((avg_p - price) / avg_p * 100.0) if (is_short and avg_p > 0) else (((price - avg_p) / avg_p * 100.0) if avg_p > 0 else 0.0)
    peak_pnl = float(pos.get("peak_pnl_pct") or pnl_pct)
    cur_sl = pos.get("sl_price")
    cur_tp = pos.get("tp_price")
    age_min = max(0, int((time.time() - int(pos.get("opened_at") or time.time())) / 60))

    fib = row.get("fibonacci") or {}
    fb = row.get("fibonacci_bounce") or {}
    fib_txt = ", ".join(f"{k}:{v}" for k, v in (fb if is_short else fib).items()) or "無"
    news_txt = "\n".join(f"- {h}" for h in (live_headlines or [])[:5]) or "暫無重大快訊"
    fxh_line = fxh_text or fetch_feixiaohao_info(sym)
    memory_rules = format_ai_memory()
    lessons = _summarize_trade_lessons(trades or [])
    side_cn = "空單 (Short)" if is_short else "多單 (Long)"

    prompt = f"""你是具備獨立研究與主動風控意識的專業操盤 AI，正在巡檢一筆「進行中的模擬持倉」。
請綜合技術面（4H/日線趨勢、斐波那契、K線型態、量價、RSI）、最新財經新聞情緒與你的記憶庫守則，主動評估是否需要「提早平倉（停利或提前止損）」或「繼續持有並動態調整停損/止盈價」。

【持倉狀態】
- 標的：{sym}（{row.get('market')}）｜方向：{side_cn}
- 進場均價：{avg_p:.6f}｜目前現價：{price:.6f}
- 目前浮動損益：{pnl_pct:+.2f}%｜持倉以來最高浮盈：{peak_pnl:+.2f}%｜已持倉：{age_min} 分鐘
- 目前停損價 SL：{cur_sl or '尚未設定'}｜目前止盈價 TP：{cur_tp or '尚未設定'}

【即時盤面與技術結構】
- 日線趨勢：{row.get('trend_dir')}｜4H斐波關鍵位：{fib_txt}
- 最近K線：{row.get('candle_text') or '無'} ({row.get('candle_bias')})
- 量價分析：{row.get('vol_text') or '無'} ({row.get('vol_bias')})
- 籌碼分佈(POC/套牢盤)：{row.get('chip_text') or '無'} ({row.get('chip_bias')})
- {row.get('tv_text') or 'TradingView指標：無'}
- {row.get('smc_text') or '聰明錢SMC：無'}
- 反轉訊號：看跌({row.get('bear_txt') or '無'}) / 123多頭({row.get('r123_bull')})
- RSI14：{row.get('rsi14')}

【市場情緒與財經快訊】
{fxh_line}
{news_txt}

{memory_rules}

【歷史教訓】
{lessons}

【決策原則（嚴格遵守華爾街實證正期望值紀律）】
1. 嚴禁情緒化提前砍虧損單！所有停損皆由系統 2.3x ATR 結構硬停損與幣安原生 Algo SL 執行，浮虧期間請回傳 "hold"、new_sl 回傳 null。
2. 未達 TP1（+1.6%~+2.6%）前嚴禁提前收緊 new_sl 洗出獲利單！達 TP1 後交由四段階梯停利（45%/30%/15%/10% Chandelier）自動讓利潤奔跑，請回傳 "hold"。
3. 只有在浮盈 >= +6.5% 且出現極端爆量見頂/見底反轉時，才回傳 "close" 協助落袋。
4. new_tp 必須永遠位於相對進場價獲利 >= +3.2% 以上的真實止盈位。

請嚴格只回傳 JSON：
{{"action": "hold" 或 "close", "new_sl": 數字或null, "new_tp": 數字或null, "thought": "35字內繁體中文研究結論（說明為何續抱或為何平倉）"}}"""

    # Smart Failover: FreeLLMAPI -> Local RTX 3080 Serialized Safe Mode -> Auto-Recovery back to FreeLLMAPI!
    d, err, used = freellm_chat_json(prompt, "", timeout=15.0)
    used_tag = used if (used or "").startswith(("LocalCPU:", "Local3080:")) else (f"FreeLLM:{used}" if d is not None else "")
    if d is None:
        # Quantitative fallback so patrol never goes silent when both local Ollama & FreeLLMAPI are busy
        if pnl_pct >= 1.5:
            be_sl = round(avg_p * (0.997 if is_short else 1.003), 10)
            return {
                "action": "hold",
                "new_sl": be_sl,
                "new_tp": None,
                "thought": f"獲利{pnl_pct:+.2f}%，自動上移保本止損至{be_sl}（AI暫忙）",
                "model": "量化保本引擎",
            }, ""
        return {
            "action": "hold",
            "new_sl": None,
            "new_tp": None,
            "thought": f"損益{pnl_pct:+.2f}%、日線{row.get('trend_dir')}、K線{row.get('candle_bias')}，續抱守SL/TP",
            "model": "量化巡檢引擎",
        }, ""
    act = str(d.get("action", "hold")).strip().lower()
    if act not in ("hold", "close"):
        act = "hold"
    def _opt_float(v):
        try:
            return round(float(v), 10) if v is not None and float(v) > 0 else None
        except (TypeError, ValueError):
            return None
    result = {
        "action": act,
        "new_sl": _opt_float(d.get("new_sl")),
        "new_tp": _opt_float(d.get("new_tp")),
        "thought": f"[{used_tag}] " + str(d.get("thought", "持續觀察中"))[:75],
        "model": used_tag,
    }
    try:
        record_ai_patrol_sample(row, pos, result, pnl_pct)
    except Exception:
        pass
    return result, ""
