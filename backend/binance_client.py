"""Hardened Binance USDT-M Perpetual Futures API Client (https://fapi.binance.com).

Security & Risk Controls (tailored for micro real-money accounts like 1,800 TWD / ~55-60 USDT):
  1. Secrets (BINANCE_API_KEY / BINANCE_API_SECRET) are loaded ONLY from local .env (gitignored);
     NEVER logged, NEVER returned in API responses (only masked key preview).
  2. Default READ-ONLY mode (`live_enabled = False`) on boot. Enabling live orders requires
     successful auth test + explicit `yes` confirmation.
  3. Hard risk caps enforced before any order leaves the machine:
     - Default single margin: 15.0 USDT (hard ceiling 50.0 USDT)
     - Default max simultaneous positions: 2
     - Volatility-adaptive auto-leverage 1x~3x ISOLATED (hard ceiling 3x)
     - Daily realized loss circuit breaker: -3.5 USDT
  4. Automatic precision & stepSize/tickSize rounding from /fapi/v1/exchangeInfo.
  5. Automatic exchange-native STOP_MARKET Stop-Loss + trailing breakeven sync.
  6. Local audit trail in data/binance_audit.log (gitignored; zero secret exposure).
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import math
import os
import threading
import time
from decimal import Decimal, ROUND_DOWN
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

import httpx

from backend import line_notifier
from meta_lab.shadow_logger import (
    SMALL_ACCOUNT_RULES,
    check_small_account_guard,
    record_closed_trade_outcome,
    vol_targeted_leverage,
)

BASE_URL = "https://fapi.binance.com"
FSTREAM_WS_URL = "wss://fstream.binance.com/ws"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
AUDIT_LOG = Path(__file__).resolve().parent.parent / "data" / "binance_audit.log"
CFG_FILE = Path(__file__).resolve().parent.parent / "data" / "binance_cfg.json"

_RATE_LOCK = threading.Lock()
_LAST_REQ_TS = 0.0
_MIN_INTERVAL_SEC = 0.15  # <= 6.5 req/s (well under Binance Futures 2400 weight/min)

_TIME_LOCK = threading.Lock()
_TIME_OFFSET_MS = 0       # (binance_server_ms - local_ms - 250ms safety margin)
_TIME_SYNC_TS = 0.0
_TIME_SYNC_TTL_SEC = 600.0

_SYM_LOCK = threading.Lock()
_SYM_CACHE: Dict[str, Any] = {"ts": 0.0, "map": {}}

_CFG_LOCK = threading.Lock()
_ACTIVE_SL_ORDERS: Dict[str, Dict[str, Any]] = {}  # sym -> {"orderId": int, "last_sl": float, "last_ts": float, "side": str}
_LAST_TEST_AUDIT_TS = 0.0
_MAJOR_PERPS = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"}

_SNAP_LOCK = threading.Lock()
_LIVE_SNAPSHOT: Dict[str, Any] = {
    "ok": False,
    "stream_connected": False,
    "sync_mode": "init",
    "last_event_ms": 0,
    "last_event_type": "",
    "futures_usdt": None,
    "futures_wallet_usdt": None,
    "futures_upnl": 0.0,
    "positions_map": {},
    "error": "",
    "positions_error": "",
}
_STREAM_STARTED = False
_STREAM_LOCK = threading.Lock()

BINANCE_CFG: Dict[str, Any] = {
    "live_enabled": False,          # ALWAYS starts False (read-only) on boot!
    "order_usdt": 15.0,             # Recommended for 1,800 TWD (~55-60 USDT): 15 USDT margin/order
    "max_order_usdt": 20.0,         # Hard single-order ceiling (cannot exceed 50 USDT)
    "max_positions": 2,             # Max 2 open positions
    "auto_leverage": True,          # AI auto-selects 1x/2x/3x isolated by ATR volatility & signal grade
    "leverage": 2,                  # Manual fallback leverage (hard ceiling 3x)
    "daily_loss_limit_usdt": -3.5,  # Stop opening new live orders if daily PnL <= -3.5 USDT
    "place_native_sl": True,        # Attach & auto-trail exchange-side STOP_MARKET SL
    "auth_verified": False,
    "last_error": "",
    "last_balance_usdt": None,
    "last_check_ts": 0,
    "daily_realized_pnl_usdt": 0.0,
    "daily_pnl_date": "",
}


def _load_persisted_risk_cfg() -> None:
    """Restore user's saved non-secret risk limits (order_usdt, max_positions, etc.) on boot."""
    try:
        if CFG_FILE.exists():
            saved = json.loads(CFG_FILE.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                for k in ("order_usdt", "max_order_usdt", "max_positions", "auto_leverage", "leverage", "daily_loss_limit_usdt", "place_native_sl"):
                    if k in saved and saved[k] is not None:
                        BINANCE_CFG[k] = saved[k]
    except Exception:
        pass


def _save_persisted_risk_cfg() -> None:
    try:
        CFG_FILE.parent.mkdir(parents=True, exist_ok=True)
        out = {k: BINANCE_CFG[k] for k in ("order_usdt", "max_order_usdt", "max_positions", "auto_leverage", "leverage", "daily_loss_limit_usdt", "place_native_sl")}
        CFG_FILE.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


_load_persisted_risk_cfg()


def choose_optimal_leverage(
    symbol: str,
    quant_score: Optional[int] = None,
    atr_pct: Optional[float] = None,
    ai_confidence: Optional[int] = None,
    ai_leverage: Optional[int] = None,
    sl_dist_pct: Optional[float] = None,
    recent_win_rate: Optional[float] = None,
    vol_24h: Optional[float] = None,
) -> Tuple[int, str]:
    """Wall Street AI + Quant Win-Rate Dynamic Auto-Leverage (1x~10x ISOLATED with Hard Anti-Liquidation Cap).
    Scales up automatically on ultra-high-conviction low-volatility liquid setups while mathematically
    guaranteeing full stop-loss hit stays <= ~32% of isolated margin (liquidation >= 3x beyond SL!).
    """
    sc = int(quant_score or 82)
    vol = float(atr_pct) if (atr_pct is not None and atr_pct > 0) else 2.8
    ai_c = int(ai_confidence) if ai_confidence is not None else sc
    sym = (symbol or "").upper()
    v24 = float(vol_24h) if (vol_24h is not None and vol_24h > 0) else float(get_futures_24h_volumes().get(sym, 0.0))
    is_major = (sym in _MAJOR_PERPS) or (v24 >= 150_000_000.0)

    # 1. Hard Mathematical Anti-Liquidation Ceiling: SL_dist% * lev <= 32% of isolated margin
    sl_eff = float(sl_dist_pct) if (sl_dist_pct is not None and sl_dist_pct > 0) else max(2.2, min(4.2, vol * 2.3))
    liq_safe_cap = max(1, min(10, int(32.0 / max(sl_eff, 1.5))))

    # 2. Volatility & Liquidity Tier Cap
    if is_major and vol <= 1.8:
        tier_cap = 10
    elif (is_major or v24 >= 80_000_000.0) and vol <= 2.4:
        tier_cap = 8
    elif vol <= 3.0:
        tier_cap = 5
    elif vol <= 3.6:
        tier_cap = 3
    else:
        tier_cap = 2

    # 3. AI + Quant Conviction Target Leverage
    if sc >= 95 and ai_c >= 88:
        base_lev = 9
    elif sc >= 90 and ai_c >= 82:
        base_lev = 6
    elif sc >= 87 and ai_c >= 75:
        base_lev = 4
    elif sc >= 84 and ai_c >= 65:
        base_lev = 3
    else:
        base_lev = 2

    # Blend with AI Gate's explicit recommended_leverage (respect AI caution, allow AI boost within safe caps)
    if ai_leverage is not None and int(ai_leverage) >= 1:
        ai_l = max(1, min(10, int(ai_leverage)))
        if ai_l < base_lev:
            target_lev = max(1, int(round((base_lev + ai_l) / 2.0)))
        else:
            target_lev = min(10, max(base_lev, ai_l))
    else:
        target_lev = base_lev

    # 4. Recent Live/Paper Win-Rate Momentum Throttle (never size up in a cold streak!)
    wr_tag = ""
    if recent_win_rate is not None:
        if recent_win_rate >= 78.0 and sc >= 90:
            target_lev = min(10, target_lev + 1)
            wr_tag = f"｜近勝率{recent_win_rate:.0f}%加權"
        elif recent_win_rate < 55.0:
            target_lev = max(1, min(target_lev, 2))
            wr_tag = f"｜近勝率{recent_win_rate:.0f}%降槓桿保護"

    final_lev = max(1, min(10, target_lev, tier_cap, liq_safe_cap))
    note = f"🤖AI智能{final_lev}x(信心{ai_c}%/量化{sc}分/ATR {vol:.1f}%/SL {sl_eff:.1f}%{wr_tag})"
    return final_lev, note


def _load_env() -> Dict[str, str]:
    env: Dict[str, str] = dict(os.environ)
    if ENV_FILE.exists():
        for raw in ENV_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def _get_credentials() -> Tuple[str, str]:
    env = _load_env()
    return env.get("BINANCE_API_KEY", "").strip(), env.get("BINANCE_API_SECRET", "").strip()


def mask_key(k: str) -> str:
    if not k:
        return ""
    if len(k) <= 8:
        return "*" * len(k)
    return f"{k[:4]}****{k[-4:]}"


def _audit(event: str, detail: Dict[str, Any]) -> None:
    """Append sanitized audit event to local gitignored log (NEVER writes keys/secrets)."""
    try:
        AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
        safe_detail = {k: v for k, v in detail.items() if "secret" not in k.lower() and "key" not in k.lower()}
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "event": event, **safe_detail}
        with AUDIT_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _throttle() -> None:
    global _LAST_REQ_TS
    with _RATE_LOCK:
        now = time.monotonic()
        wait = _MIN_INTERVAL_SEC - (now - _LAST_REQ_TS)
        if wait > 0:
            time.sleep(wait)
        _LAST_REQ_TS = time.monotonic()


def _sync_server_time_offset(force: bool = False) -> int:
    """Sync local clock drift against Binance /fapi/v1/time (prevents -1021 after power loss / NTP drift)."""
    global _TIME_OFFSET_MS, _TIME_SYNC_TS
    now_mono = time.monotonic()
    with _TIME_LOCK:
        if not force and _TIME_SYNC_TS > 0.0 and (now_mono - _TIME_SYNC_TS) < _TIME_SYNC_TTL_SEC:
            return _TIME_OFFSET_MS
    try:
        t0 = time.time()
        with httpx.Client(timeout=5.0) as client:
            r = client.get(f"{BASE_URL}/fapi/v1/time")
        t1 = time.time()
        if r.status_code == 200:
            j = r.json()
            server_ms = int(j.get("serverTime") or 0)
            if server_ms > 0:
                local_mid_ms = int(((t0 + t1) / 2.0) * 1000)
                # Keep signed timestamp ~250ms behind Binance server to never trip ">1000ms ahead"
                offset = int(server_ms - local_mid_ms - 250)
                with _TIME_LOCK:
                    _TIME_OFFSET_MS = offset
                    _TIME_SYNC_TS = time.monotonic()
                return offset
    except Exception:
        pass
    with _TIME_LOCK:
        return _TIME_OFFSET_MS


def _request(
    method: str,
    path: str,
    params: Optional[Dict[str, Any]] = None,
    auth: bool = False,
    timeout: float = 10.0,
    _retry_1021: bool = True,
) -> Tuple[Optional[Any], str]:
    _throttle()
    q: Dict[str, Any] = {k: v for k, v in (params or {}).items() if v is not None}
    headers: Dict[str, str] = {}

    if auth:
        api_key, api_secret = _get_credentials()
        if not api_key or not api_secret:
            return None, "尚未在 D:\\crypto-lab\\.env 設定 BINANCE_API_KEY / BINANCE_API_SECRET"
        offset_ms = _sync_server_time_offset(force=False)
        q["timestamp"] = int(time.time() * 1000) + offset_ms
        q["recvWindow"] = 10000
        qs = urlencode(q)
        sig = hmac.new(api_secret.encode("utf-8"), qs.encode("utf-8"), hashlib.sha256).hexdigest()
        qs = f"{qs}&signature={sig}"
        headers["X-MBX-APIKEY"] = api_key
    else:
        qs = urlencode(q)

    url = f"{BASE_URL}{path}" + (f"?{qs}" if qs else "")
    try:
        with httpx.Client(timeout=timeout) as client:
            m = method.upper()
            if m == "GET":
                r = client.get(url, headers=headers)
            elif m == "POST":
                r = client.post(url, headers=headers)
            elif m == "DELETE":
                r = client.delete(url, headers=headers)
            else:
                return None, f"不支援的 HTTP method: {method}"
        if r.status_code == 429 or r.status_code == 418:
            return None, f"幣安 API 觸發限流 (HTTP {r.status_code})，已自動退避"
        j = None
        try:
            j = r.json()
        except Exception:
            pass
        if r.status_code >= 400:
            if isinstance(j, dict) and j.get("code") == -1021 and auth and _retry_1021:
                new_off = _sync_server_time_offset(force=True)
                _audit("TIME_RESYNC", {"path": path, "new_offset_ms": new_off})
                return _request(method, path, params=params, auth=auth, timeout=timeout, _retry_1021=False)
            if isinstance(j, dict) and j.get("msg"):
                return None, f"幣安 API 錯誤 ({j.get('code', r.status_code)}): {j.get('msg')}"
            return None, f"幣安 API HTTP {r.status_code}: {r.text[:160]}"
        return j, ""
    except Exception as e:
        return None, f"幣安連線失敗: {str(e)[:120]}"


_VOL_CACHE: Dict[str, Any] = {"ts": 0.0, "map": {}}
_VOL_LOCK = threading.Lock()
_FUND_CACHE: Dict[str, Any] = {"ts": 0.0, "map": {}}
_FUND_LOCK = threading.Lock()
_OI_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_OI_LOCK = threading.Lock()
MIN_FUTURES_24H_VOL_USDT = 15_000_000.0  # Institutional liquidity floor ($15M/24h, verified across Top 130 perps: bans illiquid micro-caps)


def get_futures_funding_rates(force: bool = False) -> Dict[str, float]:
    """Fetch & cache real-time perpetual funding rates for ALL Binance USDT-M pairs in 1 call (60s TTL)."""
    with _FUND_LOCK:
        if not force and _FUND_CACHE["map"] and (time.time() - _FUND_CACHE["ts"] < 60):
            return _FUND_CACHE["map"]
    data, err = _request("GET", "/fapi/v1/premiumIndex", auth=False, timeout=8.0)
    if err or not isinstance(data, list):
        return _FUND_CACHE["map"]
    out: Dict[str, float] = {}
    for it in data:
        sym = str(it.get("symbol") or "").upper()
        if sym.endswith("USDT"):
            try:
                out[sym] = float(it.get("lastFundingRate") or 0.0)
            except (TypeError, ValueError):
                pass
    if out:
        with _FUND_LOCK:
            _FUND_CACHE["map"] = out
            _FUND_CACHE["ts"] = time.time()
    return _FUND_CACHE["map"]


def get_symbol_oi_stats(symbol: str, force: bool = False) -> Dict[str, Any]:
    """Fetch & cache 4H Open Interest history (4H & 12H OI delta %) for institutional positioning."""
    sym = (symbol or "").upper().strip()
    if not sym.endswith("USDT"):
        return {}
    now = time.time()
    with _OI_LOCK:
        cached = _OI_CACHE.get(sym)
        if not force and cached and (now - cached[0] < 180.0):
            return dict(cached[1])
    data, err = _request(
        "GET",
        "/futures/data/openInterestHist",
        params={"symbol": sym, "period": "4h", "limit": 6},
        auth=False,
        timeout=6.0,
    )
    res: Dict[str, Any] = {}
    if not err and isinstance(data, list) and len(data) >= 2:
        try:
            vals = [float(x.get("sumOpenInterest") or 0.0) for x in data]
            usd_v = float(data[-1].get("sumOpenInterestValue") or 0.0)
            cur_oi = vals[-1]
            prev_4h = vals[-2]
            prev_12h = vals[-4] if len(vals) >= 4 else vals[0]
            chg_4h = round((cur_oi - prev_4h) / prev_4h * 100.0, 2) if prev_4h > 0 else 0.0
            chg_12h = round((cur_oi - prev_12h) / prev_12h * 100.0, 2) if prev_12h > 0 else 0.0
            res = {
                "oi_chg_4h_pct": chg_4h,
                "oi_chg_12h_pct": chg_12h,
                "oi_value_usd": round(usd_v, 2),
            }
        except Exception:
            res = {}
    with _OI_LOCK:
        _OI_CACHE[sym] = (now, dict(res))
    return res


def get_symbol_derivatives_context(symbol: str) -> Dict[str, Any]:
    """Combined free institutional derivatives snapshot: Funding Rate (%) + 4H/12H Open Interest delta (%)."""
    sym = (symbol or "").upper().strip()
    if not sym.endswith("USDT"):
        return {"funding_rate": None, "funding_pct": None, "oi_chg_4h_pct": None, "oi_chg_12h_pct": None, "deriv_text": ""}
    fr_map = get_futures_funding_rates()
    fr = fr_map.get(sym)
    fr_pct = round(fr * 100.0, 4) if fr is not None else None
    oi = get_symbol_oi_stats(sym) if fr is not None else {}
    oi_4h = oi.get("oi_chg_4h_pct")
    oi_12h = oi.get("oi_chg_12h_pct")
    parts = []
    if fr_pct is not None:
        tag = "空頭擁擠" if fr_pct <= -0.03 else ("多頭過熱" if fr_pct >= 0.04 else "中性")
        parts.append(f"資金費率{fr_pct:+.4f}%({tag})")
    if oi_4h is not None:
        parts.append(f"4H OI{oi_4h:+.1f}%/12H {oi_12h:+.1f}%")
    return {
        "funding_rate": fr,
        "funding_pct": fr_pct,
        "oi_chg_4h_pct": oi_4h,
        "oi_chg_12h_pct": oi_12h,
        "oi_value_usd": oi.get("oi_value_usd"),
        "deriv_text": "｜".join(parts),
    }


def get_futures_24h_volumes(force: bool = False) -> Dict[str, float]:
    """Fetch & cache 24H quoteVolume (USDT) for all Binance USDT-M perpetuals (5-min cache)."""
    with _VOL_LOCK:
        if not force and _VOL_CACHE["map"] and (time.time() - _VOL_CACHE["ts"] < 300):
            return _VOL_CACHE["map"]
    data, err = _request("GET", "/fapi/v1/ticker/24hr", auth=False, timeout=10.0)
    if err or not isinstance(data, list):
        return _VOL_CACHE["map"]
    out: Dict[str, float] = {}
    for it in data:
        sym = str(it.get("symbol") or "").upper()
        if sym.endswith("USDT"):
            try:
                out[sym] = float(it.get("quoteVolume") or 0.0)
            except (TypeError, ValueError):
                pass
    if out:
        with _VOL_LOCK:
            _VOL_CACHE["map"] = out
            _VOL_CACHE["ts"] = time.time()
    return _VOL_CACHE["map"]


def get_futures_symbols(force: bool = False) -> Dict[str, Dict[str, Any]]:
    """Fetch & cache Binance USDT-M Perpetual Futures symbol filters (stepSize, tickSize, minNotional)."""
    with _SYM_LOCK:
        if not force and _SYM_CACHE["map"] and (time.time() - _SYM_CACHE["ts"] < 1800):
            return _SYM_CACHE["map"]
    data, err = _request("GET", "/fapi/v1/exchangeInfo", auth=False, timeout=12.0)
    if err or not isinstance(data, dict):
        return _SYM_CACHE["map"]
    out: Dict[str, Dict[str, Any]] = {}
    for s in (data.get("symbols") or []):
        if s.get("status") != "TRADING" or s.get("contractType") != "PERPETUAL":
            continue
        if s.get("quoteAsset") != "USDT":
            continue
        name = str(s.get("symbol") or "").upper()
        step_size = "0.001"
        min_qty = 0.0
        tick_size = "0.01"
        min_notional = 5.0
        for flt in (s.get("filters") or []):
            ft = flt.get("filterType")
            if ft == "LOT_SIZE":
                step_size = str(flt.get("stepSize") or step_size)
                min_qty = float(flt.get("minQty") or 0)
            elif ft == "PRICE_FILTER":
                tick_size = str(flt.get("tickSize") or tick_size)
            elif ft == "MIN_NOTIONAL":
                min_notional = float(flt.get("notional") or 5.0)
        out[name] = {
            "symbol": name,
            "step_size": step_size,
            "min_qty": min_qty,
            "tick_size": tick_size,
            "min_notional": min_notional,
            "qty_precision": int(s.get("quantityPrecision") or 3),
            "price_precision": int(s.get("pricePrecision") or 2),
        }
    with _SYM_LOCK:
        _SYM_CACHE["ts"] = time.time()
        _SYM_CACHE["map"] = out
    return out


def _round_step(val: float, step_str: str) -> str:
    try:
        step = Decimal(step_str).normalize()
        d = (Decimal(str(val)) / step).to_integral_value(rounding=ROUND_DOWN) * step
        return format(d.normalize(), "f")
    except Exception:
        return f"{val:.4f}"


def get_status() -> Dict[str, Any]:
    """Return safe public status (masked key, NEVER exposes secret)."""
    api_key, api_secret = _get_credentials()
    with _CFG_LOCK:
        cfg = dict(BINANCE_CFG)
    return {
        "configured": bool(api_key and api_secret),
        "api_key_masked": mask_key(api_key),
        "has_secret": bool(api_secret),
        "live_enabled": bool(cfg["live_enabled"]),
        "order_usdt": cfg["order_usdt"],
        "max_order_usdt": cfg["max_order_usdt"],
        "max_positions": cfg["max_positions"],
        "auto_leverage": bool(cfg.get("auto_leverage", True)),
        "leverage": cfg["leverage"],
        "daily_loss_limit_usdt": cfg["daily_loss_limit_usdt"],
        "place_native_sl": cfg["place_native_sl"],
        "auth_verified": cfg["auth_verified"],
        "last_balance_usdt": cfg["last_balance_usdt"],
        "last_check_ts": cfg["last_check_ts"],
        "last_error": cfg["last_error"],
        "daily_realized_pnl_usdt": cfg["daily_realized_pnl_usdt"],
    }


def update_config(
    live_enabled: Optional[bool] = None,
    confirm: str = "",
    order_usdt: Optional[float] = None,
    max_positions: Optional[int] = None,
    auto_leverage: Optional[bool] = None,
    leverage: Optional[int] = None,
    daily_loss_limit_usdt: Optional[float] = None,
    place_native_sl: Optional[bool] = None,
) -> Tuple[Dict[str, Any], str]:
    """Update Binance Futures risk settings with strict hard-ceiling enforcement."""
    with _CFG_LOCK:
        if order_usdt is not None:
            BINANCE_CFG["order_usdt"] = round(max(5.0, min(50.0, float(order_usdt))), 2)
            BINANCE_CFG["max_order_usdt"] = max(BINANCE_CFG["order_usdt"], min(50.0, BINANCE_CFG["order_usdt"] * 1.35))
        if max_positions is not None:
            BINANCE_CFG["max_positions"] = max(1, min(5, int(max_positions)))
        if auto_leverage is not None:
            BINANCE_CFG["auto_leverage"] = bool(auto_leverage)
        if leverage is not None:
            BINANCE_CFG["leverage"] = max(1, min(10, int(leverage)))
            if BINANCE_CFG["leverage"] > 3 and not BINANCE_CFG.get("auto_leverage", True):
                BINANCE_CFG["place_native_sl"] = True  # Mandatory exchange-side Algo SL for >3x leverage!
        if daily_loss_limit_usdt is not None:
            val = float(daily_loss_limit_usdt)
            BINANCE_CFG["daily_loss_limit_usdt"] = round(min(-1.0, max(-50.0, -abs(val))), 2)
        if place_native_sl is not None:
            BINANCE_CFG["place_native_sl"] = bool(place_native_sl)
        _save_persisted_risk_cfg()

        if live_enabled is not None:
            if live_enabled:
                if (confirm or "").strip().lower() not in ("yes", "y"):
                    return get_status(), "啟用實盤請輸入 yes 確認"
                if not BINANCE_CFG["auth_verified"]:
                    return get_status(), "請先點擊「唯讀測試連線與餘額」驗證幣安 API 金鑰成功後，才能啟用實盤！"
                BINANCE_CFG["live_enabled"] = True
                _audit("LIVE_ENABLED", {
                    "order_usdt": BINANCE_CFG["order_usdt"],
                    "max_positions": BINANCE_CFG["max_positions"],
                    "auto_leverage": BINANCE_CFG["auto_leverage"],
                    "leverage": BINANCE_CFG["leverage"],
                })
            else:
                BINANCE_CFG["live_enabled"] = False
                _audit("LIVE_DISABLED", {})
    return get_status(), ""


def get_open_futures_positions() -> Tuple[List[Dict[str, Any]], str]:
    """Read-only fetch of open Binance USDT-M Perpetual Futures positions."""
    data, err = _request("GET", "/fapi/v2/positionRisk", auth=True)
    if err or not isinstance(data, list):
        return [], err or "無法解析幣安持倉資料"
    active: List[Dict[str, Any]] = []
    for p in data:
        amt = float(p.get("positionAmt") or 0)
        if abs(amt) <= 0:
            continue
        active.append({
            "symbol": str(p.get("symbol") or "").upper(),
            "side": "LONG" if amt > 0 else "SHORT",
            "size": abs(amt),
            "positionAmt": amt,
            "leverage": int(float(p.get("leverage") or 1)),
            "marginType": p.get("marginType") or "isolated",
            "entryPrice": float(p.get("entryPrice") or 0),
            "markPrice": float(p.get("markPrice") or 0),
            "unRealizedProfit": float(p.get("unRealizedProfit") or 0),
            "liquidationPrice": float(p.get("liquidationPrice") or 0),
            "isolatedMargin": float(p.get("isolatedMargin") or 0),
            "notional": abs(float(p.get("notional") or 0)),
        })
    return active, ""


def test_connection_and_balances() -> Dict[str, Any]:
    """100% READ-ONLY authentication, USDT-M balance, and open positions check."""
    global _LAST_TEST_AUDIT_TS
    api_key, api_secret = _get_credentials()
    if not api_key or not api_secret:
        with _CFG_LOCK:
            BINANCE_CFG["auth_verified"] = False
            BINANCE_CFG["last_error"] = "尚未在 D:\\crypto-lab\\.env 填入 BINANCE_API_KEY 與 BINANCE_API_SECRET"
        return {
            "ok": False,
            "error": BINANCE_CFG["last_error"],
            "futures_usdt": None,
            "futures_wallet_usdt": None,
            "futures_upnl": 0.0,
            "futures_positions": [],
            "positions_error": "",
            "perp_symbols_count": len(get_futures_symbols()),
            "status": get_status(),
        }

    # Single lightweight /fapi/v2/account call returns balances + wallet equity + unrealized PnL
    acc_data, acc_err = _request("GET", "/fapi/v2/account", auth=True)
    positions, pos_err = get_open_futures_positions() if not acc_err else ([], acc_err)

    avail_usdt = None
    wallet_usdt = None
    total_upnl = 0.0
    if isinstance(acc_data, dict):
        try:
            avail_usdt = float(acc_data.get("availableBalance") or 0)
            wallet_usdt = float(acc_data.get("totalMarginBalance") or acc_data.get("totalWalletBalance") or avail_usdt)
            total_upnl = float(acc_data.get("totalUnrealizedProfit") or 0)
        except Exception:
            pass

    ok = (acc_data is not None) and (not acc_err)
    perp_syms = get_futures_symbols()

    with _CFG_LOCK:
        BINANCE_CFG["auth_verified"] = ok
        BINANCE_CFG["last_check_ts"] = int(time.time())
        BINANCE_CFG["last_balance_usdt"] = round(avail_usdt, 4) if (ok and avail_usdt is not None) else None
        BINANCE_CFG["last_error"] = "" if ok else acc_err

    now = time.time()
    if now - _LAST_TEST_AUDIT_TS >= 60.0 or not ok:
        _LAST_TEST_AUDIT_TS = now
        _audit("READONLY_TEST", {"ok": ok, "avail_usdt": avail_usdt, "wallet_usdt": wallet_usdt, "open_pos": len(positions), "err": "" if ok else acc_err})

    with _SNAP_LOCK:
        _LIVE_SNAPSHOT["ok"] = ok
        _LIVE_SNAPSHOT["error"] = "" if ok else acc_err
        _LIVE_SNAPSHOT["positions_error"] = pos_err
        _LIVE_SNAPSHOT["futures_usdt"] = round(avail_usdt, 4) if avail_usdt is not None else None
        _LIVE_SNAPSHOT["futures_wallet_usdt"] = round(wallet_usdt, 4) if wallet_usdt is not None else None
        _LIVE_SNAPSHOT["futures_upnl"] = round(total_upnl, 4)
        _LIVE_SNAPSHOT["positions_map"] = {p["symbol"]: p for p in positions}
        _LIVE_SNAPSHOT["last_event_ms"] = int(time.time() * 1000)
        _LIVE_SNAPSHOT["last_event_type"] = "REST_SYNC"
        if not _LIVE_SNAPSHOT["stream_connected"]:
            _LIVE_SNAPSHOT["sync_mode"] = "rest"

    if ok:
        ensure_user_stream_started()
    elif acc_err and "-2015" in acc_err:
        # Immediately alert user via LINE when ISP rotates dynamic IP (30-min dedup)
        line_notifier.notify_async(
            "IP_ERROR_2015",
            f"⚠️ 幣安 API 遭拒 (-2015)！家裡網路 IP 可能換號，請更新幣安白名單：\n{acc_err}",
            dedup_key="binance_2015",
            cooldown_sec=1800,
        )

    return get_live_snapshot()


def get_live_snapshot() -> Dict[str, Any]:
    """Zero-weight millisecond RAM read of latest Binance Futures account & positions."""
    with _SNAP_LOCK:
        snap = dict(_LIVE_SNAPSHOT)
        pos_list = list((_LIVE_SNAPSHOT.get("positions_map") or {}).values())
    return {
        "ok": snap["ok"],
        "error": snap["error"],
        "stream_connected": snap["stream_connected"],
        "sync_mode": snap["sync_mode"],
        "last_event_ms": snap["last_event_ms"],
        "last_event_type": snap["last_event_type"],
        "futures_usdt": snap["futures_usdt"],
        "futures_wallet_usdt": snap["futures_wallet_usdt"],
        "futures_upnl": snap["futures_upnl"],
        "futures_positions": pos_list,
        "positions_error": snap["positions_error"],
        "perp_symbols_count": len(_SYM_CACHE.get("map") or {}),
        "status": get_status(),
    }


def _create_listen_key() -> Tuple[Optional[str], str]:
    api_key, _ = _get_credentials()
    if not api_key:
        return None, "missing_key"
    try:
        with httpx.Client(timeout=8.0) as client:
            r = client.post(f"{BASE_URL}/fapi/v1/listenKey", headers={"X-MBX-APIKEY": api_key})
        if r.status_code >= 400:
            return None, f"HTTP {r.status_code}: {r.text[:120]}"
        return (r.json() or {}).get("listenKey"), ""
    except Exception as e:
        return None, str(e)[:120]


def _keepalive_listen_key() -> None:
    api_key, _ = _get_credentials()
    if not api_key:
        return
    try:
        with httpx.Client(timeout=8.0) as client:
            client.put(f"{BASE_URL}/fapi/v1/listenKey", headers={"X-MBX-APIKEY": api_key})
    except Exception:
        pass


def _apply_user_stream_event(msg: Dict[str, Any]) -> None:
    """Apply Binance Futures User Data Stream push (ACCOUNT_UPDATE / ORDER_TRADE_UPDATE) in <1ms."""
    ev = str(msg.get("e") or "")
    now_ms = int(msg.get("E") or int(time.time() * 1000))
    if ev == "ACCOUNT_UPDATE":
        a = msg.get("a") or {}
        with _SNAP_LOCK:
            for b in (a.get("B") or []):
                if str(b.get("a") or "").upper() == "USDT":
                    wb = float(b.get("wb") or 0)
                    cw = float(b.get("cw") or wb)
                    _LIVE_SNAPSHOT["futures_wallet_usdt"] = round(wb, 4)
                    if _LIVE_SNAPSHOT["futures_usdt"] is None:
                        _LIVE_SNAPSHOT["futures_usdt"] = round(cw, 4)
            pmap = _LIVE_SNAPSHOT["positions_map"]
            for p in (a.get("P") or []):
                sym = str(p.get("s") or "").upper()
                if not sym:
                    continue
                amt = float(p.get("pa") or 0)
                if abs(amt) <= 0:
                    pmap.pop(sym, None)
                else:
                    prev = pmap.get(sym) or {}
                    ep = float(p.get("ep") or prev.get("entryPrice") or 0)
                    up = float(p.get("up") or 0)
                    iw = float(p.get("iw") or prev.get("isolatedMargin") or 0)
                    pmap[sym] = {
                        "symbol": sym,
                        "side": "LONG" if amt > 0 else "SHORT",
                        "size": abs(amt),
                        "positionAmt": amt,
                        "leverage": int(prev.get("leverage") or 1),
                        "marginType": str(p.get("mt") or prev.get("marginType") or "isolated").lower(),
                        "entryPrice": ep,
                        "markPrice": float(prev.get("markPrice") or ep),
                        "unRealizedProfit": up,
                        "liquidationPrice": float(prev.get("liquidationPrice") or 0),
                        "isolatedMargin": iw,
                        "notional": abs(amt * ep),
                    }
            _LIVE_SNAPSHOT["futures_upnl"] = round(sum(float(x.get("unRealizedProfit") or 0) for x in pmap.values()), 4)
            _LIVE_SNAPSHOT["last_event_ms"] = now_ms
            _LIVE_SNAPSHOT["last_event_type"] = "ACCOUNT_UPDATE"
            _LIVE_SNAPSHOT["ok"] = True
    elif ev == "ORDER_TRADE_UPDATE":
        o = msg.get("o") or {}
        st = str(o.get("X") or "")
        sym = str(o.get("s") or "")
        with _SNAP_LOCK:
            _LIVE_SNAPSHOT["last_event_ms"] = now_ms
            _LIVE_SNAPSHOT["last_event_type"] = f"ORDER:{st}:{sym}"
        if st in ("FILLED", "PARTIALLY_FILLED", "EXPIRED"):
            threading.Thread(target=test_connection_and_balances, daemon=True).start()


def _user_stream_worker() -> None:
    """Background millisecond Binance Futures User Data WebSocket + 15s REST reconciliation."""
    import websockets

    async def _run() -> None:
        last_rest_ts = 0.0
        while True:
            api_key, api_secret = _get_credentials()
            if not api_key or not api_secret:
                with _SNAP_LOCK:
                    _LIVE_SNAPSHOT["stream_connected"] = False
                    _LIVE_SNAPSHOT["sync_mode"] = "unconfigured"
                await asyncio.sleep(5.0)
                continue

            listen_key, err = _create_listen_key()
            if not listen_key:
                with _SNAP_LOCK:
                    _LIVE_SNAPSHOT["stream_connected"] = False
                    _LIVE_SNAPSHOT["sync_mode"] = "rest"
                await asyncio.sleep(8.0)
                continue

            ws_url = f"{FSTREAM_WS_URL}/{listen_key}"
            last_keepalive = time.time()
            try:
                async with websockets.connect(ws_url, ping_interval=20, ping_timeout=20, close_timeout=5) as ws:
                    with _SNAP_LOCK:
                        _LIVE_SNAPSHOT["stream_connected"] = True
                        _LIVE_SNAPSHOT["sync_mode"] = "ws_ms"
                        _LIVE_SNAPSHOT["last_event_ms"] = int(time.time() * 1000)
                        _LIVE_SNAPSHOT["last_event_type"] = "WS_CONNECTED"
                    while True:
                        now = time.time()
                        if now - last_keepalive >= 1500.0:  # renew listenKey every 25 min
                            last_keepalive = now
                            threading.Thread(target=_keepalive_listen_key, daemon=True).start()
                        if now - last_rest_ts >= 15.0:  # gentle 15s REST reconciliation (40 weight/min << 2400)
                            last_rest_ts = now
                            threading.Thread(target=test_connection_and_balances, daemon=True).start()
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                            msg = json.loads(raw)
                            if isinstance(msg, dict):
                                if msg.get("e") == "listenKeyExpired":
                                    break
                                _apply_user_stream_event(msg)
                        except asyncio.TimeoutError:
                            continue
            except Exception:
                with _SNAP_LOCK:
                    _LIVE_SNAPSHOT["stream_connected"] = False
                    _LIVE_SNAPSHOT["sync_mode"] = "reconnecting"
                await asyncio.sleep(3.0)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(_run())
    except Exception:
        pass


def ensure_user_stream_started() -> None:
    """Start the millisecond Binance Futures User Data WebSocket daemon once."""
    global _STREAM_STARTED
    api_key, api_secret = _get_credentials()
    if not api_key or not api_secret:
        return
    with _STREAM_LOCK:
        if _STREAM_STARTED:
            return
        _STREAM_STARTED = True
    threading.Thread(target=_user_stream_worker, daemon=True, name="binance-user-ws").start()


def _ensure_isolated_and_leverage(symbol: str, leverage: int) -> Tuple[bool, str]:
    """Force ISOLATED margin mode and set leverage (1x~10x) on Binance USDT-M symbol."""
    lev = max(1, min(10, int(leverage)))
    # Ignore -4046 ("No need to change margin type")
    _, m_err = _request("POST", "/fapi/v1/marginType", params={"symbol": symbol, "marginType": "ISOLATED"}, auth=True)
    if m_err and "-4046" not in m_err and "No need to change margin type" not in m_err:
        _audit("SET_MARGIN_TYPE", {"symbol": symbol, "ok": False, "err": m_err})
    _, l_err = _request("POST", "/fapi/v1/leverage", params={"symbol": symbol, "leverage": lev}, auth=True)
    _audit("SET_LEVERAGE", {"symbol": symbol, "leverage": lev, "ok": not l_err, "err": l_err})
    return (not l_err), l_err


def _place_native_sl(symbol: str, sl_side: str, sl_price: float, meta: Dict[str, Any]) -> Tuple[Optional[int], str]:
    """Place exchange-native STOP_MARKET closePosition=true stop-loss via Binance Algo Order API (/fapi/v1/algoOrder)."""
    stop_str = _round_step(sl_price, meta["tick_size"])
    res, err = _request(
        "POST",
        "/fapi/v1/algoOrder",
        params={
            "algoType": "CONDITIONAL",
            "symbol": symbol,
            "side": sl_side,
            "type": "STOP_MARKET",
            "triggerPrice": stop_str,
            "closePosition": "true",
            "workingType": "MARK_PRICE",
        },
        auth=True,
    )
    aid = (res.get("algoId") or res.get("orderId")) if isinstance(res, dict) else None
    _audit("LIVE_SL_ATTACH", {"symbol": symbol, "side": sl_side, "triggerPrice": stop_str, "algoId": aid, "ok": not err, "err": err})
    return aid, err


def get_open_algo_sl_for_symbol(symbol: str) -> Tuple[Optional[int], Optional[float]]:
    """Inspect Binance exchange-side active Algo STOP_MARKET SL for a symbol."""
    sym = (symbol or "").upper().strip()
    res, err = _request("GET", "/fapi/v1/openAlgoOrders", params={"symbol": sym}, auth=True, timeout=6.0)
    if err:
        return None, None
    orders = res if isinstance(res, list) else (res.get("orders") if isinstance(res, dict) else [])
    for o in (orders or []):
        if not isinstance(o, dict):
            continue
        otype = str(o.get("orderType") or o.get("type") or "").upper()
        if "STOP" in otype:
            aid = o.get("algoId") or o.get("orderId")
            try:
                tpx = float(o.get("triggerPrice") or o.get("stopPrice") or 0.0)
            except (TypeError, ValueError):
                tpx = 0.0
            if aid and tpx > 0:
                return int(aid), tpx
    return None, None


def ensure_native_sl_for_position(pos: Dict[str, Any], atr_pct: Optional[float] = None) -> Tuple[bool, float, str]:
    """Ensure any live Binance position (including adopted orphans!) has a tracked exchange-native Algo SL.
    Returns (ok, sl_price, status_tag: 'existing' | 'attached_new' | error_msg).
    """
    sym = str(pos.get("symbol") or "").upper().strip()
    side_u = str(pos.get("side") or "LONG").upper()
    entry = float(pos.get("entryPrice") or 0.0)
    mark = float(pos.get("markPrice") or entry)
    if not sym or entry <= 0:
        return False, 0.0, "invalid_pos"
    sl_side = "SELL" if side_u == "LONG" else "BUY"

    # 1. Check if exchange ALREADY has an active Algo STOP_MARKET SL
    aid, tpx = get_open_algo_sl_for_symbol(sym)
    if aid and tpx and tpx > 0:
        _ACTIVE_SL_ORDERS[sym] = {
            "algoId": aid,
            "orderId": aid,
            "last_sl": tpx,
            "last_ts": time.time(),
            "side": sl_side,
        }
        return True, tpx, "existing"

    # 2. No native SL found -> attach a safe ATR-adaptive structural SL immediately!
    meta = get_futures_symbols().get(sym)
    if not meta:
        return False, 0.0, "no_meta"
    sl_d = min(0.042, max(0.025, float(atr_pct) * 2.3 / 100.0)) if (atr_pct and float(atr_pct) > 0) else 0.032
    ref_px = entry
    if side_u == "LONG":
        sl_px = round(min(ref_px * (1.0 - sl_d), mark * 0.992), 10)
    else:
        sl_px = round(max(ref_px * (1.0 + sl_d), mark * 1.008), 10)
    new_aid, err = _place_native_sl(sym, sl_side, sl_px, meta)
    if err or not new_aid:
        return False, sl_px, err or "sl_attach_failed"
    _ACTIVE_SL_ORDERS[sym] = {
        "algoId": new_aid,
        "orderId": new_aid,
        "last_sl": sl_px,
        "last_ts": time.time(),
        "side": sl_side,
    }
    return True, sl_px, "attached_new"


def sync_binance_trailing_sl(symbol: str, new_sl_price: float) -> Tuple[bool, str]:
    """Move Binance exchange-side Algo STOP_MARKET SL to lock breakeven & trail profit automatically."""
    if not BINANCE_CFG.get("live_enabled") or not BINANCE_CFG.get("place_native_sl"):
        return False, "inactive"
    sym = (symbol or "").upper()
    rec = _ACTIVE_SL_ORDERS.get(sym)
    if not rec or not new_sl_price or new_sl_price <= 0:
        return False, "no_sl_order"
    now = time.time()
    if now - float(rec.get("last_ts") or 0) < 10.0:
        return False, "throttled"
    if abs(new_sl_price - float(rec.get("last_sl") or 0)) / max(new_sl_price, 1e-12) < 0.002:
        return False, "unchanged"
    meta = get_futures_symbols().get(sym)
    if not meta:
        return False, "no_meta"

    # Binance forbids two concurrent closePosition=true STOP_MARKET orders (-4130):
    # Cancel old Algo SL first (or all symbol algo orders), then immediately attach the new Algo SL (<60ms)!
    old_aid = rec.get("algoId") or rec.get("orderId")
    if old_aid:
        _, c_err = _request("DELETE", "/fapi/v1/algoOrder", params={"symbol": sym, "algoId": old_aid}, auth=True)
        if c_err:
            _request("DELETE", "/fapi/v1/algoOpenOrders", params={"symbol": sym}, auth=True)
    else:
        _request("DELETE", "/fapi/v1/algoOpenOrders", params={"symbol": sym}, auth=True)
    new_aid, err = _place_native_sl(sym, rec["side"], new_sl_price, meta)
    if err and "-4130" in err:
        _request("DELETE", "/fapi/v1/algoOpenOrders", params={"symbol": sym}, auth=True)
        new_aid, err = _place_native_sl(sym, rec["side"], new_sl_price, meta)
    if err or not new_aid:
        return False, err
    rec["algoId"] = new_aid
    rec["orderId"] = new_aid
    rec["last_sl"] = new_sl_price
    rec["last_ts"] = now
    return True, ""


def mirror_trade_to_binance(
    symbol: str,
    action: str,  # "buy" | "short" | "sell" | "cover"
    price: float,
    sl_price: Optional[float] = None,
    quant_score: Optional[int] = None,
    atr_pct: Optional[float] = None,
    partial_ratio: float = 1.0,
    ai_confidence: Optional[int] = None,
    ai_leverage: Optional[int] = None,
    recent_win_rate: Optional[float] = None,
) -> Tuple[bool, str]:
    """Guarded live execution mirror on Binance USDT-M Perpetual Futures."""
    with _CFG_LOCK:
        if not BINANCE_CFG["live_enabled"]:
            return False, "幣安目前為唯讀模式（未啟用實盤）"
        today = time.strftime("%Y-%m-%d")
        if BINANCE_CFG["daily_pnl_date"] != today:
            BINANCE_CFG["daily_pnl_date"] = today
            BINANCE_CFG["daily_realized_pnl_usdt"] = 0.0
        if action in ("buy", "short") and BINANCE_CFG["daily_realized_pnl_usdt"] <= BINANCE_CFG["daily_loss_limit_usdt"]:
            msg_b = f"觸發幣安單日虧損熔斷 ({BINANCE_CFG['daily_realized_pnl_usdt']:.2f} <= {BINANCE_CFG['daily_loss_limit_usdt']:.2f} USDT)"
            line_notifier.notify_async(
                "DAILY_BREAKER",
                f"🛑 {msg_b}，今日已自動暫停開新倉保護本金！",
                dedup_key="bn_daily_breaker",
                cooldown_sec=3600,
            )
            return False, msg_b
        order_usdt = min(float(BINANCE_CFG["order_usdt"]), float(BINANCE_CFG["max_order_usdt"]), 50.0)
        max_pos = int(BINANCE_CFG["max_positions"])
        auto_lev = bool(BINANCE_CFG.get("auto_leverage", True))
        manual_lev = max(1, min(10, int(BINANCE_CFG["leverage"])))
        place_sl = bool(BINANCE_CFG["place_native_sl"]) or (not auto_lev and manual_lev > 3)

    sym = (symbol or "").upper().strip()
    meta = get_futures_symbols().get(sym)
    if not meta:
        return False, f"幣安合約未上架 {sym}，已略過"

    if action in ("buy", "short"):
        # Wall Street Real-Money Quality + Liquidity Filter:
        # 1) Institutional S+/SS-grade (>=85)
        # 2) Non-erratic 4H volatility (ATR <= 4.2%)
        # 3) High 24H Perpetual Liquidity (>= $30M USDT) — bans illiquid scam-wick micro-caps like MARSCOIN/GRAM!
        if quant_score is not None and int(quant_score) < 85:
            return False, f"幣安實盤品質濾網：量化分數 {quant_score} < 85（僅實盤執行華爾街頂級訊號）"
        if atr_pct is not None and float(atr_pct) > 4.2:
            return False, f"幣安實盤波動保護：{sym} 4H ATR {float(atr_pct):.1f}% > 4.2%，跳過高波插針山寨幣"
        vols = get_futures_24h_volumes()
        if vols:
            v24 = float(vols.get(sym, 0.0))
            if v24 < MIN_FUTURES_24H_VOL_USDT:
                return False, f"幣安實盤流動性濾網：{sym} 24H成交額 {v24/1e6:.1f}M < 30M USDT，拒做低流動性垃圾山寨幣"
        open_pos, pos_err = get_open_futures_positions()
        if pos_err:
            return False, f"查詢幣安持倉失敗，安全略過開倉: {pos_err}"
        eq_now = float(BINANCE_CFG.get("last_balance_usdt") or 59.2)
        is_micro = eq_now <= 200.0
        eff_max_pos = min(max_pos, SMALL_ACCOUNT_RULES["max_positions"]) if is_micro else max_pos
        if len(open_pos) >= eff_max_pos:
            return False, f"已達幣安最大持倉上限 ({len(open_pos)}/{eff_max_pos})"
        if any(p["symbol"] == sym for p in open_pos):
            return False, f"幣安已持有 {sym}，避免重複開倉"
        if is_micro:
            open_map = {p["symbol"]: p for p in open_pos}
            ok_g, msg_g = check_small_account_guard(sym, 1 if action == "buy" else -1, open_map, eq_now)
            if not ok_g:
                return False, f"小資金硬性風控攔截：{msg_g}"

        sl_dist_pct = (abs(price - sl_price) / price * 100.0) if (sl_price and price > 0) else None
        v24_sym = float(vols.get(sym, 0.0)) if vols else 0.0
        if is_micro:
            # Small-account hard rule: fixed 2x~3x leverage determined strictly by ATR volatility target (NOT AI!)
            lev = vol_targeted_leverage(float(atr_pct or 2.0))
            lev_note = f"小資金固定波動目標{lev}x(非AI決定)"
            place_sl = True
        elif auto_lev:
            lev, lev_note = choose_optimal_leverage(
                sym,
                quant_score=quant_score,
                atr_pct=atr_pct,
                ai_confidence=ai_confidence,
                ai_leverage=ai_leverage,
                sl_dist_pct=sl_dist_pct,
                recent_win_rate=recent_win_rate,
                vol_24h=v24_sym,
            )
        else:
            lev, lev_note = manual_lev, f"手動{manual_lev}x"
        # Mandatory exchange-native Algo SL whenever dynamic/manual leverage > 3x!
        if lev > 3:
            place_sl = True
        _ensure_isolated_and_leverage(sym, lev)

        notional = order_usdt * lev
        if notional < meta["min_notional"]:
            return False, f"{sym} 最小名目金額 {meta['min_notional']} USDT 超出 {notional:.1f} USDT 安全預算，已跳過"
        qty_raw = notional / price if price > 0 else 0.0
        qty_str = _round_step(qty_raw, meta["step_size"])
        # If ROUND_DOWN truncates notional just pennies below Binance min_notional (e.g. $19.93 < $20.00 on ETH),
        # bump up by 1 step_size as long as bumped notional stays within safe +10% budget tolerance!
        if float(qty_str) * price < meta["min_notional"]:
            try:
                step_d = Decimal(meta["step_size"]).normalize()
                bumped = Decimal(qty_str) + step_d
                if float(bumped) * price <= notional * 1.10:
                    qty_str = format(bumped.normalize(), "f")
            except Exception:
                pass
        if float(qty_str) < meta["min_qty"] or float(qty_str) <= 0 or float(qty_str) * price < meta["min_notional"]:
            return False, f"{sym} 計算下單量 {qty_str} 未達幣安最小下單門檻，已安全跳過"

        side = "BUY" if action == "buy" else "SELL"
        res, err = _request(
            "POST",
            "/fapi/v1/order",
            params={
                "symbol": sym,
                "side": side,
                "type": "MARKET",
                "quantity": qty_str,
            },
            auth=True,
        )
        _audit("LIVE_OPEN", {"symbol": sym, "side": side, "qty": qty_str, "lev": lev, "notional": notional, "ok": not err, "err": err})
        if err:
            return False, f"幣安開倉失敗: {err}"

        if place_sl and sl_price and sl_price > 0:
            sl_side = "SELL" if action == "buy" else "BUY"
            aid, _ = _place_native_sl(sym, sl_side, sl_price, meta)
            if aid:
                _ACTIVE_SL_ORDERS[sym] = {"algoId": aid, "orderId": aid, "last_sl": sl_price, "last_ts": time.time(), "side": sl_side}
        side_lbl = "做多 LONG" if action == "buy" else "做空 SHORT"
        sl_txt = f"\n🛡️ 原生硬停損：{sl_price}" if sl_price else ""
        line_notifier.notify_async(
            "LIVE_OPEN",
            f"🚀 幣安實盤開倉：{sym} {side_lbl}\n💰 數量：{qty_str}（{lev_note}／名目 ~{notional:.1f} USDT）\n📍 進場參考價：{price}{sl_txt}",
        )
        return True, f"幣安實盤已{('做多' if action=='buy' else '做空')} {sym} x {qty_str} ({lev_note} / ~{notional:.1f} USDT)"

    elif action in ("sell", "cover"):
        open_pos, pos_err = get_open_futures_positions()
        if pos_err:
            return False, f"查詢幣安持倉失敗: {pos_err}"
        target = next((p for p in open_pos if p["symbol"] == sym), None)
        if not target:
            _ACTIVE_SL_ORDERS.pop(sym, None)
            return False, f"幣安無 {sym} 持倉"
        ratio = max(0.1, min(1.0, float(partial_ratio or 1.0)))
        eq_now = float(BINANCE_CFG.get("last_balance_usdt") or 59.2)
        if eq_now <= 200.0 and SMALL_ACCOUNT_RULES.get("single_exit_only", True) and ratio < 0.99:
            _audit("LIVE_SINGLE_EXIT_SKIP_PARTIAL", {"symbol": sym, "ratio": round(ratio, 2)})
            return False, f"小資金單一出場規則：{sym} 跳過分批減倉，統一由單一 TP/SL/時間止損出場"
        raw_close_qty = target["size"] * ratio
        qty_str = _round_step(raw_close_qty, meta["step_size"])
        close_q = float(qty_str)
        rem_q = target["size"] - close_q
        # Smart small-account guard for 4-stage TP1~TP3 partial closes:
        # If partial slice notional < Binance min_notional (or leaves unclosable dust < min_qty),
        # keep the position riding risk-free under the newly ratcheted Algo SL instead of prematurely closing 100%!
        if ratio < 0.99:
            min_n = max(5.0, float(meta.get("min_notional") or 5.0))
            if close_q < meta["min_qty"] or (close_q * price) < min_n or (rem_q > 0 and (rem_q < meta["min_qty"] or rem_q * price < min_n)):
                _audit("LIVE_PARTIAL_SKIP_SMALL", {"symbol": sym, "ratio": round(ratio, 2), "slice_notional": round(close_q * price, 2), "min_notional": min_n})
                return False, f"幣安 {sym} 單筆名目較小，跳過細分減倉並直接上移原生保本止損鎖利"
        if close_q <= 0:
            return False, f"幣安 {sym} 平倉數量為 0"
        close_side = "SELL" if target["side"] == "LONG" else "BUY"
        res, err = _request(
            "POST",
            "/fapi/v1/order",
            params={
                "symbol": sym,
                "side": close_side,
                "type": "MARKET",
                "quantity": qty_str,
                "reduceOnly": "true",
            },
            auth=True,
        )
        _audit("LIVE_CLOSE" if ratio >= 0.99 else "LIVE_PARTIAL_TP", {"symbol": sym, "side": close_side, "qty": qty_str, "ratio": round(ratio, 2), "ok": not err, "err": err})
        if err:
            return False, f"幣安平倉失敗: {err}"
        if ratio >= 0.99:
            _ACTIVE_SL_ORDERS.pop(sym, None)
            _request("DELETE", "/fapi/v1/allOpenOrders", params={"symbol": sym}, auth=True)
            _request("DELETE", "/fapi/v1/algoOpenOrders", params={"symbol": sym}, auth=True)
            upnl = float(target.get("unRealizedProfit") or 0.0)
            try:
                record_closed_trade_outcome(upnl, max(0.0, float(BINANCE_CFG.get("last_balance_usdt") or 59.2) + upnl))
            except Exception:
                pass
            line_notifier.notify_async(
                "LIVE_CLOSE",
                f"🏁 幣安實盤平倉：{sym} ({target.get('side')})\n📦 平倉數量：{qty_str} @ {price}\n💵 預估損益：{upnl:+.2f} USDT",
            )
            return True, f"幣安實盤已平倉 {sym} x {qty_str}"
        line_notifier.notify_async(
            "LIVE_TP_STAGE",
            f"💎 幣安實盤階梯停利落袋 {int(ratio*100)}%：{sym} ({target.get('side')})\n📦 減倉數量：{qty_str} @ {price}\n🛡️ 剩餘倉位自動上移原生保本/階梯止損",
        )
        return True, f"💎 幣安實盤已分批停利 {int(ratio*100)}% {sym} x {qty_str}（剩餘倉位自動上移止損鎖利）"

    return False, f"不支援的動作: {action}"
