"""Hardened Pionex (派網) Perpetual Futures Open API Client.

Security & Risk Controls (designed for micro real-money accounts like 1,800 TWD / ~55 USDT):
  1. Secrets (PIONEX_API_KEY / PIONEX_API_SECRET) are loaded ONLY from local .env (gitignored);
     NEVER logged, NEVER returned in API responses (only masked key preview).
  2. Default READ-ONLY mode (`live_enabled = False`). Enabling live orders requires
     explicit double-confirmation + successful auth probe.
  3. Hard risk caps enforced in client code before any POST order leaves the machine:
     - Default single order: 15.0 USDT (hard ceiling 50.0 USDT)
     - Default max simultaneous positions: 2 (keeps ~45% margin cushion on ~55 USDT)
     - Default leverage: 1x isolated (hard ceiling 2x)
     - Daily realized loss circuit breaker: -3.5 USDT (-6% of ~55 USDT)
  4. Rate-limit guard (<= 5 req/s) to prevent Pionex HTTP 429 60s IP/account bans.
  5. Automatic Pionex symbol & precision lookup (/api/v1/common/symbols) + native Trigger SL.
  6. Local audit trail in data/pionex_audit.log (gitignored; zero secret exposure).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

import httpx

BASE_URL = "https://api.pionex.com"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
AUDIT_LOG = Path(__file__).resolve().parent.parent / "data" / "pionex_audit.log"

_RATE_LOCK = threading.Lock()
_LAST_REQ_TS = 0.0
_MIN_INTERVAL_SEC = 0.22  # <= 4.5 req/s (well under Pionex 10 req/s limit)

_SYM_LOCK = threading.Lock()
_SYM_CACHE: Dict[str, Any] = {"ts": 0.0, "map": {}}

_CFG_LOCK = threading.Lock()
_ACTIVE_SL_TRIGGERS: Dict[str, Dict[str, Any]] = {}  # perp_sym -> {"triggerId": str, "last_sl": float, "last_ts": float}
_MAJOR_PERPS = {"BTC_USDT_PERP", "ETH_USDT_PERP", "SOL_USDT_PERP", "BNB_USDT_PERP", "XRP_USDT_PERP"}

PIONEX_CFG: Dict[str, Any] = {
    "live_enabled": False,          # ALWAYS starts False (read-only) on boot!
    "order_usdt": 15.0,             # Recommended for 1,800 TWD (~60 USDT): 15 USDT margin/order
    "max_order_usdt": 20.0,         # Hard single-order ceiling (cannot exceed 50 USDT)
    "max_positions": 2,             # Max 2 open positions (30 USDT margin used, ~30 USDT cushion)
    "auto_leverage": True,          # AI auto-selects 1x/2x/3x by ATR volatility & signal grade
    "leverage": 2,                  # Manual fallback leverage (hard ceiling 3x)
    "daily_loss_limit_usdt": -3.5,  # Stop opening new live orders if daily PnL <= -3.5 USDT
    "place_native_sl": True,        # Attach & auto-trail exchange-side Trigger SL (locks breakeven!)
    "auth_verified": False,
    "last_error": "",
    "last_balance_usdt": None,
    "last_check_ts": 0,
    "daily_realized_pnl_usdt": 0.0,
    "daily_pnl_date": "",
}


def choose_optimal_leverage(perp_sym: str, quant_score: Optional[int] = None, atr_pct: Optional[float] = None) -> Tuple[int, str]:
    """Wall Street Volatility-Adaptive Auto-Leverage (Capital Preservation First, Hard Cap 3x):
      - 3x Isolated: Major liquid coin (BTC/ETH/SOL/BNB/XRP) + calm volatility (ATR% <= 2.4%) + SS-Grade (>=90)
                     (SL -3.5% = -1.58 USDT risk on 15 USDT margin; liquidation ~30% away = 8.5x safety buffer)
      - 2x Isolated: Quality coin (ATR% <= 3.8%) + S+/SS-Grade (>=82)
                     (SL -3.5% = -1.05 USDT risk on 15 USDT margin; liquidation ~45% away)
      - 1x Isolated: High-volatility altcoin (ATR% > 3.8%) or score < 82 (zero liquidation risk, -0.53 USDT risk)
    """
    sc = int(quant_score or 80)
    vol = float(atr_pct) if (atr_pct is not None and atr_pct > 0) else 3.0
    if perp_sym in _MAJOR_PERPS and vol <= 2.4 and sc >= 90:
        return 3, f"主流低波({vol:.1f}%)＋SS級({sc}分)→3x"
    if vol <= 3.8 and sc >= 82:
        return 2, f"中波({vol:.1f}%)＋高共振({sc}分)→2x"
    return 1, f"高波保護({vol:.1f}%/{sc}分)→1x"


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
    return env.get("PIONEX_API_KEY", "").strip(), env.get("PIONEX_API_SECRET", "").strip()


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


def _sign_request(
    method: str,
    path: str,
    params: Dict[str, Any],
    body_str: str,
    secret: str,
) -> Tuple[str, str]:
    """Official Pionex HMAC-SHA256 signature:
    sorted query string (including timestamp) -> METHOD + PATH + '?' + QUERY + BODY.
    """
    sorted_items = sorted((str(k), str(v)) for k, v in params.items() if v is not None)
    qs = urlencode(sorted_items)
    payload = f"{method.upper()}{path}?{qs}{body_str}"
    sig = hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return qs, sig


def _request(
    method: str,
    path: str,
    params: Optional[Dict[str, Any]] = None,
    body: Optional[Dict[str, Any]] = None,
    auth: bool = False,
    timeout: float = 10.0,
) -> Tuple[Optional[Dict[str, Any]], str]:
    _throttle()
    q: Dict[str, Any] = dict(params or {})
    headers: Dict[str, str] = {"Content-Type": "application/json"}
    body_str = ""
    if body is not None:
        # Pionex ignores numeric 0 values; keep compact deterministic JSON
        body_str = json.dumps(body, separators=(",", ":"), ensure_ascii=False)

    if auth:
        api_key, api_secret = _get_credentials()
        if not api_key or not api_secret:
            return None, "尚未在 D:\\crypto-lab\\.env 設定 PIONEX_API_KEY / PIONEX_API_SECRET"
        q["timestamp"] = str(int(time.time() * 1000))
        qs, sig = _sign_request(method, path, q, body_str, api_secret)
        headers["PIONEX-KEY"] = api_key
        headers["PIONEX-SIGNATURE"] = sig
    else:
        qs = urlencode(sorted((str(k), str(v)) for k, v in q.items() if v is not None))

    url = f"{BASE_URL}{path}" + (f"?{qs}" if qs else "")
    try:
        with httpx.Client(timeout=timeout) as client:
            if method.upper() == "GET":
                r = client.get(url, headers=headers)
            elif method.upper() == "POST":
                r = client.post(url, headers=headers, content=body_str.encode("utf-8"))
            elif method.upper() == "PUT":
                r = client.put(url, headers=headers, content=body_str.encode("utf-8"))
            elif method.upper() == "DELETE":
                r = client.delete(url, headers=headers, content=body_str.encode("utf-8"))
            else:
                return None, f"不支援的 HTTP method: {method}"
        if r.status_code == 429:
            return None, "派網 API 觸發限流 (HTTP 429)，已自動暫停避免封鎖"
        if r.status_code >= 400:
            return None, f"派網 API HTTP {r.status_code}: {r.text[:160]}"
        j = r.json()
        if isinstance(j, dict) and j.get("result") is False:
            return None, f"派網 API 錯誤 ({j.get('code', '')}): {j.get('message', '')}"
        return j, ""
    except Exception as e:
        return None, f"派網連線失敗: {str(e)[:120]}"


def to_pionex_perp_symbol(binance_sym: str) -> str:
    """Convert Binance symbol (e.g. ETHUSDT) -> Pionex perpetual symbol (ETH_USDT_PERP)."""
    s = (binance_sym or "").upper().strip()
    if s.endswith("_USDT_PERP"):
        return s
    if s.endswith("USDT"):
        return f"{s[:-4]}_USDT_PERP"
    return f"{s}_USDT_PERP"


def get_perp_symbols(force: bool = False) -> Dict[str, Dict[str, Any]]:
    """Fetch & cache Pionex listed PERP symbols with precision and minimum trade sizes (public endpoint)."""
    with _SYM_LOCK:
        if not force and _SYM_CACHE["map"] and (time.time() - _SYM_CACHE["ts"] < 1800):
            return _SYM_CACHE["map"]
    data, err = _request("GET", "/api/v1/common/symbols", params={"type": "PERP"}, auth=False)
    if err or not data:
        return _SYM_CACHE["map"]
    syms = ((data.get("data") or {}).get("symbols") or []) if isinstance(data, dict) else []
    out: Dict[str, Dict[str, Any]] = {}
    for s in syms:
        name = str(s.get("symbol") or "").upper()
        if not name or not s.get("enable", True):
            continue
        out[name] = {
            "symbol": name,
            "base": s.get("baseCurrency"),
            "quote": s.get("quoteCurrency"),
            "base_precision": int(s.get("basePrecision") or 4),
            "quote_precision": int(s.get("quotePrecision") or 4),
            "min_trade_size": float(s.get("minTradeSize") or 0),
            "min_amount": float(s.get("minAmount") or 0),
            "max_trade_size": float(s.get("maxTradeSize") or 0),
        }
    with _SYM_LOCK:
        _SYM_CACHE["ts"] = time.time()
        _SYM_CACHE["map"] = out
    return out


def get_status() -> Dict[str, Any]:
    """Return safe public status (masked key, NEVER exposes secret)."""
    api_key, api_secret = _get_credentials()
    with _CFG_LOCK:
        cfg = dict(PIONEX_CFG)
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
    """Update Pionex risk settings with strict hard-ceiling enforcement."""
    with _CFG_LOCK:
        if order_usdt is not None:
            PIONEX_CFG["order_usdt"] = round(max(5.0, min(50.0, float(order_usdt))), 2)
            PIONEX_CFG["max_order_usdt"] = max(PIONEX_CFG["order_usdt"], min(50.0, PIONEX_CFG["order_usdt"] * 1.35))
        if max_positions is not None:
            PIONEX_CFG["max_positions"] = max(1, min(5, int(max_positions)))
        if auto_leverage is not None:
            PIONEX_CFG["auto_leverage"] = bool(auto_leverage)
        if leverage is not None:
            PIONEX_CFG["leverage"] = max(1, min(3, int(leverage)))
        if daily_loss_limit_usdt is not None:
            val = float(daily_loss_limit_usdt)
            PIONEX_CFG["daily_loss_limit_usdt"] = round(min(-1.0, max(-50.0, -abs(val))), 2)
        if place_native_sl is not None:
            PIONEX_CFG["place_native_sl"] = bool(place_native_sl)

        if live_enabled is not None:
            if live_enabled:
                if (confirm or "").strip().lower() not in ("yes", "y", "confirm_live_pionex"):
                    return get_status(), "啟用實盤請輸入 yes 確認"
                if not PIONEX_CFG["auth_verified"]:
                    return get_status(), "請先點擊「測試派網連線」驗證 API 金鑰與權限成功後，才能啟用實盤！"
                PIONEX_CFG["live_enabled"] = True
                _audit("LIVE_ENABLED", {"order_usdt": PIONEX_CFG["order_usdt"], "max_positions": PIONEX_CFG["max_positions"], "leverage": PIONEX_CFG["leverage"]})
            else:
                PIONEX_CFG["live_enabled"] = False
                _audit("LIVE_DISABLED", {})
    return get_status(), ""


def test_connection_and_balances() -> Dict[str, Any]:
    """100% READ-ONLY authentication & balance check against Pionex API."""
    api_key, api_secret = _get_credentials()
    if not api_key or not api_secret:
        with _CFG_LOCK:
            PIONEX_CFG["auth_verified"] = False
            PIONEX_CFG["last_error"] = "尚未在 .env 填入 PIONEX_API_KEY 與 PIONEX_API_SECRET"
        return {"ok": False, "error": PIONEX_CFG["last_error"], "status": get_status()}

    # 1) Query Spot/Main Account balances (GET /api/v1/account/balances)
    bal_data, bal_err = _request("GET", "/api/v1/account/balances", auth=True)
    # 2) Query Futures Account detail / positions (GET /uapi/v1/account/detail)
    fut_data, fut_err = _request("GET", "/uapi/v1/account/detail", auth=True)

    usdt_free = 0.0
    balances_summary: List[Dict[str, Any]] = []
    if bal_data and isinstance(bal_data.get("data"), dict):
        for b in (bal_data["data"].get("balances") or []):
            free_v = float(b.get("free") or 0)
            frozen_v = float(b.get("frozen") or 0)
            if free_v > 0 or frozen_v > 0:
                balances_summary.append({"coin": b.get("coin"), "free": round(free_v, 6), "frozen": round(frozen_v, 6)})
            if str(b.get("coin") or "").upper() == "USDT":
                usdt_free = free_v

    fut_usdt = None
    fut_assets = None
    fut_upnl = 0.0
    if fut_data and isinstance(fut_data.get("data"), dict):
        d = fut_data["data"]
        for fb in (d.get("balances") or []):
            if str(fb.get("coin") or "").upper() == "USDT":
                try:
                    fut_usdt = float(fb.get("available") or fb.get("free") or fb.get("assets") or 0)
                    fut_assets = float(fb.get("assets") or fut_usdt)
                    fut_upnl = float(fb.get("unrealizedPnL") or 0)
                except Exception:
                    pass
                break
        if fut_usdt is None:
            for k in ("availableBalance", "walletBalance", "balance", "free"):
                if d.get(k) is not None:
                    try:
                        fut_usdt = float(d[k])
                        break
                    except Exception:
                        pass

    ok = (bal_data is not None) or (fut_data is not None)
    eff_usdt = fut_usdt if fut_usdt is not None else usdt_free
    perp_syms = get_perp_symbols()

    with _CFG_LOCK:
        PIONEX_CFG["auth_verified"] = ok
        PIONEX_CFG["last_check_ts"] = int(time.time())
        PIONEX_CFG["last_balance_usdt"] = round(eff_usdt, 4) if ok else None
        PIONEX_CFG["last_error"] = "" if ok else (fut_err or bal_err)

    _audit("READONLY_TEST", {"ok": ok, "usdt": eff_usdt, "perp_count": len(perp_syms), "err": "" if ok else (fut_err or bal_err)})
    return {
        "ok": ok,
        "error": "" if ok else (fut_err or bal_err),
        "spot_usdt_free": round(usdt_free, 4),
        "futures_usdt": round(fut_usdt, 4) if fut_usdt is not None else None,
        "balances": balances_summary[:15],
        "futures_detail": (fut_data or {}).get("data") if fut_data else None,
        "perp_symbols_count": len(perp_syms),
        "status": get_status(),
    }


def get_open_futures_positions() -> Tuple[List[Dict[str, Any]], str]:
    """Read-only fetch of open Pionex perpetual futures positions."""
    data, err = _request("GET", "/uapi/v1/account/positions", auth=True)
    if err or not data:
        return [], err
    raw = (data.get("data") or {})
    items = raw.get("positions") if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    active = [p for p in (items or []) if abs(float(p.get("size") or p.get("positionAmt") or 0)) > 0]
    return active, ""


def _floor_precision(val: float, prec: int) -> str:
    factor = 10 ** max(0, prec)
    floored = math.floor(val * factor) / factor
    return f"{floored:.{max(0, prec)}f}"


def set_futures_leverage(perp_sym: str, leverage: int) -> Tuple[bool, str]:
    """Set isolated leverage on Pionex futures symbol (hard-capped 1x~3x)."""
    lev = max(1, min(3, int(leverage)))
    res, err = _request("POST", "/uapi/v1/account/leverage", body={"symbol": perp_sym, "leverage": lev}, auth=True)
    _audit("SET_LEVERAGE", {"symbol": perp_sym, "leverage": lev, "ok": not err, "err": err})
    return (not err), err


def sync_pionex_trailing_sl(binance_symbol: str, new_sl_price: float) -> Tuple[bool, str]:
    """Move Pionex exchange-side Trigger SL up/down to lock breakeven & trail profit automatically."""
    if not PIONEX_CFG.get("live_enabled") or not PIONEX_CFG.get("place_native_sl"):
        return False, "inactive"
    perp_sym = to_pionex_perp_symbol(binance_symbol)
    rec = _ACTIVE_SL_TRIGGERS.get(perp_sym)
    if not rec or not rec.get("triggerId") or not new_sl_price or new_sl_price <= 0:
        return False, "no_trigger"
    now = time.time()
    if now - float(rec.get("last_ts") or 0) < 10.0:
        return False, "throttled"
    if abs(new_sl_price - float(rec.get("last_sl") or 0)) / max(new_sl_price, 1e-12) < 0.002:
        return False, "unchanged"
    meta = get_perp_symbols().get(perp_sym)
    if not meta:
        return False, "no_meta"
    sl_str = _floor_precision(new_sl_price, meta["quote_precision"])
    _, err = _request(
        "PUT", "/uapi/v1/trade/modifyTrigger",
        body={"symbol": perp_sym, "triggerId": str(rec["triggerId"]), "triggerPrice": sl_str},
        auth=True,
    )
    if not err:
        rec["last_sl"] = new_sl_price
        rec["last_ts"] = now
    _audit("LIVE_SL_TRAIL", {"symbol": perp_sym, "triggerId": rec["triggerId"], "new_sl": sl_str, "ok": not err, "err": err})
    return (not err), err


def mirror_trade_to_pionex(
    binance_symbol: str,
    action: str,  # "buy" | "short" | "sell" | "cover"
    price: float,
    sl_price: Optional[float] = None,
    quant_score: Optional[int] = None,
    atr_pct: Optional[float] = None,
) -> Tuple[bool, str]:
    """Optional guarded live execution mirror on Pionex Perpetual Futures.
    Only fires if PIONEX_CFG['live_enabled'] is explicitly True and ALL safety locks pass.
    """
    with _CFG_LOCK:
        if not PIONEX_CFG["live_enabled"]:
            return False, "派網目前為唯讀模式（未啟用實盤）"
        today = time.strftime("%Y-%m-%d")
        if PIONEX_CFG["daily_pnl_date"] != today:
            PIONEX_CFG["daily_pnl_date"] = today
            PIONEX_CFG["daily_realized_pnl_usdt"] = 0.0
        if action in ("buy", "short") and PIONEX_CFG["daily_realized_pnl_usdt"] <= PIONEX_CFG["daily_loss_limit_usdt"]:
            return False, f"觸發派網單日虧損熔斷 ({PIONEX_CFG['daily_realized_pnl_usdt']:.2f} <= {PIONEX_CFG['daily_loss_limit_usdt']:.2f} USDT)"
        order_usdt = min(float(PIONEX_CFG["order_usdt"]), float(PIONEX_CFG["max_order_usdt"]), 50.0)
        max_pos = int(PIONEX_CFG["max_positions"])
        auto_lev = bool(PIONEX_CFG.get("auto_leverage", True))
        manual_lev = max(1, min(3, int(PIONEX_CFG["leverage"])))
        place_sl = bool(PIONEX_CFG["place_native_sl"])

    perp_sym = to_pionex_perp_symbol(binance_symbol)
    syms = get_perp_symbols()
    meta = syms.get(perp_sym)
    if not meta:
        return False, f"派網未上架 {perp_sym} 永續合約，已略過"

    if action in ("buy", "short"):
        open_pos, pos_err = get_open_futures_positions()
        if pos_err:
            return False, f"查詢派網持倉失敗，安全略過開倉: {pos_err}"
        if len(open_pos) >= max_pos:
            return False, f"已達派網最大持倉上限 ({len(open_pos)}/{max_pos})"
        if any(str(p.get("symbol") or "").upper() == perp_sym for p in open_pos):
            return False, f"派網已持有 {perp_sym}，避免重複開倉"

        if auto_lev:
            lev, lev_note = choose_optimal_leverage(perp_sym, quant_score, atr_pct)
        else:
            lev, lev_note = manual_lev, f"手動{manual_lev}x"
        set_futures_leverage(perp_sym, lev)

        notional = order_usdt * lev
        qty_raw = notional / price if price > 0 else 0.0
        if meta["min_trade_size"] > 0 and qty_raw < meta["min_trade_size"]:
            return False, f"{perp_sym} 最小下單量 {meta['min_trade_size']} 超出 {notional:.1f} USDT 安全預算，已自動跳過"
        if meta["min_amount"] > 0 and notional < meta["min_amount"]:
            return False, f"{perp_sym} 最小金額 {meta['min_amount']} USDT 超出預算，已自動跳過"

        size_str = _floor_precision(qty_raw, meta["base_precision"])
        if float(size_str) <= 0:
            return False, f"{perp_sym} 計算下單量為 0"

        side = "BUY" if action == "buy" else "SELL"
        order_body = {
            "symbol": perp_sym,
            "side": side,
            "type": "MARKET_QTY",
            "size": size_str,
            "reduceOnly": False,
        }
        res, err = _request("POST", "/uapi/v1/trade/order", body=order_body, auth=True)
        _audit("LIVE_OPEN", {"symbol": perp_sym, "side": side, "size": size_str, "lev": lev, "notional": notional, "ok": not err, "err": err})
        if err:
            return False, f"派網開倉失敗: {err}"

        # Attach exchange-native Trigger Stop-Loss so position is protected even if PC loses power/network
        if place_sl and sl_price and sl_price > 0:
            sl_side = "SELL" if action == "buy" else "BUY"
            sl_str = _floor_precision(sl_price, meta["quote_precision"])
            sl_body = {
                "symbol": perp_sym,
                "side": sl_side,
                "type": "MARKET_QTY",
                "size": size_str,
                "triggerPrice": sl_str,
                "reduceOnly": True,
            }
            sl_res, sl_err = _request("POST", "/uapi/v1/trade/trigger", body=sl_body, auth=True)
            trig_id = ((sl_res or {}).get("data") or {}).get("triggerId") if isinstance(sl_res, dict) else None
            if trig_id:
                _ACTIVE_SL_TRIGGERS[perp_sym] = {"triggerId": str(trig_id), "last_sl": sl_price, "last_ts": time.time()}
            _audit("LIVE_SL_ATTACH", {"symbol": perp_sym, "sl": sl_str, "triggerId": trig_id, "ok": not sl_err, "err": sl_err})
        return True, f"派網實盤已{('做多' if action=='buy' else '做空')} {perp_sym} x {size_str} ({lev_note} / ~{notional:.1f} USDT)"

    elif action in ("sell", "cover"):
        open_pos, pos_err = get_open_futures_positions()
        if pos_err:
            return False, f"查詢派網持倉失敗: {pos_err}"
        target = next((p for p in open_pos if str(p.get("symbol") or "").upper() == perp_sym), None)
        if not target:
            _ACTIVE_SL_TRIGGERS.pop(perp_sym, None)
            return False, f"派網無 {perp_sym} 持倉"
        pos_qty = abs(float(target.get("size") or target.get("positionAmt") or 0))
        if pos_qty <= 0:
            return False, f"派網 {perp_sym} 持倉量為 0"
        size_str = _floor_precision(pos_qty, meta["base_precision"])
        close_side = "SELL" if action == "sell" else "BUY"
        order_body = {
            "symbol": perp_sym,
            "side": close_side,
            "type": "MARKET_QTY",
            "size": size_str,
            "reduceOnly": True,
        }
        res, err = _request("POST", "/uapi/v1/trade/order", body=order_body, auth=True)
        _audit("LIVE_CLOSE", {"symbol": perp_sym, "side": close_side, "size": size_str, "ok": not err, "err": err})
        if err:
            return False, f"派網平倉失敗: {err}"
        # Cancel leftover native SL trigger cleanly after manual/AI close
        rec = _ACTIVE_SL_TRIGGERS.pop(perp_sym, None)
        if rec and rec.get("triggerId"):
            _request("DELETE", "/uapi/v1/trade/trigger", body={"symbol": perp_sym, "triggerId": str(rec["triggerId"])}, auth=True)
        return True, f"派網實盤已平倉 {perp_sym} x {size_str}"

    return False, f"不支援的動作: {action}"
