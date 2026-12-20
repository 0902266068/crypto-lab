"""Deliverable 5: Shadow Mode Trading Logger & Small-Account Risk Guardrails.

Records >= 100 paper/shadow signals BEFORE any live capital deployment:
  - Logs BOTH approved signals and rejected signals (counterfactual `would_be_ret_if_rejected`)
  - Tracks signal price (`sig_px`) vs actual fill price (`fill_px`) and realized `slip_pct`
  - Enforces strict small-account risk rules (59 USDT stage):
      * Max 2 simultaneous positions (low correlation; altcoin longs grouped as 1 risk group)
      * Single-trade risk <= 1% equity; fixed volatility-targeted leverage 2x~3x (NOT AI-decided)
      * Single exit (TP / SL / time stop; NO 4-stage partial TP on micro notionals)
      * 3 consecutive losses -> daily halt; weekly drawdown <= -8% -> 7-day halt
      * Parameter/capital/engine freeze until 100 clean trades completed.
"""
from __future__ import annotations

import csv
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
SHADOW_CSV = ROOT / "data" / "shadow_trades.csv"
SHADOW_STATE_JSON = ROOT / "data" / "shadow_state.json"

SHADOW_COLS: List[str] = [
    "ts", "symbol", "engine", "side", "p_win", "thr", "approved",
    "sig_px", "fill_px", "slip_pct", "fee_pct", "funding_paid",
    "exit_reason", "net_ret", "would_be_ret_if_rejected",
]

SMALL_ACCOUNT_RULES: Dict[str, Any] = {
    "max_positions": 2,
    "max_alt_long_group": 1,       # Altcoin longs treated as 1 correlated risk group
    "risk_per_trade_pct": 0.01,    # <= 1% equity risk per trade
    "min_leverage": 2,
    "max_leverage": 3,             # Fixed volatility-targeted 2x~3x (NOT AI-decided)
    "single_exit_only": True,      # Disable 4-stage partial TP on micro account
    "consec_loss_daily_halt": 3,   # 3 consecutive losses -> halt for rest of day
    "weekly_dd_halt_pct": -0.08,   # -8% weekly drawdown -> halt for 7 days
    "min_clean_trades_gate": 100,  # No capital/engine/param changes before 100 clean trades
}

_LOCK = threading.Lock()


def vol_targeted_leverage(atr_pct: float) -> int:
    """Deterministic volatility-targeted leverage strictly capped at 2x~3x (zero LLM subjectivity)."""
    if atr_pct is None or atr_pct <= 0:
        return 2
    return 3 if atr_pct <= 1.5 else 2


def _load_state() -> Dict[str, Any]:
    if SHADOW_STATE_JSON.exists():
        try:
            return json.loads(SHADOW_STATE_JSON.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "consec_losses": 0,
        "daily_halt_until": 0,
        "weekly_halt_until": 0,
        "week_peak_equity": 59.2,
        "current_equity": 59.2,
        "clean_trades_count": 0,
        "open_shadow": {},        # sym -> active approved shadow trade
        "pending_rejected": [],   # counterfactual rejected signals awaiting tmax resolution
    }


def _save_state(st: Dict[str, Any]) -> None:
    SHADOW_STATE_JSON.parent.mkdir(parents=True, exist_ok=True)
    SHADOW_STATE_JSON.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")


def _ensure_csv_header() -> None:
    SHADOW_CSV.parent.mkdir(parents=True, exist_ok=True)
    if not SHADOW_CSV.exists() or SHADOW_CSV.stat().st_size == 0:
        with SHADOW_CSV.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(SHADOW_COLS)


def append_shadow_row(row: Dict[str, Any]) -> None:
    with _LOCK:
        _ensure_csv_header()
        with SHADOW_CSV.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=SHADOW_COLS, extrasaction="ignore")
            w.writerow({k: row.get(k, "") for k in SHADOW_COLS})


def check_small_account_guard(
    symbol: str,
    side: int,
    open_positions: Dict[str, Dict[str, Any]],
    equity_usdt: float,
) -> Tuple[bool, str]:
    """Enforce hard small-account portfolio & drawdown circuit breakers."""
    now = int(time.time())
    with _LOCK:
        st = _load_state()
        if now < int(st.get("weekly_halt_until") or 0):
            rem_h = (int(st["weekly_halt_until"]) - now) / 3600.0
            return False, f"觸發週回撤 -8% 停機保護（剩餘 {rem_h:.1f} 小時）"
        if now < int(st.get("daily_halt_until") or 0):
            rem_h = (int(st["daily_halt_until"]) - now) / 3600.0
            return False, f"觸發連虧 3 筆當日停機保護（剩餘 {rem_h:.1f} 小時）"

        # Update weekly drawdown tracker
        peak = max(float(st.get("week_peak_equity") or equity_usdt), equity_usdt)
        st["week_peak_equity"] = peak
        st["current_equity"] = equity_usdt
        if peak > 0 and (equity_usdt - peak) / peak <= SMALL_ACCOUNT_RULES["weekly_dd_halt_pct"]:
            st["weekly_halt_until"] = now + 7 * 86400
            _save_state(st)
            return False, "觸發週回撤 <= -8% 強制停機一週"
        _save_state(st)

    if len(open_positions) >= SMALL_ACCOUNT_RULES["max_positions"]:
        return False, f"小資金上限：同時最多 {SMALL_ACCOUNT_RULES['max_positions']} 倉"

    # Low-correlation guard: all altcoin longs share 1 risk group
    if side == 1 and symbol.upper() != "BTCUSDT":
        alt_longs = sum(
            1 for s, p in open_positions.items()
            if s.upper() != "BTCUSDT" and str(p.get("side", "long")).lower() in ("long", "buy", "1")
        )
        if alt_longs >= SMALL_ACCOUNT_RULES["max_alt_long_group"]:
            return False, "相關性控管：山寨幣多單視為同一風險群組（上限 1 檔）"

    return True, "OK"


def record_closed_trade_outcome(net_pnl_usdt: float, new_equity_usdt: float) -> Dict[str, Any]:
    """Update consecutive-loss counter, weekly DD halt, and 100-trade progress."""
    now = int(time.time())
    with _LOCK:
        st = _load_state()
        st["clean_trades_count"] = int(st.get("clean_trades_count") or 0) + 1
        st["current_equity"] = new_equity_usdt
        st["week_peak_equity"] = max(float(st.get("week_peak_equity") or new_equity_usdt), new_equity_usdt)
        if net_pnl_usdt <= 0:
            st["consec_losses"] = int(st.get("consec_losses") or 0) + 1
            if st["consec_losses"] >= SMALL_ACCOUNT_RULES["consec_loss_daily_halt"]:
                # Halt until end of current UTC day (or minimum 12h)
                sec_left = max(43200, 86400 - (now % 86400))
                st["daily_halt_until"] = now + sec_left
                st["consec_losses"] = 0
        else:
            st["consec_losses"] = 0
        peak = float(st["week_peak_equity"])
        if peak > 0 and (new_equity_usdt - peak) / peak <= SMALL_ACCOUNT_RULES["weekly_dd_halt_pct"]:
            st["weekly_halt_until"] = now + 7 * 86400
        _save_state(st)
        return dict(st)


def summarize_shadow_log() -> Dict[str, Any]:
    """Audit accumulated shadow trades (>=100 required before live graduation)."""
    if not SHADOW_CSV.exists():
        return {"total_rows": 0, "approved_closed": 0, "rejected_tracked": 0, "ready_for_live_review": False}
    import pandas as pd
    df = pd.read_csv(SHADOW_CSV)
    if df.empty:
        return {"total_rows": 0, "approved_closed": 0, "rejected_tracked": 0, "ready_for_live_review": False}
    app = df[df["approved"].astype(str).str.lower().isin(["true", "1"])]
    rej = df[~df["approved"].astype(str).str.lower().isin(["true", "1"])]
    app_ret = pd.to_numeric(app["net_ret"], errors="coerce").dropna()
    rej_ret = pd.to_numeric(rej["would_be_ret_if_rejected"], errors="coerce").dropna()
    slip = pd.to_numeric(app["slip_pct"], errors="coerce").dropna()
    return {
        "total_rows": int(len(df)),
        "approved_closed": int(len(app_ret)),
        "approved_mean_net_ret": round(float(app_ret.mean()), 6) if len(app_ret) else None,
        "approved_wr": round(float((app_ret > 0).mean()), 4) if len(app_ret) else None,
        "avg_realized_slip_pct": round(float(slip.mean()), 6) if len(slip) else None,
        "rejected_tracked": int(len(rej_ret)),
        "rejected_counterfactual_mean_ret": round(float(rej_ret.mean()), 6) if len(rej_ret) else None,
        "ready_for_live_review": bool(len(app_ret) >= SMALL_ACCOUNT_RULES["min_clean_trades_gate"]),
    }
