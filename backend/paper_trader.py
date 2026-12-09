import json
import threading
import time
from pathlib import Path
from typing import Any, Dict

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "paper_journal.json"


def _default_state(initial_cash: float = 2000.0) -> Dict[str, Any]:
    return {
        "initial_cash": float(initial_cash),
        "cash": float(initial_cash),
        "positions": {},  # symbol -> {"qty": float, "avg_price": float, "market": str}
        "trades": [],     # list of trade dicts with review notes
    }


def load_state() -> Dict[str, Any]:
    if not DATA_FILE.exists():
        DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
        state = _default_state()
        save_state(state)
        return state
    try:
        return json.loads(DATA_FILE.read_text(encoding="utf-8"))
    except Exception:
        state = _default_state()
        save_state(state)
        return state


def save_state(state: Dict[str, Any]) -> None:
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    DATA_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def reset_account(initial_cash: float = 2000.0) -> Dict[str, Any]:
    state = _default_state(initial_cash)
    save_state(state)
    return state


def _execute_paper_trade_unlocked(
    market: str,
    symbol: str,
    side: str,
    price: float,
    amount: float,
    fee_rate: float = 0.001,
    note: str = "",
) -> Dict[str, Any]:
    state = load_state()
    if price <= 0 or amount <= 0:
        raise ValueError("價格與金額必須大於 0")

    pos = state["positions"].get(symbol, {"qty": 0.0, "avg_price": 0.0, "market": market})
    trade_id = f"T{int(time.time() * 1000)}"
    ts = int(time.time())

    if side == "buy":
        if amount > state["cash"]:
            raise ValueError(f"模擬現金不足（目前可用：{state['cash']:.2f}）")
        fee = amount * fee_rate
        qty = (amount - fee) / price
        total_cost = pos["qty"] * pos["avg_price"] + (amount - fee)
        new_qty = pos["qty"] + qty
        pos["qty"] = new_qty
        pos["avg_price"] = total_cost / new_qty if new_qty > 0 else price
        pos["market"] = market
        state["positions"][symbol] = pos
        state["cash"] = round(state["cash"] - amount, 4)
        pnl = None
    elif side == "sell":
        if pos["qty"] <= 0:
            raise ValueError(f"目前沒有持有 {symbol}，無法賣出")
        qty = min(pos["qty"], amount / price)
        gross = qty * price
        fee = gross * fee_rate
        pnl = round((price - pos["avg_price"]) * qty - fee, 4)
        pos["qty"] = round(pos["qty"] - qty, 8)
        if pos["qty"] <= 1e-8:
            state["positions"].pop(symbol, None)
        else:
            state["positions"][symbol] = pos
        state["cash"] = round(state["cash"] + gross - fee, 4)
    else:
        raise ValueError("side 必須為 buy 或 sell")

    trade = {
        "id": trade_id,
        "time": ts,
        "market": market,
        "symbol": symbol,
        "side": side,
        "price": round(price, 6),
        "qty": round(qty, 6),
        "fee": round(fee, 4),
        "pnl": pnl,
        "note": note,
    }
    state["trades"].insert(0, trade)
    save_state(state)
    return state


def update_trade_note(trade_id: str, note: str) -> Dict[str, Any]:
    state = load_state()
    for t in state["trades"]:
        if t["id"] == trade_id:
            t["note"] = note
            break
    save_state(state)
    return state


# Serialises paper-account writes so the background auto-trader and manual UI orders never collide.
TRADE_LOCK = threading.RLock()


def execute_paper_trade(
    market: str,
    symbol: str,
    side: str,
    price: float,
    amount: float,
    fee_rate: float = 0.001,
    note: str = "",
) -> Dict[str, Any]:
    with TRADE_LOCK:
        return _execute_paper_trade_unlocked(
            market=market, symbol=symbol, side=side, price=price,
            amount=amount, fee_rate=fee_rate, note=note,
        )
