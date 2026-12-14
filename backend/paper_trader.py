import copy
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "paper_journal.json"
BACKUP_FILE = Path(__file__).resolve().parent.parent / "data" / "paper_journal.json.bak"

# Serialises ALL paper-account reads & writes so background auto-trader, WebSocket ticks,
# parallel AI patrol, and manual UI orders NEVER collide or corrupt the journal.
TRADE_LOCK = threading.RLock()
_STATE_CACHE: Optional[Dict[str, Any]] = None


def _default_state(initial_cash: float = 2000.0) -> Dict[str, Any]:
    return {
        "initial_cash": float(initial_cash),
        "cash": float(initial_cash),
        "positions": {},  # symbol -> {"qty": float, "avg_price": float, "market": str, ...}
        "trades": [],     # list of trade dicts with review notes
    }


def _atomic_write_json(path: Path, payload: Dict[str, Any], backup: Optional[Path] = None) -> None:
    """Crash-safe & race-safe atomic JSON write (temp file -> fsync -> os.replace + backup mirror)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, indent=2)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as f:
            f.write(raw)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        # Retry os.replace briefly in case Windows AV/indexer holds a transient read handle
        last_err: Optional[Exception] = None
        for _ in range(5):
            try:
                os.replace(tmp_path, path)
                last_err = None
                break
            except PermissionError as e:
                last_err = e
                time.sleep(0.03)
        if last_err is not None:
            raise last_err
        if backup is not None:
            bak_tmp = backup.with_name(f"{backup.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            try:
                bak_tmp.write_text(raw, encoding="utf-8")
                os.replace(bak_tmp, backup)
            except Exception:
                try:
                    bak_tmp.unlink(missing_ok=True)
                except Exception:
                    pass
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


def _read_valid_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "cash" in data and isinstance(data.get("positions"), dict) and isinstance(data.get("trades"), list):
            return data
    except Exception:
        return None
    return None


def load_state() -> Dict[str, Any]:
    """Thread-safe state loader backed by RAM cache + backup auto-recovery.
    NEVER silently resets the account to $2000 on transient read/parse errors!
    """
    global _STATE_CACHE
    with TRADE_LOCK:
        if _STATE_CACHE is not None:
            return copy.deepcopy(_STATE_CACHE)

        data = _read_valid_json(DATA_FILE)
        if data is not None:
            _STATE_CACHE = data
            return copy.deepcopy(_STATE_CACHE)

        # Try recovering from backup before ever falling back to default
        bak = _read_valid_json(BACKUP_FILE)
        if bak is not None:
            print("[paper_trader] WARNING: Recovered paper_journal.json from .bak mirror!")
            _STATE_CACHE = bak
            _atomic_write_json(DATA_FILE, _STATE_CACHE, backup=None)
            return copy.deepcopy(_STATE_CACHE)

        # Only initialize default state when BOTH main file and backup genuinely do not exist
        if not DATA_FILE.exists() and not BACKUP_FILE.exists():
            _STATE_CACHE = _default_state()
            _atomic_write_json(DATA_FILE, _STATE_CACHE, backup=BACKUP_FILE)
            return copy.deepcopy(_STATE_CACHE)

        # If files exist but are unreadable, preserve an emergency copy instead of silently wiping
        print("[paper_trader] ERROR: paper_journal.json unreadable and no valid backup; preserving corrupt copy.")
        try:
            corrupt_copy = DATA_FILE.with_name(f"paper_journal_corrupt_{int(time.time())}.json")
            corrupt_copy.write_bytes(DATA_FILE.read_bytes())
        except Exception:
            pass
        _STATE_CACHE = _default_state()
        _atomic_write_json(DATA_FILE, _STATE_CACHE, backup=BACKUP_FILE)
        return copy.deepcopy(_STATE_CACHE)


def save_state(state: Dict[str, Any]) -> None:
    global _STATE_CACHE
    with TRADE_LOCK:
        _STATE_CACHE = copy.deepcopy(state)
        _atomic_write_json(DATA_FILE, _STATE_CACHE, backup=BACKUP_FILE)


def reset_account(initial_cash: float = 2000.0) -> Dict[str, Any]:
    """Explicit user-requested account reset (thread-safe & atomic)."""
    global _STATE_CACHE
    with TRADE_LOCK:
        state = _default_state(initial_cash)
        _STATE_CACHE = copy.deepcopy(state)
        _atomic_write_json(DATA_FILE, _STATE_CACHE, backup=BACKUP_FILE)
        return copy.deepcopy(state)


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

    pos = state["positions"].get(
        symbol, {"qty": 0.0, "avg_price": 0.0, "market": market, "side": "long", "margin": 0.0, "opened_at": 0}
    )
    pos_side = pos.get("side", "long")
    trade_id = f"T{int(time.time() * 1000)}"
    ts = int(time.time())

    if side == "buy":
        if pos["qty"] > 0 and pos_side == "short":
            raise ValueError(f"目前持有 {symbol} 空單，請先平空（cover）再開多")
        if amount > state["cash"]:
            raise ValueError(f"模擬現金不足（目前可用：{state['cash']:.2f}）")
        fee = amount * fee_rate
        qty = (amount - fee) / price
        total_cost = pos["qty"] * pos["avg_price"] + (amount - fee)
        new_qty = pos["qty"] + qty
        pos["qty"] = new_qty
        pos["avg_price"] = total_cost / new_qty if new_qty > 0 else price
        pos["market"] = market
        pos["side"] = "long"
        pos["opened_at"] = pos.get("opened_at") or ts
        state["positions"][symbol] = pos
        state["cash"] = round(max(0.0, state["cash"] - amount), 4)
        pnl = None
    elif side == "sell":
        if pos["qty"] <= 0 or pos_side != "long":
            raise ValueError(f"目前沒有持有 {symbol} 多單，無法賣出")
        qty = min(pos["qty"], amount / price)
        if amount >= pos["qty"] * price * 0.999:
            qty = pos["qty"]
        gross = qty * price
        fee = gross * fee_rate
        pnl = round((price - pos["avg_price"]) * qty - fee, 4)
        pos["qty"] = round(pos["qty"] - qty, 8)
        if pos["qty"] <= 1e-8:
            state["positions"].pop(symbol, None)
        else:
            state["positions"][symbol] = pos
        state["cash"] = round(state["cash"] + gross - fee, 4)
    elif side == "short":
        if pos["qty"] > 0 and pos_side == "long":
            raise ValueError(f"目前持有 {symbol} 多單，請先賣出平多再開空")
        if amount > state["cash"]:
            raise ValueError(f"模擬現金（保證金）不足（目前可用：{state['cash']:.2f}）")
        fee = amount * fee_rate
        net_margin = amount - fee
        qty = net_margin / price
        total_notional = pos["qty"] * pos["avg_price"] + net_margin
        new_qty = pos["qty"] + qty
        pos["qty"] = new_qty
        pos["avg_price"] = total_notional / new_qty if new_qty > 0 else price
        pos["margin"] = round(float(pos.get("margin") or 0.0) + net_margin, 4)
        pos["market"] = market
        pos["side"] = "short"
        pos["opened_at"] = pos.get("opened_at") or ts
        state["positions"][symbol] = pos
        state["cash"] = round(max(0.0, state["cash"] - amount), 4)
        pnl = None
    elif side == "cover":
        if pos["qty"] <= 0 or pos_side != "short":
            raise ValueError(f"目前沒有持有 {symbol} 空單，無法平空")
        qty = min(pos["qty"], amount / price)
        if amount >= pos["qty"] * price * 0.999:
            qty = pos["qty"]
        ratio = qty / pos["qty"] if pos["qty"] > 0 else 1.0
        cur_margin = float(pos.get("margin") or (pos["qty"] * pos["avg_price"]))
        released_margin = cur_margin * ratio
        gross_pnl = (pos["avg_price"] - price) * qty
        fee = (qty * price) * fee_rate
        pnl = round(gross_pnl - fee, 4)
        returned_cash = max(0.0, released_margin + gross_pnl - fee)
        pos["qty"] = round(pos["qty"] - qty, 8)
        pos["margin"] = round(max(0.0, cur_margin - released_margin), 4)
        if pos["qty"] <= 1e-8:
            state["positions"].pop(symbol, None)
        else:
            state["positions"][symbol] = pos
        state["cash"] = round(state["cash"] + returned_cash, 4)
    else:
        raise ValueError("side 必須為 buy、sell、short 或 cover")

    trade = {
        "id": trade_id,
        "time": ts,
        "market": market,
        "symbol": symbol,
        "side": side,
        "price": round(price, 10),
        "qty": round(qty, 6),
        "fee": round(fee, 4),
        "pnl": pnl,
        "note": note,
    }
    state["trades"].insert(0, trade)
    # Keep up to 1000 trades so history & AI learning never lose data while keeping file fast
    if len(state["trades"]) > 1000:
        state["trades"] = state["trades"][:1000]
    save_state(state)
    return state


def update_position_meta(symbol: str, **kwargs) -> Dict[str, Any]:
    """Thread-safe update of dynamic SL/TP, peak PnL, or autonomous AI review notes on an open position."""
    with TRADE_LOCK:
        state = load_state()
        pos = state.get("positions", {}).get(symbol)
        if not pos:
            return state
        changed = False
        for k, v in kwargs.items():
            if v is not None and pos.get(k) != v:
                pos[k] = v
                changed = True
        if changed:
            state["positions"][symbol] = pos
            save_state(state)
        return state


def update_trade_note(trade_id: str, note: str) -> Dict[str, Any]:
    with TRADE_LOCK:
        state = load_state()
        for t in state["trades"]:
            if t["id"] == trade_id:
                t["note"] = note
                break
        save_state(state)
        return state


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
