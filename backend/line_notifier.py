"""Official LINE Messaging API Push Notifier for Crypto-Lab.

Uses LINE Official Account Messaging API (`POST https://api.line.me/v2/bot/message/push`),
since legacy LINE Notify was permanently discontinued on 2025-03-31.

Free tier includes 200 push messages/month. Built-in deduplication & high-value event
filtering ensure zero quota waste while alerting immediately on:
  - Live Binance opens, 4-stage TP1/TP2/TP3 harvests, and full closes
  - Binance orphan-position detection & automatic Algo SL protection
  - Binance -2015 IP rotation alerts (with new public IP attached!)
  - Daily drawdown circuit-breaker triggers
  - Auto-LoRA fine-tuning start & completion events
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
STATE_FILE = PROJECT_ROOT / "data" / "line_notify_state.json"
LINE_PUSH_URL = "https://api.line.me/v2/bot/message/push"

_LOCK = threading.Lock()
_DEDUP_TS: Dict[str, float] = {}


def _load_env() -> Dict[str, str]:
    env = dict(os.environ)
    if ENV_FILE.exists():
        for raw in ENV_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = raw.strip()
            if not ln or ln.startswith("#") or "=" not in ln:
                continue
            k, v = ln.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def _load_state() -> Dict[str, Any]:
    now_ym = datetime.now().strftime("%Y-%m")
    st: Dict[str, Any] = {
        "month": now_ym,
        "month_sent": 0,
        "monthly_quota_hint": 200,
        "last_sent_ts": None,
        "last_event": "",
        "last_message": "",
        "last_error": "",
        "detected_user_id": "",
        "recent": [],
    }
    if STATE_FILE.exists():
        try:
            saved = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                st.update(saved)
        except Exception:
            pass
    if st.get("month") != now_ym:
        st["month"] = now_ym
        st["month_sent"] = 0
    return st


def _save_state(st: Dict[str, Any]) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_name(f"{STATE_FILE.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, STATE_FILE)
    finally:
        try:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        except Exception:
            pass


def _get_creds() -> Tuple[str, str, bool]:
    env = _load_env()
    token = (env.get("LINE_CHANNEL_ACCESS_TOKEN") or "").strip()
    user_id = (env.get("LINE_USER_ID") or "").strip()
    if not user_id:
        with _LOCK:
            user_id = str(_load_state().get("detected_user_id") or "").strip()
    enabled = (env.get("LINE_NOTIFY_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off"))
    return token, user_id, enabled


def get_status() -> Dict[str, Any]:
    token, user_id, enabled = _get_creds()
    with _LOCK:
        st = _load_state()
    configured = bool(token and user_id)
    return {
        "configured": configured,
        "has_token": bool(token),
        "has_user_id": bool(user_id),
        "user_id_masked": (user_id[:6] + "****" + user_id[-4:]) if len(user_id) >= 12 else ("已設定" if user_id else ""),
        "enabled": enabled,
        "active": bool(configured and enabled),
        "month": st.get("month"),
        "month_sent": int(st.get("month_sent") or 0),
        "monthly_quota_hint": int(st.get("monthly_quota_hint") or 200),
        "last_sent_ts": st.get("last_sent_ts"),
        "last_event": st.get("last_event", ""),
        "last_error": st.get("last_error", ""),
        "detected_user_id": st.get("detected_user_id", ""),
        "recent": (st.get("recent") or [])[:8],
    }


def record_webhook_user_id(user_id: str) -> None:
    uid = (user_id or "").strip()
    if not uid or not uid.startswith("U"):
        return
    with _LOCK:
        st = _load_state()
        st["detected_user_id"] = uid
        _save_state(st)


def send_line_push(
    event: str,
    text: str,
    dedup_key: str = "",
    cooldown_sec: float = 0.0,
) -> Tuple[bool, str]:
    """Synchronously push a formatted text message via official LINE Messaging API."""
    token, user_id, enabled = _get_creds()
    if not enabled:
        return False, "LINE 推播已停用 (LINE_NOTIFY_ENABLED=false)"
    if not token or not user_id:
        missing = []
        if not token:
            missing.append("LINE_CHANNEL_ACCESS_TOKEN")
        if not user_id:
            missing.append("LINE_USER_ID")
        return False, f"尚未在 .env 設定 {' / '.join(missing)}"

    now = time.time()
    if dedup_key and cooldown_sec > 0:
        with _LOCK:
            last_t = _DEDUP_TS.get(dedup_key, 0.0)
            if now - last_t < cooldown_sec:
                return False, "dedup_cooldown"
            _DEDUP_TS[dedup_key] = now

    ts_str = datetime.now().strftime("%m/%d %H:%M:%S")
    body_text = f"[{ts_str}] {text.strip()}"
    if len(body_text) > 1900:
        body_text = body_text[:1895] + "..."

    try:
        with httpx.Client(timeout=8.0) as client:
            r = client.post(
                LINE_PUSH_URL,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
                json={
                    "to": user_id,
                    "messages": [{"type": "text", "text": body_text}],
                },
            )
        if r.status_code >= 400:
            err_msg = f"LINE API HTTP {r.status_code}: {r.text[:140]}"
            with _LOCK:
                st = _load_state()
                st["last_error"] = err_msg
                _save_state(st)
            return False, err_msg

        with _LOCK:
            st = _load_state()
            st["month_sent"] = int(st.get("month_sent") or 0) + 1
            st["last_sent_ts"] = int(now)
            st["last_event"] = event
            st["last_message"] = body_text[:120]
            st["last_error"] = ""
            rec = list(st.get("recent") or [])
            rec.insert(0, {"time": int(now), "event": event, "text": body_text[:140]})
            st["recent"] = rec[:15]
            _save_state(st)
        return True, "ok"
    except Exception as e:
        err_msg = f"LINE 連線失敗: {str(e)[:120]}"
        with _LOCK:
            st = _load_state()
            st["last_error"] = err_msg
            _save_state(st)
        return False, err_msg


def notify_async(
    event: str,
    text: str,
    dedup_key: str = "",
    cooldown_sec: float = 0.0,
) -> None:
    """Fire-and-forget LINE push (zero latency impact on millisecond trading!)."""
    token, user_id, enabled = _get_creds()
    if not (enabled and token and user_id):
        return
    threading.Thread(
        target=send_line_push,
        args=(event, text, dedup_key, cooldown_sec),
        daemon=True,
        name=f"line-push-{event}",
    ).start()
