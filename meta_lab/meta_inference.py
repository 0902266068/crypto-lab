"""Deliverable 3 (Inference): Local Frozen LightGBM + Isotonic Meta-Labeling Filter.

Replaces real-time LLM gate with deterministic, sub-5ms calibrated probability filtering:
  - Loads frozen calibrated model bundle (`meta_lab/models/meta_<tf>_<side>.pkl`)
  - Computes strictly causal <=21 features on last closed bar (identical to training pipeline)
  - Outputs calibrated P(win), frozen threshold `thr`, `approved`, single-exit `sl_px`/`tp_px`,
    and deterministic volatility-targeted leverage (2x~3x, never LLM-decided).
  - Respects `gate_report.json` strictly: if `live_deployment_allowed` is False, forces shadow-only mode!
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from meta_lab.pipeline import ENGINE_MAP, FEATURE_COLS, compute_features
from meta_lab.shadow_logger import vol_targeted_leverage

META_DIR = Path(__file__).resolve().parent
MODEL_DIR = META_DIR / "models"
GATE_REPORT_PATH = META_DIR / "gate_report.json"

_LOADED_BUNDLES: Dict[str, Dict[str, Any]] = {}


def is_live_allowed() -> bool:
    if not GATE_REPORT_PATH.exists():
        return False
    try:
        rep = json.loads(GATE_REPORT_PATH.read_text(encoding="utf-8"))
        return bool(rep.get("live_deployment_allowed", False))
    except Exception:
        return False


def load_bundle(tf_key: str, side: int) -> Optional[Dict[str, Any]]:
    sname = "long" if side == 1 else "short"
    key = f"{tf_key.lower()}_{sname}"
    if key in _LOADED_BUNDLES:
        return _LOADED_BUNDLES[key]
    mp = MODEL_DIR / f"meta_{key}.pkl"
    if not mp.exists():
        return None
    with mp.open("rb") as fh:
        bundle = pickle.load(fh)
    _LOADED_BUNDLES[key] = bundle
    return bundle


def score_signal(
    df_sym: pd.DataFrame,
    df_btc: pd.DataFrame,
    df_funding: Optional[pd.DataFrame],
    tf_key: str,
    side: int,
    engine_name: str,
    live_price: Optional[float] = None,
) -> Dict[str, Any]:
    """Score a candidate signal on the last strictly closed bar (iloc[-2])."""
    bundle = load_bundle(tf_key, side)
    if bundle is None:
        return {
            "available": False,
            "approved": False,
            "shadow_only": True,
            "reason": f"未找到 {tf_key} {'long' if side == 1 else 'short'} 凍結模型（可能因 OOS 樣本不足已停用）",
        }

    if df_sym is None or len(df_sym) < 250 or df_btc is None or len(df_btc) < 250:
        return {"available": False, "approved": False, "shadow_only": True, "reason": "歷史 K 線不足 250 根"}

    f = compute_features(df_sym, df_btc, df_funding)
    i = len(f) - 2  # last strictly closed bar (zero repaint / zero leakage)
    row = f.iloc[i][FEATURE_COLS[:-1]].to_dict()
    if any(np.isnan(v) or np.isinf(v) for v in row.values()):
        return {"available": False, "approved": False, "shadow_only": True, "reason": "特徵含 NaN，安全略過"}
    row["engine_id"] = ENGINE_MAP.get(engine_name, 0)

    X = pd.DataFrame([row])[bundle["feature_cols"]]
    raw_p = float(bundle["model"].predict_proba(X)[0, 1])
    cal_p = float(bundle["calibrator"].predict([raw_p])[0])
    thr = float(bundle["thr"])
    approved = bool(cal_p >= thr)

    sig_px = float(df_sym["close"].iloc[i])
    ref_px = float(live_price) if (live_price and live_price > 0) else sig_px
    atr_abs = float(f["atr_abs"].iloc[i])
    atr_pct = float(row["atr_pct"]) * 100.0
    sl_px = round(ref_px - side * float(bundle["sl_m"]) * atr_abs, 10)
    tp_px = round(ref_px + side * float(bundle["tp_m"]) * atr_abs, 10)
    lev = vol_targeted_leverage(atr_pct)
    live_ok = is_live_allowed()

    return {
        "available": True,
        "tf": tf_key,
        "side": side,
        "engine": engine_name,
        "raw_p": round(raw_p, 4),
        "p_win": round(cal_p, 4),
        "thr": round(thr, 4),
        "approved": approved,
        "shadow_only": not live_ok,
        "sig_px": sig_px,
        "sl_px": sl_px,
        "tp_px": tp_px,
        "sl_m": float(bundle["sl_m"]),
        "tp_m": float(bundle["tp_m"]),
        "tmax": int(bundle["tmax"]),
        "leverage": lev,
        "atr_pct": round(atr_pct, 3),
        "reason": (
            f"Meta-Labeling 核准({'實盤前影子' if not live_ok else '核准'}) P(win)={cal_p:.3f} >= {thr:.2f}｜單一出場 SL={bundle['sl_m']}x/TP={bundle['tp_m']}x ATR｜固定波動槓桿 {lev}x"
            if approved
            else f"Meta-Labeling 過濾拒單 P(win)={cal_p:.3f} < {thr:.2f}"
        ),
    }
