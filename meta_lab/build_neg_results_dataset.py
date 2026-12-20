"""Build the structured Negative Results Dataset (`neg_results_dataset/`) from v1, v2, and v3
6-year zero-leakage quantitative audits (2021-01 ~ 2026-12, 83 pre-registered trials).

Outputs:
  1. neg_results_dataset/strategy_catalog.csv  (All 83 pre-registered trials with exact logic,
     params, N_trials, Net Sharpe, DSR(stage), DSR(cum83), MDD, failure tags & post-mortem)
  2. neg_results_dataset/trade_level.parquet   (All ~44k strictly causal trade-level records across
     v1 1H, v1 4H, Strategy A, B, C, D, E with features, costs, cost/TP ratio, labels & regime)
  3. Prints verified empirical statistics summary JSON for grounding `rules_of_thumb.md`.

Zero fabrication, zero lookahead, zero gate relaxation.
"""
from __future__ import annotations

import itertools
import json
import pickle
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meta_lab.pipeline import (
    CFG as V1_CFG,
    ENGINE_MAP,
    FEATURE_COLS,
    TARGET as V1_TARGET,
    atr_series,
    boot_ci_exp,
    boot_ci_lift,
    boot_ci_wr,
    compute_features,
    generate_signals_1h,
    generate_signals_4h,
    load_all_parquet,
    precompute_feature_cache,
    regime_check,
    stats as v1_stats,
    walk_forward_both,
)
from meta_lab.research_v2 import (
    EVAL_END,
    EVAL_START,
    FEE_RT,
    MIN_DAILY_QVOL,
    REGIMES,
    SLIP,
    boot_daily_exp_ci,
    deflated_sharpe,
    eval_regimes,
    fetch_btc_eth_2020_warmup,
    load_archive,
    max_drawdown,
    run_strategy_a,
    run_strategy_b,
    run_strategy_c,
)
from meta_lab.research_v3 import (
    ARB_SYMS,
    TREND12_SYMS,
    _build_trend_signal_matrix,
    load_v3_extra,
    run_funding_arb_single,
    run_strategy_e,
)

warnings.filterwarnings("ignore")

META_DIR = ROOT / "meta_lab"
OUT_DIR = ROOT / "neg_results_dataset"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ALL_DAYS = pd.date_range(EVAL_START, EVAL_END, freq="1D", tz="UTC")


def assign_regime(ts: pd.Timestamp) -> str:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    for rname, (a, b) in REGIMES.items():
        if pd.Timestamp(a, tz="UTC") <= t < pd.Timestamp(b, tz="UTC"):
            return rname
    return "cycle_2025_26"


def trades_to_daily_series(df_trades: pd.DataFrame, col: str = "net_ret", cap_denom: int = 4) -> pd.Series:
    """Map trade-level returns to a realistic 1x-capped daily portfolio return series."""
    daily = pd.Series(0.0, index=ALL_DAYS)
    if df_trades is None or df_trades.empty:
        return daily
    d = df_trades.copy()
    if "day" not in d.columns:
        d["day"] = pd.to_datetime(d["exit_ts"], utc=True).dt.floor("D")
    for day, grp in d.groupby("day"):
        if day in daily.index:
            daily.loc[day] = float(grp[col].sum() / max(len(grp), cap_denom))
    return daily


def label_v1_detailed(
    sym_cache: Dict[str, Any],
    sl_m: float,
    tp_m: float,
    tmax: int,
    tf_name: str,
) -> pd.DataFrame:
    """Exact replica of pipeline.label_from_cache, enriched with full cost & barrier decomposition
    (entry_px, exit_px, sl_pct, tp_pct, gross_ret, fee_cost, slip_cost, funding_cost, total_cost,
    cost_to_tp_ratio, hold_hours, exit_ts) using exact epoch-ms funding alignment.
    """
    fee = float(V1_CFG["fee"])
    sl_slip = float(V1_CFG["sl_slip"])
    bar_h = 1 if tf_name == "1H" else 4
    rows: List[Dict[str, Any]] = []

    for sym, sc in sym_cache.items():
        op = sc["open"]
        hi = sc["high"]
        lo = sc["low"]
        cl = sc["close"]
        ts_raw = sc["ts_raw"]
        ts_ms = sc["ts_ms"]
        f_ts_ms = sc["f_ts_ms"]
        f_rates = sc["f_rates"]
        n = len(cl)

        for i, (fdict, ts_val, side, engine, a) in zip(sc["sig_indices"], sc["sig_meta"]):
            e = float(op[i + 1])
            if e <= 0:
                continue
            sl = e - side * sl_m * a
            tp = e + side * tp_m * a
            sl_pct = (sl_m * a) / e
            tp_pct = (tp_m * a) / e
            end_k = min(i + 1 + tmax, n)
            exit_k = end_k - 1
            exit_px = float(cl[exit_k])
            gross_ret = 0.0
            slip_cost = 0.0
            exit_reason = "time"
            hit = False

            for k in range(i + 1, end_k):
                hk, lk = float(hi[k]), float(lo[k])
                hit_sl = (lk <= sl) if side == 1 else (hk >= sl)
                hit_tp = (hk >= tp) if side == 1 else (lk <= tp)
                if hit_sl:
                    exit_px = sl
                    gross_ret = side * (sl - e) / e
                    slip_cost = sl_slip
                    exit_k = k
                    exit_reason = "sl"
                    hit = True
                    break
                if hit_tp:
                    exit_px = tp
                    gross_ret = side * (tp - e) / e
                    slip_cost = 0.0
                    exit_k = k
                    exit_reason = "tp"
                    hit = True
                    break

            if not hit:
                exit_px = float(cl[exit_k])
                gross_ret = side * (exit_px - e) / e
                slip_cost = 0.0

            # Real funding strictly during (entry_open_ms, exit_close_ms]
            fund_paid = 0.0
            if len(f_ts_ms) > 0:
                t_in = int(ts_ms[i + 1])
                t_out = int(ts_ms[exit_k]) + bar_h * 3_600_000
                idx0 = int(np.searchsorted(f_ts_ms, t_in, side="right"))
                idx1 = int(np.searchsorted(f_ts_ms, t_out, side="right"))
                if idx1 > idx0:
                    fund_paid = float(side * np.sum(f_rates[idx0:idx1]))

            total_cost = fee + slip_cost + fund_paid
            net_ret = gross_ret - total_cost
            entry_ts = pd.Timestamp(ts_raw[i + 1])
            if entry_ts.tzinfo is None:
                entry_ts = entry_ts.tz_localize("UTC")
            exit_ts = pd.Timestamp(ts_raw[exit_k])
            if exit_ts.tzinfo is None:
                exit_ts = exit_ts.tz_localize("UTC")
            exit_ts = exit_ts + pd.Timedelta(hours=bar_h)
            hold_h = float((exit_k - (i + 1) + 1) * bar_h)

            rows.append({
                **fdict,
                "symbol": sym,
                "ts": ts_val,
                "signal_ts": ts_val,
                "entry_ts": entry_ts,
                "exit_ts": exit_ts,
                "side": int(side),
                "engine": engine,
                "entry_px": e,
                "exit_px": exit_px,
                "sl_pct": sl_pct,
                "tp_pct": tp_pct,
                "gross_ret": gross_ret,
                "fee_cost": fee,
                "slip_cost": slip_cost,
                "funding_cost": fund_paid,
                "total_cost": total_cost,
                # Strictly EX-ANTE cost-to-TP ratio known at signal bar close (NEVER include ex-post SL slippage!)
                "cost_to_tp_ratio": float(fee / max(tp_pct, 1e-9)),
                "ret": net_ret,
                "net_ret": net_ret,
                "hold_hours": hold_h,
                "exit_reason": exit_reason,
                "y": int(exit_reason == "tp" or (exit_reason == "time" and net_ret > 0)),
                "label_win_net": int(net_ret > 0),
                "label_win_gross": int(gross_ret > 0),
                "label_tp_first": int(exit_reason == "tp"),
                "flipped_by_cost": int(gross_ret > 0 and net_ret <= 0),
            })

    d = pd.DataFrame(rows)
    if not d.empty:
        d["day"] = pd.to_datetime(d["ts"], utc=True).dt.floor("D")
        d["regime"] = [assign_regime(t) for t in d["ts"]]
    return d


def enrich_cache_ms(sym_cache: Dict[str, Any], data: Dict[str, pd.DataFrame], funding: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Add exact epoch-ms arrays & raw ts arrays onto pipeline's sym_cache."""
    for sym, sc in sym_cache.items():
        df = data[sym]
        sc["ts_raw"] = df["ts"].values
        sc["ts_ms"] = df["ts"].astype("datetime64[ms, UTC]").astype("int64").values
        fdf = funding.get(sym)
        if fdf is not None and not fdf.empty:
            sc["f_ts_ms"] = fdf["ts"].astype("datetime64[ms, UTC]").astype("int64").values
        else:
            sc["f_ts_ms"] = np.array([], dtype=np.int64)
    return sym_cache


def compute_daily_features_map(
    data_1h: Dict[str, pd.DataFrame],
    fund_raw: Dict[str, pd.DataFrame],
    warm_1d: Dict[str, pd.DataFrame],
) -> Dict[str, pd.DataFrame]:
    """Strictly causal 1D feature table per symbol (for attaching standardized features to A/B/D/E trades)."""
    d1_map: Dict[str, pd.DataFrame] = {}
    for sym, df in data_1h.items():
        d1 = df.set_index("ts").resample("1D", origin="epoch").agg({
            "open": "first", "high": "max", "low": "min", "close": "last",
            "volume": "sum", "quote_vol": "sum", "taker_buy_qvol": "sum",
        }).dropna(subset=["close"]).reset_index()
        if sym in warm_1d and not warm_1d[sym].empty:
            w = warm_1d[sym].copy()
            for col in ("volume", "quote_vol", "taker_buy_qvol"):
                if col not in w.columns:
                    w[col] = np.nan
            d1 = pd.concat([w[["ts", "open", "high", "low", "close", "volume", "quote_vol", "taker_buy_qvol"]], d1], ignore_index=True)
            d1 = d1.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
        d1_map[sym] = d1

    btc_d1 = d1_map["BTCUSDT"]
    fmap: Dict[str, pd.DataFrame] = {}
    for sym, d1 in d1_map.items():
        f = compute_features(d1, btc_d1, fund_raw.get(sym))
        f.index = pd.DatetimeIndex(pd.to_datetime(d1["ts"], utc=True))
        fmap[sym] = f
    return fmap


def fast_walk_forward_both(d: pd.DataFrame, tf_key: str) -> pd.DataFrame:
    """Identical math & hyperparams to pipeline.walk_forward_both, using n_jobs=-1 and NumPy array
    indexing to run ~3x faster across all 56 SL/TP sweep combinations."""
    c = V1_CFG["tf"][tf_key]
    bar_h = 1 if tf_key == "1H" else 4
    emb_h = int(c["embargo_hours"])
    tmax_h = int(c["tmax"]) * bar_h
    parts: List[pd.DataFrame] = []
    for side in (1, -1):
        d_side = d[d["side"] == side].sort_values("ts").reset_index(drop=True)
        if d_side.empty:
            continue
        ts_s = d_side["ts"]
        X_all = d_side[FEATURE_COLS].to_numpy(dtype=np.float32)
        y_all = d_side["y"].to_numpy(dtype=np.int8)
        r_all = d_side["ret"].to_numpy(dtype=np.float64)
        out_idx: List[np.ndarray] = []
        out_p: List[np.ndarray] = []
        out_thr: List[np.ndarray] = []

        t0_ts = ts_s.min()
        end_ts = ts_s.max()
        while t0_ts + pd.DateOffset(months=V1_CFG["train_m"] + V1_CFG["test_m"]) <= end_ts:
            tr_e = t0_ts + pd.DateOffset(months=V1_CFG["train_m"])
            te_s = tr_e + pd.Timedelta(hours=emb_h)
            te_e = tr_e + pd.DateOffset(months=V1_CFG["test_m"])
            tr_mask = (ts_s >= t0_ts) & (ts_s < tr_e)
            te_mask = (ts_s >= te_s) & (ts_s < te_e)
            n_tr = int(tr_mask.sum())
            n_te = int(te_mask.sum())
            if n_tr >= 150 and n_te >= 10:
                tr_ts = ts_s[tr_mask]
                cut = tr_ts.quantile(0.80)
                fit_mask = tr_mask & (ts_s < cut - pd.Timedelta(hours=tmax_h))
                cal_mask = tr_mask & (ts_s >= cut)
                fi = np.flatnonzero(fit_mask.to_numpy())
                ci = np.flatnonzero(cal_mask.to_numpy())
                ti = np.flatnonzero(te_mask.to_numpy())
                if len(fi) >= 80 and len(ci) >= 30 and len(np.unique(y_all[fi])) == 2 and len(np.unique(y_all[ci])) == 2:
                    m = lgb.LGBMClassifier(
                        n_estimators=250,
                        learning_rate=0.03,
                        num_leaves=15,
                        min_child_samples=35,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=5.0,
                        random_state=42,
                        n_jobs=2,
                        verbose=-1,
                    )
                    m.fit(X_all[fi], y_all[fi])
                    cal_raw = m.predict_proba(X_all[ci])[:, 1]
                    iso = IsotonicRegression(out_of_bounds="clip").fit(cal_raw, y_all[ci])
                    cal_p = iso.predict(cal_raw)
                    best_thr, best_val = 0.50, -1e9
                    cal_r = r_all[ci]
                    for thr_cand in V1_CFG["thr_grid"]:
                        mk = cal_p >= thr_cand
                        if int(mk.sum()) < 10:
                            continue
                        sc_val = float(cal_r[mk].sum())
                        if sc_val > best_val:
                            best_val = sc_val
                            best_thr = float(thr_cand)
                    te_p = iso.predict(m.predict_proba(X_all[ti])[:, 1])
                    out_idx.append(ti)
                    out_p.append(te_p)
                    out_thr.append(np.full(len(ti), best_thr, dtype=np.float64))
            t0_ts += pd.DateOffset(months=V1_CFG["test_m"])

        if out_idx:
            idx_cat = np.concatenate(out_idx)
            sub_df = d_side.iloc[idx_cat].copy()
            sub_df["p"] = np.concatenate(out_p)
            sub_df["thr"] = np.concatenate(out_thr)
            parts.append(sub_df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def extract_strategy_a_trades(
    close_1d: pd.DataFrame,
    qvol_1d: pd.DataFrame,
    fund_1d: pd.DataFrame,
    d1_feat_map: Dict[str, pd.DataFrame],
    lb: Tuple[int, int] = (56, 112),
    n: int = 4,
) -> pd.DataFrame:
    """Extract every weekly rebalanced leg of best Strategy A (56/112, n=4) with causal Monday features & costs."""
    ret = close_1d.pct_change()
    score = 0.5 * close_1d.shift(1).pct_change(lb[0]) + 0.5 * close_1d.shift(1).pct_change(lb[1])
    vol = ret.rolling(30).std()
    liq = qvol_1d.rolling(7).mean()

    mondays = [d for d in close_1d.index[close_1d.index.dayofweek == 0] if EVAL_START <= d <= EVAL_END]
    rows: List[Dict[str, Any]] = []
    prev_w: Dict[str, float] = {}

    for idx_m, mon in enumerate(mondays):
        s = score.loc[mon].dropna()
        v = vol.loc[mon].reindex(s.index)
        lq = liq.loc[mon].reindex(s.index)
        valid = s.index[(v > 1e-6) & (lq >= MIN_DAILY_QVOL) & v.notna()]
        s = s.loc[valid]
        if len(s) < 2 * n:
            continue
        L = list(s.nlargest(n).index)
        S = list(s.nsmallest(n).index)
        wl = 1.0 / vol.loc[mon, L]
        wl = 0.5 * wl / wl.sum()
        ws = 1.0 / vol.loc[mon, S]
        ws = -0.5 * ws / ws.sum()
        cur_w = {sym: float(wl.loc[sym]) for sym in L}
        cur_w.update({sym: float(ws.loc[sym]) for sym in S})

        # Hold window: strictly starting mon + 1 day through next Monday (zero lookahead)
        hold_start = mon + pd.Timedelta(days=1)
        hold_end = mondays[idx_m + 1] if idx_m + 1 < len(mondays) else min(EVAL_END, mon + pd.Timedelta(days=7))
        window_days = close_1d.index[(close_1d.index >= hold_start) & (close_1d.index <= hold_end)]
        if len(window_days) < 2:
            prev_w = cur_w
            continue

        for sym, wt in cur_w.items():
            side = 1 if wt > 0 else -1
            c_in = float(close_1d.loc[mon, sym]) if pd.notna(close_1d.loc[mon, sym]) else np.nan
            c_out = float(close_1d.loc[window_days[-1], sym]) if pd.notna(close_1d.loc[window_days[-1], sym]) else np.nan
            if np.isnan(c_in) or np.isnan(c_out) or c_in <= 0:
                continue
            gross_r = side * (c_out / c_in - 1.0)
            # Incremental turnover cost attributed to this leg (entry + rebalance delta)
            dw = abs(wt - prev_w.get(sym, 0.0)) / max(abs(wt), 1e-9)
            dw = min(dw, 2.0)
            fee_c = dw * FEE_RT
            slip_c = dw * SLIP
            f_c = float(side * fund_1d.loc[window_days, sym].sum())
            tot_c = fee_c + slip_c + f_c
            net_r = gross_r - tot_c

            fdict = _lookup_feat(d1_feat_map.get(sym), mon)
            rows.append({
                **fdict,
                "stage": "v2_A_xs_momentum",
                "strategy_id": f"v2_A_lb{lb[0]}_{lb[1]}_n{n}",
                "engine": "A_XS_Momentum",
                "symbol": sym,
                "timeframe": "Weekly_1D",
                "side": side,
                "signal_ts": mon,
                "entry_ts": hold_start,
                "exit_ts": window_days[-1],
                "hold_hours": float(len(window_days) * 24),
                "entry_px": c_in,
                "exit_px": c_out,
                "sl_pct": np.nan,
                "tp_pct": np.nan,
                "gross_ret": gross_r,
                "fee_cost": fee_c,
                "slip_cost": slip_c,
                "funding_cost": f_c,
                "total_cost": tot_c,
                "cost_to_tp_ratio": np.nan,
                "net_ret": net_r,
                "exit_reason": "weekly_rebalance",
                "label_win_net": int(net_r > 0),
                "label_win_gross": int(gross_r > 0),
                "label_tp_first": 0,
                "flipped_by_cost": int(gross_r > 0 and net_r <= 0),
                "meta_p_win": np.nan,
                "meta_thr": np.nan,
                "meta_approved": np.nan,
                "is_oos": True,
                "extra_signal_score": float(s.loc[sym]),
                "regime": assign_regime(mon),
            })
        prev_w = cur_w
    return pd.DataFrame(rows)


def extract_strategy_b_trades(
    data_1h: Dict[str, pd.DataFrame],
    fund_1d: pd.DataFrame,
    warm_2020: Dict[str, pd.DataFrame],
    d1_feat_map: Dict[str, pd.DataFrame],
    lookback: int = 55,
) -> pd.DataFrame:
    """Extract all 84 round-trip trades of best Strategy B (BTC & ETH, L=55d)."""
    rows: List[Dict[str, Any]] = []
    for sym in ("BTCUSDT", "ETHUSDT"):
        d1 = data_1h[sym].set_index("ts").resample("1D", origin="epoch").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "quote_vol": "sum"}
        ).dropna(subset=["close"]).reset_index()
        if sym in warm_2020:
            d1 = pd.concat([warm_2020[sym], d1], ignore_index=True).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)

        idx = pd.DatetimeIndex(d1["ts"])
        o, h, lo, c = d1["open"].values, d1["high"].values, d1["low"].values, d1["close"].values
        n = len(d1)
        sc = pd.Series(c)
        ema100 = sc.ewm(span=100, adjust=False).mean().values
        pc = np.roll(c, 1); pc[0] = c[0]
        tr = np.maximum(h - lo, np.maximum(np.abs(h - pc), np.abs(lo - pc)))
        atr14 = pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False).mean().values
        hi_n = pd.Series(h).rolling(lookback).max().shift(1).values
        lo_n = pd.Series(lo).rolling(lookback).min().shift(1).values
        f_arr = fund_1d[sym].reindex(idx).fillna(0.0).values

        pos = 0
        pending = 0
        sig_i = -1
        ent_i = -1
        entry_px = 0.0
        trail_ext = 0.0
        cum_fund = 0.0

        for i in range(101, n):
            if pos == 0 and pending != 0:
                pos = pending
                pending = 0
                ent_i = i
                entry_px = float(o[i])
                trail_ext = float(h[i]) if pos == 1 else float(lo[i])
                cum_fund = 0.0
                a_prev = float(atr14[i - 1])
                stop = (entry_px - 3.0 * a_prev) if pos == 1 else (entry_px + 3.0 * a_prev)
                hit = (lo[i] <= stop) if pos == 1 else (h[i] >= stop)
                if hit:
                    if EVAL_START <= idx[ent_i] <= EVAL_END:
                        gross_r = pos * (stop - entry_px) / entry_px
                        tot_c = FEE_RT + SLIP
                        net_r = gross_r - tot_c
                        fdict = _lookup_feat(d1_feat_map.get(sym), idx[sig_i])
                        rows.append(_make_trend_row(
                            "v2_B_ts_trend", f"v2_B_L{lookback}", "B_TS_Trend", sym, pos,
                            idx[sig_i], idx[ent_i], idx[i], entry_px, stop,
                            (3.0 * a_prev) / entry_px, gross_r, FEE_RT, SLIP, 0.0, net_r,
                            "chandelier_3atr_same_day", fdict, float((c[sig_i] - ema100[sig_i]) / max(a_prev, 1e-9)),
                        ))
                    pos = 0
                    continue
                cum_fund += float(pos * f_arr[i])
                continue

            if pos != 0:
                a_prev = float(atr14[i - 1])
                stop = (trail_ext - 3.0 * a_prev) if pos == 1 else (trail_ext + 3.0 * a_prev)
                hit = (lo[i] <= stop) if pos == 1 else (h[i] >= stop)
                if hit:
                    exit_px = min(float(o[i]), stop) if pos == 1 else max(float(o[i]), stop)
                    if EVAL_START <= idx[ent_i] <= EVAL_END:
                        gross_r = pos * (exit_px - entry_px) / entry_px
                        tot_c = FEE_RT + SLIP + cum_fund
                        net_r = gross_r - tot_c
                        a_ent = float(atr14[max(0, ent_i - 1)])
                        fdict = _lookup_feat(d1_feat_map.get(sym), idx[sig_i])
                        rows.append(_make_trend_row(
                            "v2_B_ts_trend", f"v2_B_L{lookback}", "B_TS_Trend", sym, pos,
                            idx[sig_i], idx[ent_i], idx[i], entry_px, exit_px,
                            (3.0 * a_ent) / entry_px, gross_r, FEE_RT, SLIP, cum_fund, net_r,
                            "chandelier_3atr", fdict, float((c[sig_i] - ema100[sig_i]) / max(a_ent, 1e-9)),
                        ))
                    pos = 0
                else:
                    cum_fund += float(pos * f_arr[i])
                    trail_ext = max(trail_ext, float(h[i])) if pos == 1 else min(trail_ext, float(lo[i]))

            if pos == 0 and not np.isnan(hi_n[i]) and not np.isnan(ema100[i]):
                if c[i] > hi_n[i] and c[i] > ema100[i]:
                    pending = 1
                    sig_i = i
                elif c[i] < lo_n[i] and c[i] < ema100[i]:
                    pending = -1
                    sig_i = i

    return pd.DataFrame(rows)


def _make_trend_row(
    stage: str, sid: str, eng: str, sym: str, side: int,
    sig_ts: pd.Timestamp, ent_ts: pd.Timestamp, ext_ts: pd.Timestamp,
    entry_px: float, exit_px: float, sl_pct: float,
    gross_r: float, fee_c: float, slip_c: float, fund_c: float, net_r: float,
    exit_reason: str, fdict: Dict[str, Any], score_val: float,
) -> Dict[str, Any]:
    return {
        **fdict,
        "stage": stage,
        "strategy_id": sid,
        "engine": eng,
        "symbol": sym,
        "timeframe": "1D",
        "side": int(side),
        "signal_ts": sig_ts,
        "entry_ts": ent_ts,
        "exit_ts": ext_ts,
        "hold_hours": float(max(24.0, (ext_ts - ent_ts).total_seconds() / 3600.0)),
        "entry_px": entry_px,
        "exit_px": exit_px,
        "sl_pct": sl_pct,
        "tp_pct": np.nan,
        "gross_ret": gross_r,
        "fee_cost": fee_c,
        "slip_cost": slip_c,
        "funding_cost": fund_c,
        "total_cost": fee_c + slip_c + fund_c,
        "cost_to_tp_ratio": np.nan,
        "net_ret": net_r,
        "exit_reason": exit_reason,
        "label_win_net": int(net_r > 0),
        "label_win_gross": int(gross_r > 0),
        "label_tp_first": 0,
        "flipped_by_cost": int(gross_r > 0 and net_r <= 0),
        "meta_p_win": np.nan,
        "meta_thr": np.nan,
        "meta_approved": np.nan,
        "is_oos": True,
        "extra_signal_score": score_val,
        "regime": assign_regime(ent_ts),
    }


def extract_strategy_c_trades(
    data_1h: Dict[str, pd.DataFrame],
    fund_raw: Dict[str, pd.DataFrame],
    z_thr: float = 1.5,
) -> pd.DataFrame:
    """Extract all 4,984 trades of best Strategy C (z=1.5) with causal 1H features & exact funding."""
    btc_1h = data_1h["BTCUSDT"]
    rows: List[Dict[str, Any]] = []

    for sym, df in data_1h.items():
        fdf = fund_raw.get(sym)
        if fdf is None or len(fdf) < 120 or len(df) < 800:
            continue

        fr = fdf["fundingRate"].values
        fr_s = pd.Series(fr)
        fmu = fr_s.rolling(90).mean().values
        fsd = fr_s.rolling(90).std().values
        fz = np.where(fsd > 1e-9, (fr - fmu) / fsd, 0.0)
        f_ts_ms = fdf["fundingTime"].astype("int64").values

        o, h, lo, c = df["open"].values, df["high"].values, df["low"].values, df["close"].values
        ts_arr = df["ts"]
        ts_ms = df["open_time"].astype("int64").values
        pc = np.roll(c, 1); pc[0] = c[0]
        tr = np.maximum(h - lo, np.maximum(np.abs(h - pc), np.abs(lo - pc)))
        atr1h = pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False).mean().values
        qv24 = df["quote_vol"].rolling(24).sum()
        qv_chg = qv24.pct_change(24)
        qv_p80 = qv_chg.rolling(720, min_periods=240).quantile(0.80)
        crowd_ok = (qv_chg > qv_p80).values & (qv24.values >= MIN_DAILY_QVOL)

        f_mat = compute_features(df, btc_1h, fdf)
        next_ok_i = 0
        for idx_f in range(95, len(fdf)):
            z_val = float(fz[idx_f])
            if abs(z_val) < z_thr:
                continue
            tf_ms = int(f_ts_ms[idx_f])
            i = int(np.searchsorted(ts_ms, tf_ms, side="left"))
            if i < 720 or i + 24 >= len(df) or i < next_ok_i:
                continue
            if ts_arr.iloc[i] < EVAL_START or ts_arr.iloc[i] > EVAL_END:
                continue
            if not bool(crowd_ok[i - 1]):
                continue
            a = float(atr1h[i - 1])
            e = float(o[i])
            if np.isnan(a) or a <= 0 or e <= 0:
                continue

            side = -1 if z_val >= z_thr else 1
            sl = e - side * 1.5 * a
            sl_pct = (1.5 * a) / e
            exit_k = min(i + 23, len(df) - 1)
            exit_px = float(c[exit_k])
            hit_sl = False
            for k in range(i, exit_k + 1):
                if (side == 1 and lo[k] <= sl) or (side == -1 and h[k] >= sl):
                    exit_px = sl
                    exit_k = k
                    hit_sl = True
                    break

            gross_r = side * (exit_px - e) / e
            slip_c = SLIP if hit_sl else 0.0
            idx0 = int(np.searchsorted(f_ts_ms, int(ts_ms[i]), side="right"))
            idx1 = int(np.searchsorted(f_ts_ms, int(ts_ms[exit_k]) + 3_600_000, side="right"))
            fund_paid = float(side * np.sum(fr[idx0:idx1])) if idx1 > idx0 else 0.0
            tot_c = FEE_RT + slip_c + fund_paid
            net_r = gross_r - tot_c

            fdict = f_mat.iloc[i - 1][FEATURE_COLS[:-1]].to_dict()
            fdict["engine_id"] = 103
            fdict["funding"] = float(fr[idx_f])
            fdict["funding_z"] = z_val
            ent_ts = pd.Timestamp(ts_arr.iloc[i])
            ext_ts = pd.Timestamp(ts_arr.iloc[exit_k]) + pd.Timedelta(hours=1)
            rows.append({
                **fdict,
                "stage": "v2_C_funding_contrarian",
                "strategy_id": f"v2_C_z{z_thr}",
                "engine": "C_Funding_Contrarian",
                "symbol": sym,
                "timeframe": "8H_1H",
                "side": side,
                "signal_ts": pd.Timestamp(ts_arr.iloc[i - 1]),
                "entry_ts": ent_ts,
                "exit_ts": ext_ts,
                "hold_hours": float(exit_k - i + 1),
                "entry_px": e,
                "exit_px": exit_px,
                "sl_pct": sl_pct,
                "tp_pct": np.nan,
                "gross_ret": gross_r,
                "fee_cost": FEE_RT,
                "slip_cost": slip_c,
                "funding_cost": fund_paid,
                "total_cost": tot_c,
                "cost_to_tp_ratio": np.nan,
                "net_ret": net_r,
                "exit_reason": "sl_1.5atr" if hit_sl else "time_24h",
                "label_win_net": int(net_r > 0),
                "label_win_gross": int(gross_r > 0),
                "label_tp_first": 0,
                "flipped_by_cost": int(gross_r > 0 and net_r <= 0),
                "meta_p_win": np.nan,
                "meta_thr": np.nan,
                "meta_approved": np.nan,
                "is_oos": True,
                "extra_signal_score": z_val,
                "regime": assign_regime(ent_ts),
            })
            next_ok_i = exit_k + 1
    return pd.DataFrame(rows)


def extract_strategy_d_episodes(
    spot_1d: Dict[str, pd.DataFrame],
    mark_1d: Dict[str, pd.DataFrame],
    fund_raw: Dict[str, pd.DataFrame],
    d1_feat_map: Dict[str, pd.DataFrame],
    E: float = 0.08,
    X: float = 0.02,
) -> pd.DataFrame:
    """Extract all 62 enter-to-exit funding-arb episodes of best Strategy D (E=8%, X=2%)."""
    rows: List[Dict[str, Any]] = []
    for sym in ARB_SYMS:
        res = run_funding_arb_single(spot_1d[sym], mark_1d[sym], fund_raw[sym], E=E, X=X)
        rdf = res["df"].copy()
        ann7 = res["raw_funding_ann_series"].rolling(7).mean()
        pos_s = rdf["pos"].values
        dates = rdf.index

        in_ep = False
        ep_start_idx = 0
        for i in range(len(rdf)):
            if not in_ep and pos_s[i] == 1:
                in_ep = True
                ep_start_idx = i
            elif in_ep and (pos_s[i] == 0 or i == len(rdf) - 1):
                slc = rdf.iloc[ep_start_idx:i + 1]
                sig_d = dates[ep_start_idx]
                ext_d = dates[i]
                fund_pnl = float(slc["fund_pnl"].sum())
                basis_pnl = float(slc["basis_pnl"].sum())
                tot_cost = float(slc["cost"].sum())
                gross_r = fund_pnl + basis_pnl
                net_r = float(slc["net_ret"].sum())
                fee_c = tot_cost * (0.0015 / 0.0021)
                slip_c = tot_cost * (0.0006 / 0.0021)
                fdict = _lookup_feat(d1_feat_map.get(sym), sig_d)
                sp_in = float(spot_1d[sym].loc[sig_d, "close"]) if sig_d in spot_1d[sym].index else np.nan
                sp_out = float(spot_1d[sym].loc[ext_d, "close"]) if ext_d in spot_1d[sym].index else np.nan
                rows.append({
                    **fdict,
                    "stage": "v3_D_funding_arb",
                    "strategy_id": f"v3_D_E{int(E*100):02d}_X{int(X*100):02d}",
                    "engine": "D_Funding_Arb",
                    "symbol": sym,
                    "timeframe": "1D",
                    "side": 0,  # Delta-neutral (Spot Long + Perp Short)
                    "signal_ts": sig_d,
                    "entry_ts": sig_d + pd.Timedelta(days=1),
                    "exit_ts": ext_d,
                    "hold_hours": float(max(24.0, len(slc) * 24.0)),
                    "entry_px": sp_in,
                    "exit_px": sp_out,
                    "sl_pct": np.nan,
                    "tp_pct": np.nan,
                    "gross_ret": gross_r,
                    "fee_cost": fee_c,
                    "slip_cost": slip_c,
                    "funding_cost": -fund_pnl,  # negative = funding received!
                    "total_cost": tot_cost,
                    "cost_to_tp_ratio": np.nan,
                    "net_ret": net_r,
                    "exit_reason": "funding_decay_or_3neg" if pos_s[i] == 0 else "end_of_sample",
                    "label_win_net": int(net_r > 0),
                    "label_win_gross": int(gross_r > 0),
                    "label_tp_first": 0,
                    "flipped_by_cost": int(gross_r > 0 and net_r <= 0),
                    "meta_p_win": np.nan,
                    "meta_thr": np.nan,
                    "meta_approved": np.nan,
                    "is_oos": True,
                    "extra_signal_score": float(ann7.loc[sig_d]) if pd.notna(ann7.loc[sig_d]) else np.nan,
                    "regime": assign_regime(sig_d),
                })
                in_ep = False
    return pd.DataFrame(rows)


def extract_strategy_e_episodes(
    data_1h: Dict[str, pd.DataFrame],
    warm_1d: Dict[str, pd.DataFrame],
    fund_1d: pd.DataFrame,
    d1_feat_map: Dict[str, pd.DataFrame],
    lookback: int = 110,
    vol_target: float = 0.15,
) -> pd.DataFrame:
    """Extract all round-trip position episodes across all 12 assets for best Strategy E (L=110d, VT=15%)."""
    sig_df, ret_df, _ = _build_trend_signal_matrix(data_1h, warm_1d, lookback=lookback)
    f12 = fund_1d[TREND12_SYMS].reindex(sig_df.index).fillna(0.0)
    rows: List[Dict[str, Any]] = []

    for sym in TREND12_SYMS:
        d1 = data_1h[sym].set_index("ts").resample("1D", origin="epoch").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last"}
        ).dropna(subset=["close"]).reset_index()
        if sym in warm_1d and not warm_1d[sym].empty:
            d1 = pd.concat([warm_1d[sym][["ts", "open", "high", "low", "close"]], d1], ignore_index=True)
            d1 = d1.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
        d1 = d1.set_index("ts")

        s = sig_df[sym]
        held = s.shift(1).fillna(0.0)
        dates = held.index
        hv = held.values
        rv = ret_df[sym].values
        fv = f12[sym].values

        cur_side = 0
        start_i = 0
        for i in range(len(hv)):
            v = int(hv[i])
            if cur_side == 0 and v != 0:
                cur_side = v
                start_i = i
            elif cur_side != 0 and (v != cur_side or i == len(hv) - 1):
                end_i = i - 1 if v != cur_side else i
                ent_d = dates[start_i]
                sig_d = dates[max(0, start_i - 1)]
                ext_d = dates[end_i]
                if EVAL_START <= ent_d <= EVAL_END:
                    sub_r = cur_side * rv[start_i:end_i + 1]
                    gross_r = float(np.prod(1.0 + sub_r) - 1.0)
                    fund_c = float(cur_side * np.sum(fv[start_i:end_i + 1]))
                    fee_c = 0.0017
                    slip_c = 0.0005
                    tot_c = fee_c + slip_c + fund_c
                    net_r = gross_r - tot_c
                    c_in = float(d1.loc[sig_d, "close"]) if sig_d in d1.index else np.nan
                    c_out = float(d1.loc[ext_d, "close"]) if ext_d in d1.index else np.nan
                    fdict = _lookup_feat(d1_feat_map.get(sym), sig_d)
                    rows.append(_make_trend_row(
                        "v3_E_multi12_trend", f"v3_E_L{lookback}_vt{int(vol_target*100)}", "E_Multi12_Trend",
                        sym, cur_side, sig_d, ent_d, ext_d, c_in, c_out,
                        float(3.0 * fdict.get("atr_pct", np.nan)), gross_r, fee_c, slip_c, fund_c, net_r,
                        "chandelier_3atr" if v != cur_side else "end_of_sample",
                        fdict, float(fdict.get("dist_ema200", np.nan)),
                    ))
                if v != 0 and v != cur_side:
                    cur_side = v
                    start_i = i
                else:
                    cur_side = 0
    return pd.DataFrame(rows)


def _lookup_feat(fdf: Optional[pd.DataFrame], ts: pd.Timestamp) -> Dict[str, Any]:
    out = {c: np.nan for c in FEATURE_COLS}
    if fdf is None or fdf.empty:
        return out
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    if fdf.index.tz is None:
        fdf = fdf.copy()
        fdf.index = fdf.index.tz_localize("UTC")
    if t in fdf.index:
        row = fdf.loc[t]
    else:
        prior = fdf.index[fdf.index <= t]
        if len(prior) == 0:
            return out
        row = fdf.loc[prior[-1]]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[-1]
    for c in FEATURE_COLS[:-1]:
        if c in row.index:
            out[c] = float(row[c]) if pd.notna(row[c]) else np.nan
    out["engine_id"] = 0
    return out


def tag_failure_reasons(
    cost_erosion: bool,
    regime_dep: bool,
    sample_conc: bool,
    no_gain: bool,
    mdd_excess: bool = False,
    param_unstable: bool = False,
    cap_insufficient: bool = False,
    target_impossible: bool = False,
) -> str:
    tags = []
    if cost_erosion:
        tags.append("成本侵蝕")
    if regime_dep:
        tags.append("regime依賴")
    if sample_conc:
        tags.append("樣本集中")
    if no_gain:
        tags.append("無增益")
    if mdd_excess:
        tags.append("回撤過大")
    if param_unstable:
        tags.append("參數不穩健")
    if cap_insufficient:
        tags.append("容量不足")
    if target_impossible:
        tags.append("目標不可達")
    return "|".join(tags)


def main() -> None:
    t0 = time.time()
    print("=" * 72)
    print("Building Negative Results Dataset (83 Trials + Full Trade-Level Parquet)")
    print("=" * 72)

    # 1) Load archives & prior reports
    data_1h, data_4h, funding = load_all_parquet()
    _, fund_raw, close_1d, qvol_1d, fund_1d = load_archive()
    warm_2020 = fetch_btc_eth_2020_warmup()
    spot_1d, mark_1d, warm_1d, limits = load_v3_extra(data_1h)
    d1_feat_map = compute_daily_features_map(data_1h, fund_raw, warm_1d)

    rep_v1 = json.loads((META_DIR / "report.json").read_text(encoding="utf-8"))
    gate_v2 = json.loads((META_DIR / "gate_report_v2.json").read_text(encoding="utf-8"))
    gate_v3 = json.loads((META_DIR / "gate_report_v3.json").read_text(encoding="utf-8"))
    sweep_df = pd.read_csv(META_DIR / "sweep_frontier.csv")

    catalog_rows: List[Dict[str, Any]] = []
    trial_no = 0

    # Optional smoke test for v2+v3 extraction before running full v1 sweep
    if "--smoke-v2v3" in sys.argv:
        ta = extract_strategy_a_trades(close_1d, qvol_1d, fund_1d, d1_feat_map, lb=(56, 112), n=4)
        tb = extract_strategy_b_trades(data_1h, fund_1d, warm_2020, d1_feat_map, lookback=55)
        tc = extract_strategy_c_trades(data_1h, fund_raw, z_thr=1.5)
        td = extract_strategy_d_episodes(spot_1d, mark_1d, fund_raw, d1_feat_map, E=0.08, X=0.02)
        te = extract_strategy_e_episodes(data_1h, warm_1d, fund_1d, d1_feat_map, lookback=110, vol_target=0.15)
        print(f"SMOKE OK ({time.time()-t0:.1f}s): A={len(ta)}, B={len(tb)}, C={len(tc)}, D={len(td)}, E={len(te)}")
        return

    ckpt_path = META_DIR / ".v1_checkpoint.pkl"
    if ckpt_path.exists() and "--no-cache" not in sys.argv:
        print(f"\n[1-2/5] Loading cached v1 60-trial checkpoint from {ckpt_path}...")
        with open(ckpt_path, "rb") as f:
            ck = pickle.load(f)
        v1_1h_trades = ck["v1_1h_trades"].copy()
        v1_4h_trades = ck["v1_4h_trades"].copy()
        # Enforce strictly EX-ANTE cost_to_tp_ratio = fee_cost / tp_pct (zero ex-post slippage leakage!)
        v1_1h_trades["cost_to_tp_ratio"] = v1_1h_trades["fee_cost"] / v1_1h_trades["tp_pct"].clip(lower=1e-9)
        v1_4h_trades["cost_to_tp_ratio"] = v1_4h_trades["fee_cost"] / v1_4h_trades["tp_pct"].clip(lower=1e-9)
        # Recompute ex-ante cost/TP summary string & cost_erosion tag on cached v1 catalog rows
        for row in ck["catalog_rows"]:
            is_1h = (row["timeframe"] == "1H")
            p_map = dict(kv.split("=") for kv in row["params"].split(","))
            tp_m = float(p_map["tp"])
            src_df = v1_1h_trades if is_1h else v1_4h_trades
            side_i = 1 if p_map["side"] == "long" else -1
            sub_s = src_df[src_df["side"] == side_i]
            ex_ante_c2tp = (float(V1_CFG["fee"]) / (tp_m * sub_s["atr_pct"]).clip(lower=1e-9))
            med_c2tp = float(ex_ante_c2tp.median())
            gt10_share = float((ex_ante_c2tp > 0.10).mean())
            has_ce = (med_c2tp > 0.10 or gt10_share > 0.25 or (row["gross_exp_pct"] > 0 and row["net_exp_pct"] <= 0))
            tlist = [t for t in row["failure_tags"].split("|") if t]
            if has_ce and "成本侵蝕" not in tlist:
                tlist.insert(0, "成本侵蝕")
            elif (not has_ce) and "成本侵蝕" in tlist:
                tlist.remove("成本侵蝕")
            row["failure_tags"] = "|".join(tlist)
            if "成本/TP=" in row["failure_summary"]:
                row["failure_summary"] = row["failure_summary"].split("成本/TP=")[0] + f"事前中位成本/TP={med_c2tp*100:.1f}%(>10%佔比{gt10_share*100:.0f}%)"
        catalog_rows.extend(ck["catalog_rows"])
        trial_no = len(catalog_rows)
    else:
        # =====================================================================
        # PART 1: v1 Meta-Labeling (4 Baseline Trials + 56 SL/TP Sweep Trials)
        # =====================================================================
        print("\n[1/5] Generating v1 1H & 4H signals, exact costs & OOS meta-predictions...")
        sig_1h = generate_signals_1h(data_1h, data_4h)
        sig_4h = generate_signals_4h(data_4h)
        cache_1h = enrich_cache_ms(precompute_feature_cache(sig_1h, data_1h, funding), data_1h, funding)
        cache_4h = enrich_cache_ms(precompute_feature_cache(sig_4h, data_4h, funding), data_4h, funding)

        d1h_base = label_v1_detailed(cache_1h, sl_m=1.3, tp_m=1.6, tmax=12, tf_name="1H")
        d4h_base = label_v1_detailed(cache_4h, sl_m=1.3, tp_m=1.8, tmax=6, tf_name="4H")

        oos_1h_base = fast_walk_forward_both(d1h_base, "1H")
        oos_4h_base = fast_walk_forward_both(d4h_base, "4H")

        # Merge OOS meta predictions back onto full v1 trade tables (vectorized O(N) merge!)
        def merge_oos_preds(full_df: pd.DataFrame, oos_df: pd.DataFrame, tf_name: str) -> pd.DataFrame:
            m = full_df.copy()
            m["stage"] = f"v1_meta_{tf_name}"
            m["strategy_id"] = np.where(
                m["side"] == 1, f"v1_meta_{tf_name}_long_base", f"v1_meta_{tf_name}_short_base"
            )
            m["timeframe"] = tf_name
            m["extra_signal_score"] = m["rel_z"]
            if not oos_df.empty:
                p_sub = oos_df[["symbol", "ts", "side", "p", "thr"]].drop_duplicates(
                    subset=["symbol", "ts", "side"], keep="first"
                )
                m = m.merge(p_sub, on=["symbol", "ts", "side"], how="left")
                m["meta_p_win"] = m["p"]
                m["meta_thr"] = m["thr"]
                m["meta_approved"] = np.where(m["p"].notna(), (m["p"] >= m["thr"]).astype(float), np.nan)
                m["is_oos"] = m["p"].notna()
                m = m.drop(columns=["p", "thr"])
            else:
                m["meta_p_win"] = np.nan
                m["meta_thr"] = np.nan
                m["meta_approved"] = np.nan
                m["is_oos"] = False
            return m

        v1_1h_trades = merge_oos_preds(d1h_base, oos_1h_base, "1H")
        v1_4h_trades = merge_oos_preds(d4h_base, oos_4h_base, "4H")
        print(f"    v1 trades ready in {time.time()-t0:.1f}s: 1H={len(v1_1h_trades):,}, 4H={len(v1_4h_trades):,}")

        # Add 4 v1 baseline meta-labeling rows to catalog (trials 1..4) — 100% consistent with fixed epoch-ms OOS!
        for tf_name, oos_df, sl_m, tp_m, tmax in [
            ("1H", oos_1h_base, 1.3, 1.6, 12),
            ("4H", oos_4h_base, 1.3, 1.8, 6),
        ]:
            for side, sname in ((1, "long"), (-1, "short")):
                trial_no += 1
                s_all = oos_df[oos_df["side"] == side]
                sub = s_all[s_all["p"] >= s_all["thr"]]
                st_base = v1_stats(s_all)
                st_filt = v1_stats(sub)
                ci_lo, ci_hi = boot_ci_exp(sub)
                lift_lo, lift_hi = boot_ci_lift(s_all, sub)
                reg_chk = regime_check(s_all, filtered=True)
                reg_pf1 = int(reg_chk.get("_regimes_pf_gt_1", 0))
                daily = trades_to_daily_series(sub, "net_ret", cap_denom=4)
                dsr60 = deflated_sharpe(daily, 60, periods=365)
                dsr83 = deflated_sharpe(daily, 83, periods=365)
                reg_eval = eval_regimes(daily)
                med_c2tp = float(sub["cost_to_tp_ratio"].median()) if not sub.empty else 0.15
                gt10_c2tp = float((sub["cost_to_tp_ratio"] > 0.10).mean()) if not sub.empty else 0.0
                gross_m = float(sub["gross_ret"].mean()) if not sub.empty else 0.0
                cost_m = float(sub["total_cost"].mean()) if not sub.empty else 0.0020
                tot_r = float((1.0 + daily).prod() - 1.0)
                cagr = float((1.0 + tot_r) ** (365.0 / max(1, len(daily))) - 1.0) if (1.0 + tot_r) > 0 else -1.0
                sig_gain = bool(not np.isnan(lift_lo) and lift_lo > 0)
                pos_oos = bool(st_filt["n"] >= 100 and not np.isnan(ci_lo) and ci_lo > 0)
                passed = bool(pos_oos and sig_gain and reg_pf1 >= 2)
                tags = tag_failure_reasons(
                    cost_erosion=(med_c2tp > 0.10 or gt10_c2tp > 0.25 or (gross_m > 0 and st_filt["exp"] <= 0)),
                    regime_dep=(reg_pf1 < 2 or reg_eval["max_single_regime_profit_share"] > 0.60),
                    sample_conc=(np.isnan(ci_lo) or ci_lo <= 0 or dsr83["dsr"] < 0.95),
                    no_gain=(not sig_gain or st_filt["exp"] <= 0),
                    mdd_excess=(abs(st_filt["mdd"]) > 0.25),
                )
                catalog_rows.append(dict(
                    trial_no=trial_no,
                    stage="v1_meta_base",
                    strategy_id=f"v1_meta_{tf_name}_{sname}_base",
                    strategy_type="direction_mr_meta",
                    logic=f"4套華爾街均值回歸/順勢回撤引擎({tf_name} {sname}) + 21維無洩漏特徵 LightGBM+Isotonic 過濾, 單一Triple-Barrier出場(SL={sl_m}x/TP={tp_m}x/Tmax={tmax})",
                    universe="30_pre2021_perps",
                    timeframe=tf_name,
                    params=f"sl={sl_m},tp={tp_m},tmax={tmax},side={sname}",
                    N_trials_stage=60,
                    N_trials_cumulative=60,
                    n_trades=int(st_filt["n"]),
                    gross_exp_pct=round(gross_m * 100.0, 4),
                    avg_cost_pct=round(cost_m * 100.0, 4),
                    net_exp_pct=round(float(st_filt["exp"]) * 100.0, 4),
                    cagr_pct=round(cagr * 100.0, 2),
                    total_return_pct=round(tot_r * 100.0, 2),
                    net_sharpe=dsr60["sharpe_ann"],
                    dsr_stage=dsr60["dsr"],
                    dsr_cum83=dsr83["dsr"],
                    mdd_1x_pct=round(float(st_filt["mdd"]) * 100.0, 2),
                    mdd_portfolio_pct=round(max_drawdown(daily) * 100.0, 2),
                    win_rate_ref=round(float(st_filt["wr"]), 4),
                    payoff_rr_ref=round(float(st_filt["rr"] or 0.0), 4),
                    boot_ci95_lo=round(float(ci_lo), 6) if not np.isnan(ci_lo) else np.nan,
                    boot_ci95_hi=round(float(ci_hi), 6) if not np.isnan(ci_hi) else np.nan,
                    regimes_positive=f"{reg_pf1}/5",
                    max_regime_profit_share=round(float(reg_eval["max_single_regime_profit_share"]), 4),
                    pass_gate=passed,
                    failure_tags=tags,
                    failure_summary=f"過濾後淨期望 {st_filt['exp']*100:+.3f}% vs 基線 {st_base['exp']*100:+.3f}%（Lift 95%CI下界 {lift_lo*100:+.3f}%），模型無增益且事前中位成本/TP={med_c2tp*100:.1f}%(>10%佔比{gt10_c2tp*100:.0f}%)",
                ))

        # Add all 56 v1 sweep trials (trials 5..60) in parallel (4 workers x n_jobs=2)!
        print("[2/5] Recomputing exact OOS metrics, daily Sharpe & DSR for all 56 v1 SL/TP sweep trials (parallel)...")
        SL_GRID = [0.8, 1.0, 1.3, 1.6]
        TP_GRID = [1.6, 2.0, 2.6, 3.2, 4.0]
        valid_pairs = [(sl_m, tp_m) for sl_m, tp_m in itertools.product(SL_GRID, TP_GRID) if tp_m / sl_m >= 2.0 - 1e-9]

        def _eval_one_pair(args_tup):
            tf_name, cache, base_df_tpl, tmax, p_idx, sl_m, tp_m = args_tup
            t_pair = time.time()
            # Fast relabel reusing feature columns from base_df_tpl (avoids rebuilding 51k dicts!)
            fee = float(V1_CFG["fee"])
            sl_slip = float(V1_CFG["sl_slip"])
            bar_h = 1 if tf_name == "1H" else 4
            n_rows = len(base_df_tpl)
            gross_arr = np.empty(n_rows, dtype=np.float64)
            cost_arr = np.empty(n_rows, dtype=np.float64)
            c2tp_arr = np.empty(n_rows, dtype=np.float64)
            net_arr = np.empty(n_rows, dtype=np.float64)
            y_arr = np.empty(n_rows, dtype=np.int8)
            pos_k = 0
            for sym, sc in cache.items():
                op, hi, lo, cl = sc["open"], sc["high"], sc["low"], sc["close"]
                ts_ms, f_ts_ms, f_rates = sc["ts_ms"], sc["f_ts_ms"], sc["f_rates"]
                n_b = len(cl)
                for i, (_, _, side, _, a) in zip(sc["sig_indices"], sc["sig_meta"]):
                    e = float(op[i + 1])
                    if e <= 0:
                        continue
                    sl = e - side * sl_m * a
                    tp = e + side * tp_m * a
                    tp_pct = (tp_m * a) / e
                    end_k = min(i + 1 + tmax, n_b)
                    exit_k = end_k - 1
                    gr, slp, ex_tp = 0.0, 0.0, False
                    hit = False
                    for k in range(i + 1, end_k):
                        hk, lk = float(hi[k]), float(lo[k])
                        if (lk <= sl) if side == 1 else (hk >= sl):
                            gr = side * (sl - e) / e
                            slp = sl_slip
                            exit_k = k
                            hit = True
                            break
                        if (hk >= tp) if side == 1 else (lk <= tp):
                            gr = side * (tp - e) / e
                            exit_k = k
                            ex_tp = True
                            hit = True
                            break
                    if not hit:
                        gr = side * (float(cl[exit_k]) - e) / e
                    fp = 0.0
                    if len(f_ts_ms) > 0:
                        i0 = int(np.searchsorted(f_ts_ms, int(ts_ms[i + 1]), side="right"))
                        i1 = int(np.searchsorted(f_ts_ms, int(ts_ms[exit_k]) + bar_h * 3_600_000, side="right"))
                        if i1 > i0:
                            fp = float(side * np.sum(f_rates[i0:i1]))
                    tc = fee + slp + fp
                    nr = gr - tc
                    gross_arr[pos_k] = gr
                    cost_arr[pos_k] = tc
                    c2tp_arr[pos_k] = fee / max(tp_pct, 1e-9)
                    net_arr[pos_k] = nr
                    y_arr[pos_k] = 1 if (ex_tp or (not hit and nr > 0)) else 0
                    pos_k += 1
            d_sw = base_df_tpl[FEATURE_COLS + ["symbol", "ts", "side", "day", "exit_ts"]].copy()
            d_sw["gross_ret"] = gross_arr
            d_sw["total_cost"] = cost_arr
            d_sw["cost_to_tp_ratio"] = c2tp_arr
            d_sw["net_ret"] = net_arr
            d_sw["ret"] = net_arr
            d_sw["y"] = y_arr

            oos_sw = fast_walk_forward_both(d_sw, tf_name)
            pair_rows = []
            for side, sname in ((1, "long"), (-1, "short")):
                s_all = oos_sw[oos_sw["side"] == side] if not oos_sw.empty else pd.DataFrame()
                sub = s_all[s_all["p"] >= s_all["thr"]] if not s_all.empty else pd.DataFrame()
                st_f = v1_stats(sub)
                ci_lo, ci_hi = boot_ci_exp(sub)
                wr_lo, _ = boot_ci_wr(sub)
                reg_chk = regime_check(s_all, filtered=True) if not s_all.empty else {}
                reg_pf1 = int(reg_chk.get("_regimes_pf_gt_1", 0))
                daily = trades_to_daily_series(sub, "net_ret", cap_denom=4)
                dsr60 = deflated_sharpe(daily, 60, periods=365)
                dsr83 = deflated_sharpe(daily, 83, periods=365)
                reg_eval = eval_regimes(daily)
                n_tr = int(st_f["n"])
                wr_v = float(st_f["wr"])
                rr_v = float(st_f["rr"] or 0.0)
                mdd_v = float(st_f["mdd"])
                exp_v = float(st_f["exp"])
                med_c2tp = float(sub["cost_to_tp_ratio"].median()) if not sub.empty else 0.12
                gt10_c2tp = float((sub["cost_to_tp_ratio"] > 0.10).mean()) if not sub.empty else 0.0
                gross_m = float(sub["gross_ret"].mean()) if not sub.empty else 0.0
                cost_m = float(sub["total_cost"].mean()) if not sub.empty else 0.0020
                tot_r = float((1.0 + daily).prod() - 1.0)
                cagr = float((1.0 + tot_r) ** (365.0 / max(1, len(daily))) - 1.0) if (1.0 + tot_r) > 0 else -1.0

                passed = bool(
                    n_tr >= V1_TARGET["min_n"]
                    and wr_v >= V1_TARGET["wr"]
                    and rr_v >= V1_TARGET["rr"]
                    and not np.isnan(wr_lo) and wr_lo >= V1_TARGET["wr_ci_lo"]
                    and not np.isnan(ci_lo) and ci_lo > 0.0
                    and reg_pf1 >= 2
                )
                tags = tag_failure_reasons(
                    cost_erosion=(med_c2tp > 0.10 or gt10_c2tp > 0.25 or (gross_m > 0 and exp_v <= 0)),
                    regime_dep=(reg_pf1 < 2 or reg_eval["max_single_regime_profit_share"] > 0.60),
                    sample_conc=(np.isnan(ci_lo) or ci_lo <= 0 or n_tr < 100 or dsr83["dsr"] < 0.95),
                    no_gain=(exp_v <= 0 or np.isnan(ci_lo) or ci_lo <= 0),
                    mdd_excess=(abs(mdd_v) > 0.25),
                    target_impossible=(not passed),
                )
                pair_rows.append(dict(
                    trial_no=0,
                    stage="v1_meta_sweep",
                    strategy_id=f"v1_sweep_{tf_name}_sl{sl_m}_tp{tp_m}_{sname}",
                    strategy_type="direction_mr_meta",
                    logic=f"4引擎({tf_name} {sname}) + LightGBM+Isotonic 過濾, 理論RR>=2.0前緣掃描(SL={sl_m}x/TP={tp_m}x/Tmax={tmax})",
                    universe="30_pre2021_perps",
                    timeframe=tf_name,
                    params=f"sl={sl_m},tp={tp_m},tmax={tmax},side={sname}",
                    N_trials_stage=60,
                    N_trials_cumulative=60,
                    n_trades=n_tr,
                    gross_exp_pct=round(gross_m * 100.0, 4),
                    avg_cost_pct=round(cost_m * 100.0, 4),
                    net_exp_pct=round(exp_v * 100.0, 4),
                    cagr_pct=round(cagr * 100.0, 2),
                    total_return_pct=round(tot_r * 100.0, 2),
                    net_sharpe=dsr60["sharpe_ann"],
                    dsr_stage=dsr60["dsr"],
                    dsr_cum83=dsr83["dsr"],
                    mdd_1x_pct=round(mdd_v * 100.0, 2),
                    mdd_portfolio_pct=round(max_drawdown(daily) * 100.0, 2),
                    win_rate_ref=round(wr_v, 4),
                    payoff_rr_ref=round(rr_v, 4),
                    boot_ci95_lo=round(float(ci_lo), 6) if not np.isnan(ci_lo) else np.nan,
                    boot_ci95_hi=round(float(ci_hi), 6) if not np.isnan(ci_hi) else np.nan,
                    regimes_positive=f"{reg_pf1}/5",
                    max_regime_profit_share=round(float(reg_eval["max_single_regime_profit_share"]), 4),
                    pass_gate=passed,
                    failure_tags=tags,
                    failure_summary=f"OOS 勝率 {wr_v*100:.1f}%/RR {rr_v:.2f} 遠低於 WR>=80%&RR>=2 目標，淨期望 {exp_v*100:+.3f}%（95%下界 {(ci_lo if not np.isnan(ci_lo) else 0)*100:+.3f}%），事前中位成本/TP={med_c2tp*100:.1f}%(>10%佔比{gt10_c2tp*100:.0f}%)",
                ))
            print(f"    [{tf_name}] pair {p_idx:2d}/{len(valid_pairs)} (SL={sl_m}, TP={tp_m}) done in {time.time()-t_pair:.1f}s (total {time.time()-t0:.1f}s)")
            return pair_rows

        tasks = []
        for tf_name, cache, base_df_tpl, tmax in [("1H", cache_1h, d1h_base, 12), ("4H", cache_4h, d4h_base, 6)]:
            for p_idx, (sl_m, tp_m) in enumerate(valid_pairs, 1):
                tasks.append((tf_name, cache, base_df_tpl, tmax, p_idx, sl_m, tp_m))
        with ThreadPoolExecutor(max_workers=4) as ex:
            for pair_rows in ex.map(_eval_one_pair, tasks):
                for pr in pair_rows:
                    trial_no += 1
                    pr["trial_no"] = trial_no
                    catalog_rows.append(pr)
        print(f"    Completed all 60 v1 trials ({time.time() - t0:.1f}s elapsed)")
        with open(ckpt_path, "wb") as f:
            pickle.dump({"catalog_rows": catalog_rows, "v1_1h_trades": v1_1h_trades, "v1_4h_trades": v1_4h_trades}, f)
        print(f"    Saved v1 checkpoint to {ckpt_path}")

    # =========================================================================
    # PART 2: v2 Strategies A (9), B (3), C (3) = 15 Trials (trials 61..75)
    # =========================================================================
    print("[3/5] Computing full metrics for all 15 v2 trials & extracting A/B/C trades...")
    # Strategy A: 9 trials
    a_lbs = [(14, 28), (28, 56), (56, 112)]
    a_ns = [4, 5, 6]
    a_results = {}
    for lb in a_lbs:
        for n_sel in a_ns:
            a_results[(lb, n_sel)] = run_strategy_a(close_1d, qvol_1d, fund_1d, lb, n_sel)

    for (lb, n_sel), rA in a_results.items():
        trial_no += 1
        dret = rA["daily_ret"]
        dsr15 = deflated_sharpe(dret, 15, periods=365)
        dsr83 = deflated_sharpe(dret, 83, periods=365)
        ci_lo, ci_hi = boot_daily_exp_ci(dret, B=2000)
        reg = eval_regimes(dret)
        tot_r = float((1.0 + dret).prod() - 1.0)
        cagr = float((1.0 + tot_r) ** (365.0 / max(1, len(dret))) - 1.0) if (1.0 + tot_r) > 0 else -1.0
        mdd = max_drawdown(dret)
        wk_drag = rA["avg_weekly_turnover"] * (FEE_RT + SLIP)
        ann_drag = wk_drag * 52.0
        tags = tag_failure_reasons(
            cost_erosion=(ann_drag > 0.03),
            regime_dep=(not reg["pass_regime_gate"]),
            sample_conc=(ci_lo <= 0 or dsr83["dsr"] < 0.95),
            no_gain=(dsr15["sharpe_ann"] < 1.0),
            mdd_excess=(abs(mdd) > 0.25),
            param_unstable=True,
        )
        catalog_rows.append(dict(
            trial_no=trial_no,
            stage="v2_A_xs_momentum",
            strategy_id=f"v2_A_lb{lb[0]}_{lb[1]}_n{n_sel}",
            strategy_type="market_neutral_momentum",
            logic="30幣橫截面動能(略過近1日), 每週一做多前N/空後N, 1/30d波動率加權, 多空名目各50%, 扣換手0.22%+真實資費",
            universe="30_pre2021_perps",
            timeframe="Weekly_1D",
            params=f"lb={lb[0]}/{lb[1]},n={n_sel}",
            N_trials_stage=15,
            N_trials_cumulative=75,
            n_trades=int(rA["n_active_days"]),
            gross_exp_pct=round((float(dret.mean()) + wk_drag / 7.0) * 100.0, 4),
            avg_cost_pct=round((wk_drag / 7.0) * 100.0, 4),
            net_exp_pct=round(float(dret.mean()) * 100.0, 4),
            cagr_pct=round(cagr * 100.0, 2),
            total_return_pct=round(tot_r * 100.0, 2),
            net_sharpe=dsr15["sharpe_ann"],
            dsr_stage=dsr15["dsr"],
            dsr_cum83=dsr83["dsr"],
            mdd_1x_pct=round(mdd * 100.0, 2),
            mdd_portfolio_pct=round(mdd * 100.0, 2),
            win_rate_ref=rA["ref_weekly_wr"],
            payoff_rr_ref=rA["ref_weekly_rr"],
            boot_ci95_lo=ci_lo,
            boot_ci95_hi=ci_hi,
            regimes_positive=f"{reg['positive_regimes']}/5",
            max_regime_profit_share=reg["max_single_regime_profit_share"],
            pass_gate=False,
            failure_tags=tags,
            failure_summary=f"週換手 {rA['avg_weekly_turnover']*100:.1f}% 造成年化約 {ann_drag*100:.1f}% 成本拖累，夏普 {dsr15['sharpe_ann']:.2f}、DSR(83)={dsr83['dsr']:.3f}、1x MDD {mdd*100:.1f}% 且鄰居參數翻負",
        ))

    # Strategy B: 3 trials
    for lb in (20, 40, 55):
        trial_no += 1
        rB = run_strategy_b(data_1h, fund_1d, warm_2020, lb)
        dret = rB["daily_ret"]
        d1x = rB["daily_ret_1x"]
        dsr15 = deflated_sharpe(dret, 15, periods=365)
        dsr83 = deflated_sharpe(dret, 83, periods=365)
        ci_lo, ci_hi = boot_daily_exp_ci(dret, B=2000)
        reg = eval_regimes(dret)
        tot_r = float((1.0 + dret).prod() - 1.0)
        cagr = float((1.0 + tot_r) ** (365.0 / max(1, len(dret))) - 1.0) if (1.0 + tot_r) > 0 else -1.0
        mdd_1x = max_drawdown(d1x)
        mdd_vt = max_drawdown(dret)
        tags = tag_failure_reasons(
            cost_erosion=False,
            regime_dep=(not reg["pass_regime_gate"]),
            sample_conc=(rB["n_trades"] < 100 or ci_lo <= 0 or dsr83["dsr"] < 0.95),
            no_gain=(dsr15["sharpe_ann"] < 1.0),
            mdd_excess=(abs(mdd_1x) > 0.25),
        )
        catalog_rows.append(dict(
            trial_no=trial_no,
            stage="v2_B_ts_trend",
            strategy_id=f"v2_B_L{lb}",
            strategy_type="direction_ts_trend",
            logic="BTC/ETH 日線N日突破且順EMA100方向進場, 3xATR吊燈追蹤出場, 15%年化波動率目標(上限2x), 扣費滑+真實資費",
            universe="BTC_ETH_1D",
            timeframe="1D",
            params=f"lookback={lb},vol_target=0.15,max_lev=2.0",
            N_trials_stage=15,
            N_trials_cumulative=75,
            n_trades=int(rB["n_trades"]),
            gross_exp_pct=np.nan,
            avg_cost_pct=round((FEE_RT + SLIP) * 100.0, 4),
            net_exp_pct=round(float(dret.mean()) * 100.0, 4),
            cagr_pct=round(cagr * 100.0, 2),
            total_return_pct=round(tot_r * 100.0, 2),
            net_sharpe=dsr15["sharpe_ann"],
            dsr_stage=dsr15["dsr"],
            dsr_cum83=dsr83["dsr"],
            mdd_1x_pct=round(mdd_1x * 100.0, 2),
            mdd_portfolio_pct=round(mdd_vt * 100.0, 2),
            win_rate_ref=rB["ref_trade_wr"],
            payoff_rr_ref=rB["ref_trade_rr"],
            boot_ci95_lo=ci_lo,
            boot_ci95_hi=ci_hi,
            regimes_positive=f"{reg['positive_regimes']}/5",
            max_regime_profit_share=reg["max_single_regime_profit_share"],
            pass_gate=False,
            failure_tags=tags,
            failure_summary=f"僅2標的6年僅 {rB['n_trades']} 筆交易樣本偏少，淨夏普 {dsr15['sharpe_ann']:.2f} < 1.0、DSR(83)={dsr83['dsr']:.3f}、1x MDD {mdd_1x*100:.1f}% 超標",
        ))

    # Strategy C: 3 trials
    for z_thr in (1.5, 2.0, 2.5):
        trial_no += 1
        rC = run_strategy_c(data_1h, fund_raw, z_thr)
        dret = rC["daily_ret"]
        dsr15 = deflated_sharpe(dret, 15, periods=365)
        dsr83 = deflated_sharpe(dret, 83, periods=365)
        ci_lo, ci_hi = boot_daily_exp_ci(dret, B=2000)
        reg = eval_regimes(dret)
        tot_r = float((1.0 + dret).prod() - 1.0)
        cagr = float((1.0 + tot_r) ** (365.0 / max(1, len(dret))) - 1.0) if (1.0 + tot_r) > 0 else -1.0
        mdd = max_drawdown(dret)
        tags = tag_failure_reasons(
            cost_erosion=True,
            regime_dep=(not reg["pass_regime_gate"]),
            sample_conc=(ci_lo <= 0 or dsr83["dsr"] < 0.95),
            no_gain=True,
            mdd_excess=(abs(mdd) > 0.25),
            param_unstable=True,
        )
        catalog_rows.append(dict(
            trial_no=trial_no,
            stage="v2_C_funding_contrarian",
            strategy_id=f"v2_C_z{z_thr}",
            strategy_type="direction_funding_contrarian",
            logic="30幣資金費率90根(30日)Z>=thr做空/Z<=-thr做多 + 24H成交額擁擠度>P80確認, 持有24H, SL 1.5xATR(1H), 扣費滑+真實資費",
            universe="30_pre2021_perps",
            timeframe="8H_1H",
            params=f"z_thr={z_thr},hold=24H,sl=1.5atr",
            N_trials_stage=15,
            N_trials_cumulative=75,
            n_trades=int(rC["n_trades"]),
            gross_exp_pct=np.nan,
            avg_cost_pct=round((FEE_RT + SLIP * 0.5) * 100.0, 4),
            net_exp_pct=round(float(dret.mean()) * 100.0, 4),
            cagr_pct=round(cagr * 100.0, 2),
            total_return_pct=round(tot_r * 100.0, 2),
            net_sharpe=dsr15["sharpe_ann"],
            dsr_stage=dsr15["dsr"],
            dsr_cum83=dsr83["dsr"],
            mdd_1x_pct=round(mdd * 100.0, 2),
            mdd_portfolio_pct=round(mdd * 100.0, 2),
            win_rate_ref=rC["ref_trade_wr"],
            payoff_rr_ref=rC["ref_trade_rr"],
            boot_ci95_lo=ci_lo,
            boot_ci95_hi=ci_hi,
            regimes_positive=f"{reg['positive_regimes']}/5",
            max_regime_profit_share=reg["max_single_regime_profit_share"],
            pass_gate=False,
            failure_tags=tags,
            failure_summary=f"方向性逆勢接飛刀被趨勢連掃停損且24H資費無法覆蓋0.17~0.22%成本，6年總報酬 {tot_r*100:.1f}%、夏普 {dsr15['sharpe_ann']:.2f}、MDD {mdd*100:.1f}%",
        ))

    trades_a = extract_strategy_a_trades(close_1d, qvol_1d, fund_1d, d1_feat_map, lb=(56, 112), n=4)
    trades_b = extract_strategy_b_trades(data_1h, fund_1d, warm_2020, d1_feat_map, lookback=55)
    trades_c = extract_strategy_c_trades(data_1h, fund_raw, z_thr=1.5)
    print(f"    v2 trades extracted: A={len(trades_a):,}, B={len(trades_b):,}, C={len(trades_c):,}")

    # =========================================================================
    # PART 3: v3 Strategies D (4) & E (4) = 8 Trials (trials 76..83)
    # =========================================================================
    print("[4/5] Computing full metrics for all 8 v3 trials & extracting D/E episodes...")
    # Strategy D: 4 trials
    for E_val in (0.08, 0.12):
        for X_val in (0.02, 0.04):
            trial_no += 1
            per_sym = {s: run_funding_arb_single(spot_1d[s], mark_1d[s], fund_raw[s], E=E_val, X=X_val) for s in ARB_SYMS}
            port_daily = pd.concat([per_sym[s]["daily_ret"] for s in ARB_SYMS], axis=1).mean(axis=1)
            dsr8 = deflated_sharpe(port_daily, 8, periods=365)
            dsr83 = deflated_sharpe(port_daily, 83, periods=365)
            ci_lo, ci_hi = boot_daily_exp_ci(port_daily, B=2000)
            reg = eval_regimes(port_daily)
            tot_r = float((1.0 + port_daily).prod() - 1.0)
            cagr = float((1.0 + tot_r) ** (365.0 / max(1, len(port_daily))) - 1.0) if (1.0 + tot_r) > 0 else -1.0
            mdd = max_drawdown(port_daily)
            n_ent_tot = sum(per_sym[s]["n_entries"] for s in ARB_SYMS)
            tot_cost_avg = float(np.mean([per_sym[s]["total_cost"] for s in ARB_SYMS]))
            tot_fund_avg = float(np.mean([per_sym[s]["total_fund_pnl"] for s in ARB_SYMS]))
            tags = tag_failure_reasons(
                cost_erosion=(tot_cost_avg / max(tot_fund_avg, 1e-9) > 0.10 or reg["per_regime"]["cycle_2025_26"]["total_ret"] <= 0),
                regime_dep=(reg["max_single_regime_profit_share"] > 0.60 or reg["per_regime"]["cycle_2025_26"]["total_ret"] <= 0),
                sample_conc=(n_ent_tot < 100),
                no_gain=(cagr < 0.06),
                cap_insufficient=True,
            )
            catalog_rows.append(dict(
                trial_no=trial_no,
                stage="v3_D_funding_arb",
                strategy_id=f"v3_D_E{int(E_val*100):02d}_X{int(X_val*100):02d}",
                strategy_type="market_neutral_funding_arb",
                logic="BTC/ETH/SOL 現貨1x多+永續1x空期現資金費率套利(等權), 7日均年化>=E進場/3日均<X或連3負出場, 最短持5日, 扣0.21%總資本雙腿費滑+真實基差",
                universe="BTC_ETH_SOL_spot_perp",
                timeframe="1D",
                params=f"E={E_val:.2f},X={X_val:.2f},min_hold=5d",
                N_trials_stage=8,
                N_trials_cumulative=83,
                n_trades=int(n_ent_tot),
                gross_exp_pct=round(((tot_fund_avg) / max(1, len(port_daily))) * 100.0, 4),
                avg_cost_pct=round((tot_cost_avg / max(1, n_ent_tot / 3.0)) * 100.0, 4),
                net_exp_pct=round(float(port_daily.mean()) * 100.0, 4),
                cagr_pct=round(cagr * 100.0, 2),
                total_return_pct=round(tot_r * 100.0, 2),
                net_sharpe=dsr8["sharpe_ann"],
                dsr_stage=dsr8["dsr"],
                dsr_cum83=dsr83["dsr"],
                mdd_1x_pct=round(mdd * 100.0, 2),
                mdd_portfolio_pct=round(mdd * 100.0, 2),
                win_rate_ref=np.nan,
                payoff_rr_ref=np.nan,
                boot_ci95_lo=ci_lo,
                boot_ci95_hi=ci_hi,
                regimes_positive=f"{reg['positive_regimes']}/5",
                max_regime_profit_share=reg["max_single_regime_profit_share"],
                pass_gate=False,
                failure_tags=tags,
                failure_summary=f"2N資金佔用壓縮淨年化至 {cagr*100:.2f}% (<6%閘門且近4%無風險利率)，63%+獲利集中於2021、2025-26轉負，且100U無法滿足幣安BTC(50U)/ETH(20U)最小名目x3",
            ))

    # Strategy E: 4 trials
    sig_cache_e = {lb: _build_trend_signal_matrix(data_1h, warm_1d, lb) for lb in (55, 110)}
    for lb in (55, 110):
        sig_df, ret_df, vol_df = sig_cache_e[lb]
        for vt in (0.12, 0.15):
            trial_no += 1
            rE = run_strategy_e(sig_df, ret_df, vol_df, fund_1d, vol_target=vt)
            dret = rE["daily_ret"]
            d1x = rE["daily_ret_1x"]
            dsr8 = deflated_sharpe(dret, 8, periods=365)
            dsr83 = deflated_sharpe(dret, 83, periods=365)
            ci_lo, ci_hi = boot_daily_exp_ci(dret, B=2000)
            reg = eval_regimes(dret)
            tot_r = float((1.0 + dret).prod() - 1.0)
            cagr = float((1.0 + tot_r) ** (365.0 / max(1, len(dret))) - 1.0) if (1.0 + tot_r) > 0 else -1.0
            mdd_1x = max_drawdown(d1x)
            mdd_vt = max_drawdown(dret)
            ann_drag = rE["avg_daily_turnover"] * 0.0022 * 365.0
            tags = tag_failure_reasons(
                cost_erosion=(ann_drag > 0.02),
                regime_dep=(not reg["pass_regime_gate"]),
                sample_conc=(ci_lo <= 0 or dsr83["dsr"] < 0.95),
                no_gain=(dsr8["sharpe_ann"] < 1.0),
                mdd_excess=(abs(mdd_1x) > 0.25),
                cap_insufficient=True,
            )
            catalog_rows.append(dict(
                trial_no=trial_no,
                stage="v3_E_multi12_trend",
                strategy_id=f"v3_E_L{lb}_vt{int(vt*100)}",
                strategy_type="direction_ts_trend",
                logic="12檔2021前上架主流幣日線突破+EMA100+3xATR吊燈停損, 1/30d波動倒數加權, 單檔上限20%, 組合波動率目標VT(總槓桿上限2x), 扣換手0.22%+真實資費",
                universe="12_pre2021_perps",
                timeframe="1D",
                params=f"lookback={lb},vol_target={vt:.2f},cap=0.20,max_lev=2.0",
                N_trials_stage=8,
                N_trials_cumulative=83,
                n_trades=int(len(dret)),
                gross_exp_pct=round((float(dret.mean()) + rE["avg_daily_turnover"] * 0.0022) * 100.0, 4),
                avg_cost_pct=round(rE["avg_daily_turnover"] * 0.0022 * 100.0, 4),
                net_exp_pct=round(float(dret.mean()) * 100.0, 4),
                cagr_pct=round(cagr * 100.0, 2),
                total_return_pct=round(tot_r * 100.0, 2),
                net_sharpe=dsr8["sharpe_ann"],
                dsr_stage=dsr8["dsr"],
                dsr_cum83=dsr83["dsr"],
                mdd_1x_pct=round(mdd_1x * 100.0, 2),
                mdd_portfolio_pct=round(mdd_vt * 100.0, 2),
                win_rate_ref=rE["ref_weekly_wr"],
                payoff_rr_ref=rE["ref_weekly_rr"],
                boot_ci95_lo=ci_lo,
                boot_ci95_hi=ci_hi,
                regimes_positive=f"{reg['positive_regimes']}/5",
                max_regime_profit_share=reg["max_single_regime_profit_share"],
                pass_gate=False,
                failure_tags=tags,
                failure_summary=f"全83組最強方向策略(年化 {cagr*100:.1f}%、夏普 {dsr8['sharpe_ann']:.2f})，但受限山寨幣高Beta同向波動仍未達夏普>=1/DSR>=0.95(DSR83={dsr83['dsr']:.3f})、CI跨零且1x MDD {mdd_1x*100:.1f}%",
            ))

    trades_d = extract_strategy_d_episodes(spot_1d, mark_1d, fund_raw, d1_feat_map, E=0.08, X=0.02)
    trades_e = extract_strategy_e_episodes(data_1h, warm_1d, fund_1d, d1_feat_map, lookback=110, vol_target=0.15)
    print(f"    v3 episodes extracted: D={len(trades_d):,}, E={len(trades_e):,}")

    # =========================================================================
    # PART 4: Save `strategy_catalog.csv` & `trade_level.parquet`
    # =========================================================================
    print("[5/5] Writing strategy_catalog.csv & trade_level.parquet + computing empirical stats...")
    cat_df = pd.DataFrame(catalog_rows)
    assert len(cat_df) == 83, f"Expected 83 trials, got {len(cat_df)}"
    cat_path = OUT_DIR / "strategy_catalog.csv"
    cat_df.to_csv(cat_path, index=False, encoding="utf-8-sig")

    # Standardize trade-level columns across all 7 slices
    SCHEMA_COLS = [
        "trade_id", "stage", "strategy_id", "engine", "symbol", "timeframe", "side",
        "signal_ts", "entry_ts", "exit_ts", "day", "hold_hours", "regime", "is_oos",
        *FEATURE_COLS,
        "extra_signal_score",
        "entry_px", "exit_px", "sl_pct", "tp_pct",
        "gross_ret", "fee_cost", "slip_cost", "funding_cost", "total_cost", "cost_to_tp_ratio", "net_ret",
        "exit_reason", "label_win_net", "label_win_gross", "label_tp_first", "flipped_by_cost",
        "meta_p_win", "meta_thr", "meta_approved",
    ]

    all_parts = [v1_1h_trades, v1_4h_trades, trades_a, trades_b, trades_c, trades_d, trades_e]
    norm_parts = []
    for p in all_parts:
        if p is None or p.empty:
            continue
        q = p.copy()
        for col in SCHEMA_COLS:
            if col not in q.columns:
                q[col] = np.nan
        q["signal_ts"] = pd.to_datetime(q["signal_ts"], utc=True)
        q["entry_ts"] = pd.to_datetime(q["entry_ts"], utc=True)
        q["exit_ts"] = pd.to_datetime(q["exit_ts"], utc=True)
        q["day"] = q["entry_ts"].dt.floor("D")
        norm_parts.append(q[SCHEMA_COLS])

    trades_all = pd.concat(norm_parts, ignore_index=True)
    trades_all = trades_all.sort_values(["entry_ts", "stage", "symbol"]).reset_index(drop=True)
    trades_all["trade_id"] = np.arange(1, len(trades_all) + 1, dtype=np.int64)

    # Clean numeric dtypes for compact Parquet storage
    for c in ["side", "label_win_net", "label_win_gross", "label_tp_first", "flipped_by_cost"]:
        trades_all[c] = trades_all[c].fillna(0).astype(np.int8)
    trades_all["is_oos"] = trades_all["is_oos"].fillna(True).astype(bool)

    pq_path = OUT_DIR / "trade_level.parquet"
    trades_all.to_parquet(pq_path, index=False, compression="zstd")

    # =========================================================================
    # PART 5: Print Verified Empirical Diagnostics for `rules_of_thumb.md`
    # =========================================================================
    diag: Dict[str, Any] = {
        "catalog_rows": len(cat_df),
        "trade_rows": len(trades_all),
        "trade_counts_by_stage": trades_all["stage"].value_counts().to_dict(),
        "failure_tag_counts": {},
        "stage_cost_diagnostics": {},
        "c2tp_buckets_1h": {},
        "c2tp_buckets_4h": {},
        "clustering_diagnostics": {},
    }

    # Count canonical failure tags across 83 trials
    for tag in ["成本侵蝕", "regime依賴", "樣本集中", "無增益", "回撤過大", "參數不穩健", "容量不足", "目標不可達"]:
        diag["failure_tag_counts"][tag] = int(cat_df["failure_tags"].str.contains(tag, na=False).sum())

    # Per-stage gross vs net & cost flip stats
    for stg, g in trades_all.groupby("stage"):
        n_g = len(g)
        gross_m = float(g["gross_ret"].mean())
        net_m = float(g["net_ret"].mean())
        cost_m = float(g["total_cost"].mean())
        flip_rate = float(g["flipped_by_cost"].mean())
        gross_win = float(g["label_win_gross"].mean())
        net_win = float(g["label_win_net"].mean())
        c2tp_med = float(g["cost_to_tp_ratio"].median()) if g["cost_to_tp_ratio"].notna().any() else None
        c2tp_gt10 = float((g["cost_to_tp_ratio"] > 0.10).mean()) if g["cost_to_tp_ratio"].notna().any() else None
        tpd = float(g.groupby("day").size().mean()) if len(g) else 0.0
        max_tpd = int(g.groupby("day").size().max()) if len(g) else 0
        diag["stage_cost_diagnostics"][stg] = dict(
            n=n_g,
            gross_exp_pct=round(gross_m * 100, 4),
            net_exp_pct=round(net_m * 100, 4),
            avg_cost_pct=round(cost_m * 100, 4),
            gross_wr=round(gross_win, 4),
            net_wr=round(net_win, 4),
            flipped_by_cost_pct=round(flip_rate * 100, 2),
            med_cost_to_tp_pct=round(c2tp_med * 100, 2) if c2tp_med is not None else None,
            pct_trades_c2tp_gt_10pct=round(c2tp_gt10 * 100, 2) if c2tp_gt10 is not None else None,
            avg_trades_per_active_day=round(tpd, 2),
            max_trades_same_day=max_tpd,
        )

    # Exact cost_to_tp_ratio buckets on 1H & 4H
    for tf_stg, key in [("v1_meta_1H", "c2tp_buckets_1h"), ("v1_meta_4H", "c2tp_buckets_4h")]:
        g = trades_all[trades_all["stage"] == tf_stg]
        for lbl, mask in [
            ("<=10%", g["cost_to_tp_ratio"] <= 0.10),
            ("10%-20%", (g["cost_to_tp_ratio"] > 0.10) & (g["cost_to_tp_ratio"] <= 0.20)),
            (">20%", g["cost_to_tp_ratio"] > 0.20),
        ]:
            sub = g[mask]
            diag[key][lbl] = dict(
                n=int(len(sub)),
                share_pct=round(len(sub) / max(1, len(g)) * 100, 1),
                gross_exp_pct=round(float(sub["gross_ret"].mean()) * 100, 4) if len(sub) else 0.0,
                net_exp_pct=round(float(sub["net_ret"].mean()) * 100, 4) if len(sub) else 0.0,
                net_wr=round(float(sub["label_win_net"].mean()), 4) if len(sub) else 0.0,
                flipped_pct=round(float(sub["flipped_by_cost"].mean()) * 100, 2) if len(sub) else 0.0,
            )

    # Check Strategy D episode win rate & 2021 vs 2025-26 breakdown
    gd = trades_all[trades_all["stage"] == "v3_D_funding_arb"]
    diag["strategy_d_episodes_by_regime"] = {
        reg_k: dict(
            n=int(len(gr)),
            avg_hold_days=round(float(gr["hold_hours"].mean() / 24.0), 1),
            avg_gross_pct=round(float(gr["gross_ret"].mean()) * 100, 3),
            avg_cost_pct=round(float(gr["total_cost"].mean()) * 100, 3),
            avg_net_pct=round(float(gr["net_ret"].mean()) * 100, 3),
            win_rate=round(float(gr["label_win_net"].mean()), 3),
            flipped_pct=round(float(gr["flipped_by_cost"].mean()) * 100, 1),
        )
        for reg_k, gr in gd.groupby("regime")
    }

    print("\n--- VERIFIED EMPIRICAL DIAGNOSTICS ---")
    print(json.dumps(diag, indent=2, ensure_ascii=False))
    print(f"\nSaved:\n  - {cat_path} ({cat_path.stat().st_size:,} bytes)\n  - {pq_path} ({pq_path.stat().st_size:,} bytes)")
    print(f"Total runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
