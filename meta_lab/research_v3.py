"""v3 Institutional Research & Strict Dual-Gate Verification (2021-01 ~ 2026-12).

Pre-registered trials:
  - N_trials_v3 = 8 (Strategy D: 4 trials, Strategy E: 4 trials)
  - N_trials_cumulative = 83 (v1: 60 + v2: 15 + v3: 8)

Strategy D: Delta-Neutral Spot-Long + Perpetual-Short Funding Rate Carry (BTC, ETH, SOL)
  - Grid (4 trials): E in {8%, 12%} x X in {2%, 4%}, min_hold = 5d
  - Costs: Spot taker 0.10%x2 + Perp taker 0.05%x2 + Slippage 0.03%x4 (0.42% RT on notional = 0.21% on 2N capital)
  - Daily Basis PnL included (real Binance Spot close vs real Futures Mark Price close)
  - Stress tests: 2021 extreme rally, 2022-05 LUNA, 2022-11 FTX + daily basis widening > 1% + 1x margin calls
  - Capacity check at 100U using LIVE Binance Spot & Futures MIN_NOTIONAL filters

Strategy E: 12-Asset Time-Series Trend (12 pre-2021 perpetuals, inheriting B best = 55d)
  - Grid (4 trials): L in {55, 110} x vol_target in {12%, 15%}, max leverage 2x, single-asset cap 20%
  - Cost: turnover x 0.22% + exact real daily funding
  - Gate E: Identical word-for-word to v2's 7 gates!

Auto-generates `negative_results_sft.jsonl` if both D & E fail their gates ("無可上線 Alpha，研究結案").
"""
from __future__ import annotations

import json
import shutil
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from meta_lab.research_v2 import (
    ARTIFACT_DIR,
    CHART_DIR,
    EVAL_END,
    EVAL_START,
    REGIMES,
    boot_daily_exp_ci,
    build_v1_mr_daily_benchmark,
    deflated_sharpe,
    eval_regimes,
    fetch_btc_eth_2020_warmup,
    load_archive,
    max_drawdown,
    run_strategy_a,
    run_strategy_b,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
META_DIR = Path(__file__).resolve().parent
V3_DATA_DIR = ROOT / "data" / "meta_parquet" / "v3_extra"

ARB_SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
TREND12_SYMS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "SOLUSDT", "DOGEUSDT",
    "ADAUSDT", "LINKUSDT", "LTCUSDT", "BCHUSDT", "DOTUSDT", "AVAXUSDT",
]

N_TRIALS_V3 = 8
N_TRIALS_CUMULATIVE = 83  # 60 (v1) + 15 (v2) + 8 (v3)


def load_v3_extra(data_1h: Dict[str, pd.DataFrame]) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, Any]]:
    spot_1d: Dict[str, pd.DataFrame] = {}
    mark_1d: Dict[str, pd.DataFrame] = {}
    warm_1d: Dict[str, pd.DataFrame] = {}

    for sym in ARB_SYMS:
        sp = pd.read_parquet(V3_DATA_DIR / f"{sym}_spot_1d.parquet")
        sp["ts"] = pd.to_datetime(sp["ts"], utc=True)
        sp = sp.sort_values("ts").drop_duplicates("ts").set_index("ts")

        mk = pd.read_parquet(V3_DATA_DIR / f"{sym}_mark_1d.parquet")
        mk["ts"] = pd.to_datetime(mk["ts"], utc=True)
        mk = mk.sort_values("ts").drop_duplicates("ts").set_index("ts")

        # Fallback any handful of missing Vision mark-price days to exact futures 1D close from 1H archive
        perp_fb = data_1h[sym].set_index("ts").resample("1D", origin="epoch").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last"}
        ).dropna(subset=["close"])
        mk = mk.reindex(sp.index)
        for col in ("open", "high", "low", "close"):
            mk[col] = mk[col].fillna(perp_fb[col]).ffill()

        spot_1d[sym] = sp
        mark_1d[sym] = mk

    for sym in TREND12_SYMS:
        wp = V3_DATA_DIR / f"{sym}_warm2020_1d.parquet"
        if wp.exists():
            wdf = pd.read_parquet(wp)
            wdf["ts"] = pd.to_datetime(wdf["ts"], utc=True)
            warm_1d[sym] = wdf.sort_values("ts").drop_duplicates("ts")

    limits = json.loads((V3_DATA_DIR / "exchange_limits.json").read_text(encoding="utf-8"))
    return spot_1d, mark_1d, warm_1d, limits


# =============================================================================
# STRATEGY D: Delta-Neutral Spot-Long + Perpetual-Short Funding Rate Carry
# =============================================================================
def run_funding_arb_single(
    spot_df: pd.DataFrame,
    mark_df: pd.DataFrame,
    fund_raw_df: pd.DataFrame,
    E: float,
    X: float,
    min_hold: int = 5,
    c_spot: float = 0.0010,
    c_perp: float = 0.0005,
    slip: float = 0.0003,
) -> Dict[str, Any]:
    """Zero-leakage daily funding carry + basis PnL + exact 8H consecutive-negative check + stress tests."""
    idx = spot_df.index.intersection(mark_df.index).sort_values()
    spot_c = spot_df.loc[idx, "close"]
    perp_c = mark_df.loc[idx, "close"]
    perp_h = mark_df.loc[idx, "high"]
    perp_l = mark_df.loc[idx, "low"]

    # Daily funding sum (positive = longs pay shorts)
    f_raw = fund_raw_df.sort_values("ts").copy()
    f_daily = f_raw.set_index("ts")["fundingRate"].resample("1D", origin="epoch").sum().reindex(idx).fillna(0.0)

    # Exact "3 consecutive negative 8H funding settlements" flag known at end of each UTC day
    f_raw["consec3_neg"] = (
        (f_raw["fundingRate"] < 0)
        & (f_raw["fundingRate"].shift(1) < 0)
        & (f_raw["fundingRate"].shift(2) < 0)
    )
    consec3_neg_day = f_raw.set_index("ts")["consec3_neg"].resample("1D", origin="epoch").last().reindex(idx).ffill().fillna(False)

    ann7 = f_daily.rolling(7).mean() * 365.0
    ann3 = f_daily.rolling(3).mean() * 365.0
    basis = (perp_c / spot_c - 1.0)
    prev_basis = basis.shift(1)
    perp_prev_c = perp_c.shift(1)

    pos = 0
    held = 0
    entry_perp = 0.0
    n_entries = 0
    days_in_pos = 0

    rows = []
    basis_widen_days = []
    margin_warn_days = []
    liq_threat_days = []
    worst_intraday_spike = 0.0
    worst_cum_perp_rally = 0.0
    worst_basis_widen = 0.0

    # Stress windows
    stress_windows = {
        "extreme_2021": (pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2021-06-01", tz="UTC")),
        "luna_2022_05": (pd.Timestamp("2022-05-01", tz="UTC"), pd.Timestamp("2022-06-01", tz="UTC")),
        "ftx_2022_11": (pd.Timestamp("2022-11-01", tz="UTC"), pd.Timestamp("2022-12-01", tz="UTC")),
    }
    stress_stats = {
        k: {"days_active": 0, "max_basis_widen": 0.0, "basis_gt_1pct_days": 0, "max_1d_up_spike": 0.0, "max_cum_rally_unrebal": 0.0, "liq_triggered": False}
        for k in stress_windows
    }

    half_rt_cost = (c_spot + c_perp + 2.0 * slip) * 0.5  # 0.00105 on total capital 2N

    for d in idx[7:]:
        if d < EVAL_START or d > EVAL_END:
            continue
        r_fund = 0.0
        r_basis = 0.0
        cost = 0.0

        # 1) Realize today's PnL strictly from PRIOR day's position (zero lookahead!)
        if pos == 1:
            days_in_pos += 1
            db = float(basis.loc[d] - prev_basis.loc[d]) if pd.notna(prev_basis.loc[d]) else 0.0
            r_fund = float(f_daily.loc[d]) * 0.5
            r_basis = -db * 0.5
            held += 1

            # Stress & Margin checks while short 1x perp
            if db > worst_basis_widen:
                worst_basis_widen = db
            if db > 0.01:
                basis_widen_days.append((str(d.date()), round(db, 4)))

            pc_prev = float(perp_prev_c.loc[d]) if pd.notna(perp_prev_c.loc[d]) else entry_perp
            spike_1d = (float(perp_h.loc[d]) / pc_prev - 1.0) if pc_prev > 0 else 0.0
            cum_rally = (float(perp_h.loc[d]) / entry_perp - 1.0) if entry_perp > 0 else 0.0
            worst_intraday_spike = max(worst_intraday_spike, spike_1d)
            worst_cum_perp_rally = max(worst_cum_perp_rally, cum_rally)
            if spike_1d > 0.30:
                margin_warn_days.append((str(d.date()), round(spike_1d, 4)))
            if spike_1d >= 0.85:
                liq_threat_days.append((str(d.date()), round(spike_1d, 4)))

            for sk, (sa, sb) in stress_windows.items():
                if sa <= d < sb:
                    st = stress_stats[sk]
                    st["days_active"] += 1
                    st["max_basis_widen"] = round(max(st["max_basis_widen"], db), 4)
                    if db > 0.01:
                        st["basis_gt_1pct_days"] += 1
                    st["max_1d_up_spike"] = round(max(st["max_1d_up_spike"], spike_1d), 4)
                    st["max_cum_rally_unrebal"] = round(max(st["max_cum_rally_unrebal"], cum_rally), 4)
                    if spike_1d >= 0.85:
                        st["liq_triggered"] = True

        # 2) End-of-day enter/exit decision (effective starting tomorrow!)
        enter = bool(pos == 0 and pd.notna(ann7.loc[d]) and float(ann7.loc[d]) >= E and float(f_daily.loc[d]) > 0.0)
        exit_ = bool(
            pos == 1
            and held >= min_hold
            and ((pd.notna(ann3.loc[d]) and float(ann3.loc[d]) < X) or bool(consec3_neg_day.loc[d]))
        )
        if enter:
            cost = half_rt_cost
            pos = 1
            held = 0
            entry_perp = float(perp_c.loc[d])
            n_entries += 1
        elif exit_:
            cost = half_rt_cost
            pos = 0
            held = 0

        rows.append((d, r_fund, r_basis, cost, r_fund + r_basis - cost, pos))

    rdf = pd.DataFrame(rows, columns=["ts", "fund_pnl", "basis_pnl", "cost", "net_ret", "pos"]).set_index("ts")
    return dict(
        df=rdf,
        daily_ret=rdf["net_ret"],
        n_entries=n_entries,
        utilization=round(days_in_pos / max(1, len(rdf)), 4),
        total_fund_pnl=round(float(rdf["fund_pnl"].sum()), 4),
        total_basis_pnl=round(float(rdf["basis_pnl"].sum()), 4),
        total_cost=round(float(rdf["cost"].sum()), 4),
        worst_basis_widen=round(worst_basis_widen, 4),
        basis_widen_gt_1pct_days=len(basis_widen_days),
        worst_1d_up_spike=round(worst_intraday_spike, 4),
        worst_cum_rally_unrebal=round(worst_cum_perp_rally, 4),
        margin_warn_days_gt_30pct=margin_warn_days[:10],
        liq_threat_days_ge_85pct=liq_threat_days,
        stress_windows=stress_stats,
        raw_funding_ann_series=(f_daily * 365.0).loc[rdf.index],
    )


def evaluate_gate_d(
    label: str,
    daily_ret: pd.Series,
    stress_ok: bool,
    cap_ok_all: bool,
    corr_mr: float,
    extra: Dict[str, Any],
) -> Dict[str, Any]:
    dsr_v3 = deflated_sharpe(daily_ret, N_TRIALS_V3, periods=365)
    dsr_cum = deflated_sharpe(daily_ret, N_TRIALS_CUMULATIVE, periods=365)
    exp_lo, exp_hi = boot_daily_exp_ci(daily_ret, B=2000)
    mdd = max_drawdown(daily_ret)
    tot_ret = float((1.0 + daily_ret.fillna(0.0)).prod() - 1.0)
    cagr = float((1.0 + tot_ret) ** (365.0 / max(1, len(daily_ret))) - 1.0) if (1.0 + tot_ret) > 0 else -1.0
    reg = eval_regimes(daily_ret)
    neg_regimes = {k: v for k, v in reg["per_regime"].items() if v["total_ret"] <= 0}

    gd1 = bool(cagr >= 0.06 and not np.isnan(exp_lo) and exp_lo > 0.0)
    gd2 = bool(mdd >= -0.05)
    gd3_cum = bool(dsr_cum["sharpe_ann"] >= 2.0 and dsr_cum["dsr"] >= 0.95)
    gd3_v3 = bool(dsr_v3["sharpe_ann"] >= 2.0 and dsr_v3["dsr"] >= 0.95)
    gd4 = bool(reg["positive_regimes"] >= 4)
    gd5 = bool(stress_ok)
    gd6 = bool(cap_ok_all)

    pass_all_cum = bool(gd1 and gd2 and gd3_cum and gd4 and gd5 and gd6)
    pass_all_ex_cap = bool(gd1 and gd2 and gd3_cum and gd4 and gd5)

    return dict(
        strategy=label,
        total_return=round(tot_ret, 4),
        cagr=round(cagr, 4),
        sharpe_ann=dsr_cum["sharpe_ann"],
        dsr_v3_n8=dsr_v3,
        dsr_cum_n83=dsr_cum,
        daily_exp_mean=round(float(daily_ret.mean()), 6),
        daily_exp_ci95=[exp_lo, exp_hi],
        mdd=round(mdd, 4),
        regimes=reg,
        negative_regimes_disclosed=neg_regimes,
        corr_with_v1_mr=round(corr_mr, 4),
        gates_D=dict(
            GD1_cagr_ge_6pct_and_boot_lo_gt_0=gd1,
            GD2_mdd_le_5pct=gd2,
            GD3_sharpe_ge_2_and_dsr_ge_095_v3_n8=gd3_v3,
            GD3_sharpe_ge_2_and_dsr_ge_095_cum83=gd3_cum,
            GD4_at_least_4_of_5_regimes_pos=gd4,
            GD5_stress_no_liquidation=gd5,
            GD6_capacity_100u_ge_3x_min_notional=gd6,
        ),
        pass_all_gate_D=pass_all_cum,
        pass_gate_D_if_sufficient_capital=pass_all_ex_cap,
        extra=extra,
    )


# =============================================================================
# STRATEGY E: 12-Asset Time-Series Trend (L in {55, 110} x VT in {12%, 15%})
# =============================================================================
def _build_trend_signal_matrix(
    data_1h: Dict[str, pd.DataFrame],
    warm_1d: Dict[str, pd.DataFrame],
    lookback: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build strictly causal daily direction signal {-1, 0, +1}, daily return, and 30d vol across 12 coins."""
    sig_cols, ret_cols, vol_cols = {}, {}, {}
    for sym in TREND12_SYMS:
        d1 = data_1h[sym].set_index("ts").resample("1D", origin="epoch").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last"}
        ).dropna(subset=["close"]).reset_index()
        if sym in warm_1d and not warm_1d[sym].empty:
            d1 = pd.concat([warm_1d[sym][["ts", "open", "high", "low", "close"]], d1], ignore_index=True)
            d1 = d1.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)

        idx = pd.DatetimeIndex(d1["ts"])
        h, lo, c = d1["high"].values, d1["low"].values, d1["close"].values
        n = len(d1)
        sc = pd.Series(c)
        ema100 = sc.ewm(span=100, adjust=False).mean().values
        pc = np.roll(c, 1); pc[0] = c[0]
        tr = np.maximum(h - lo, np.maximum(np.abs(h - pc), np.abs(lo - pc)))
        atr14 = pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False).mean().values
        hi_n = pd.Series(h).rolling(lookback).max().shift(1).values
        lo_n = pd.Series(lo).rolling(lookback).min().shift(1).values

        # Causal EOD position state sig[i]: decided at bar i close -> held on bar i+1!
        sig = np.zeros(n, dtype=float)
        pos = 0
        trail_ext = 0.0
        for i in range(max(101, lookback + 1), n):
            if pos != 0:
                stop = (trail_ext - 3.0 * atr14[i - 1]) if pos == 1 else (trail_ext + 3.0 * atr14[i - 1])
                hit = (lo[i] <= stop) if pos == 1 else (h[i] >= stop)
                if hit:
                    pos = 0
                else:
                    trail_ext = max(trail_ext, float(h[i])) if pos == 1 else min(trail_ext, float(lo[i]))
            if pos == 0 and not np.isnan(hi_n[i]) and not np.isnan(ema100[i]):
                if c[i] > hi_n[i] and c[i] > ema100[i]:
                    pos = 1
                    trail_ext = float(h[i])
                elif c[i] < lo_n[i] and c[i] < ema100[i]:
                    pos = -1
                    trail_ext = float(lo[i])
            sig[i] = float(pos)

        r_s = pd.Series(c, index=idx).pct_change()
        sig_cols[sym] = pd.Series(sig, index=idx)
        ret_cols[sym] = r_s
        vol_cols[sym] = r_s.rolling(30).std()

    sig_df = pd.DataFrame(sig_cols).sort_index().fillna(0.0)
    ret_df = pd.DataFrame(ret_cols).reindex(sig_df.index).fillna(0.0)
    vol_df = pd.DataFrame(vol_cols).reindex(sig_df.index)
    return sig_df, ret_df, vol_df


def run_strategy_e(
    sig_df: pd.DataFrame,
    ret_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    fund_1d: pd.DataFrame,
    vol_target: float,
) -> Dict[str, Any]:
    """Inverse-vol weighted 12-asset portfolio, single-asset cap 20%, vol target {12%, 15%}, max leverage 2x,
    cost = turnover x 0.22% + exact real daily funding. Zero lookahead (w shifted by 1 day!).
    """
    f12 = fund_1d[TREND12_SYMS].reindex(sig_df.index).fillna(0.0)
    inv_v = (1.0 / vol_df.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Raw 1x inverse-vol weights with strict <= 20% single-asset cap
    w_raw = sig_df * inv_v
    gross_raw = w_raw.abs().sum(axis=1)
    w_1x = w_raw.div(gross_raw.replace(0.0, np.nan), axis=0).fillna(0.0)
    w_1x = w_1x.clip(-0.20, 0.20)

    # Strictly causal 1x portfolio return (shifted weights) to estimate rolling 30d portfolio vol
    w1x_held = w_1x.shift(1).fillna(0.0)
    r_1x_gross = (w1x_held * ret_df).sum(axis=1)
    t_1x = w1x_held.diff().abs().sum(axis=1).fillna(0.0)
    f_1x = (w1x_held * f12).sum(axis=1)
    r_1x_net = (r_1x_gross - t_1x * 0.0022 - f_1x)

    # Lagged portfolio volatility targeting (cap gross leverage <= 2.0x; single-asset weight capped <= 20%!)
    p_vol_ann = (r_1x_gross.rolling(30).std() * np.sqrt(365.0)).replace(0.0, np.nan)
    lev_series = (vol_target / p_vol_ann.clip(lower=0.05)).clip(upper=2.0).fillna(1.0)

    # Scale raw inverse-vol weights by lev_series, then enforce BOTH gross <= 2.0x AND |w_i| <= 0.20
    w_vt = w_1x.mul(lev_series, axis=0).clip(-0.20, 0.20)
    g_vt = w_vt.abs().sum(axis=1)
    over = g_vt > 2.0
    if over.any():
        w_vt.loc[over] = w_vt.loc[over].div(g_vt.loc[over], axis=0) * 2.0

    w_vt_held = w_vt.shift(1).fillna(0.0)
    gross_vt = (w_vt_held * ret_df).sum(axis=1)
    turn_vt = w_vt_held.diff().abs().sum(axis=1).fillna(0.0)
    fund_vt = (w_vt_held * f12).sum(axis=1)
    net_vt = (gross_vt - turn_vt * 0.0022 - fund_vt)

    mask = (net_vt.index >= EVAL_START) & (net_vt.index <= EVAL_END)
    net_vt = net_vt[mask]
    r_1x_net = r_1x_net[mask]

    wk = (1.0 + net_vt).resample("W-MON").prod() - 1.0
    wp, wn = wk[wk > 0], -wk[wk < 0]
    return dict(
        daily_ret=net_vt,
        daily_ret_1x=r_1x_net,
        avg_gross_lev=round(float(w_vt_held[mask].abs().sum(axis=1).mean()), 3),
        avg_daily_turnover=round(float(turn_vt[mask].mean()), 4),
        total_funding_impact=round(float((-fund_vt[mask]).sum()), 4),
        ref_weekly_wr=round(float((wk > 0).mean()), 4) if len(wk) else 0.0,
        ref_weekly_rr=round(float(wp.mean() / wn.mean()), 4) if (len(wp) and len(wn)) else 0.0,
    )


def evaluate_gate_e(
    name: str,
    daily_ret: pd.Series,
    daily_ret_1x: pd.Series,
    mr_daily: pd.Series,
    neighbor_sharpes: List[float],
    extra: Dict[str, Any],
) -> Dict[str, Any]:
    """Identical word-for-word to v2's 7 gates (zero relaxation!)."""
    dsr_v3 = deflated_sharpe(daily_ret, N_TRIALS_V3, periods=365)
    dsr_cum = deflated_sharpe(daily_ret, N_TRIALS_CUMULATIVE, periods=365)
    exp_lo, exp_hi = boot_daily_exp_ci(daily_ret, B=2000)
    mdd_1x = max_drawdown(daily_ret_1x)
    mdd_port = max_drawdown(daily_ret)
    reg = eval_regimes(daily_ret)

    aligned = pd.concat([daily_ret.rename("s"), mr_daily.rename("mr")], axis=1).dropna()
    corr_mr = float(aligned["s"].corr(aligned["mr"])) if (len(aligned) > 30 and aligned["s"].std() > 1e-12) else 0.0

    best_sh = dsr_cum["sharpe_ann"]
    min_nb = min(neighbor_sharpes) if neighbor_sharpes else 0.0
    g5 = bool(best_sh > 0 and neighbor_sharpes and all(ns >= 0.60 * best_sh for ns in neighbor_sharpes))

    g1_v3 = bool(best_sh >= 1.0 and dsr_v3["dsr"] >= 0.95)
    g1_cum = bool(best_sh >= 1.0 and dsr_cum["dsr"] >= 0.95)
    g2 = bool(not np.isnan(exp_lo) and exp_lo > 0.0)
    g3 = bool(mdd_1x >= -0.25)
    g4 = bool(reg["pass_regime_gate"])
    g6 = bool(corr_mr < 0.30)

    pass_v3 = bool(g1_v3 and g2 and g3 and g4 and g5 and g6)
    pass_cum = bool(g1_cum and g2 and g3 and g4 and g5 and g6)

    tot_ret = float((1.0 + daily_ret.fillna(0.0)).prod() - 1.0)
    cagr = float((1.0 + tot_ret) ** (365.0 / max(1, len(daily_ret))) - 1.0) if (1.0 + tot_ret) > 0 else -1.0

    return dict(
        strategy=name,
        total_return=round(tot_ret, 4),
        cagr=round(cagr, 4),
        sharpe_ann=best_sh,
        dsr_v3_n8=dsr_v3,
        dsr_cum_n83=dsr_cum,
        daily_exp_mean=round(float(daily_ret.mean()), 6),
        daily_exp_ci95=[exp_lo, exp_hi],
        mdd_1x=round(mdd_1x, 4),
        mdd_portfolio=round(mdd_port, 4),
        regimes=reg,
        neighbor_sharpes=[round(x, 4) for x in neighbor_sharpes],
        min_neighbor_ratio=round(min_nb / best_sh, 4) if best_sh > 1e-9 else 0.0,
        corr_with_v1_mr=round(corr_mr, 4),
        gates_E=dict(
            G1_sharpe_ge_1_and_dsr_ge_095_v3_n8=g1_v3,
            G1_sharpe_ge_1_and_dsr_ge_095_cum83=g1_cum,
            G2_boot_exp_ci95_lo_gt_0=g2,
            G3_mdd_1x_le_25pct=g3,
            G4_regimes_3of5_and_share_le_60pct=g4,
            G5_neighbor_sharpe_ge_60pct=g5,
            G6_corr_vs_mr_lt_030=g6,
        ),
        pass_all_gate_E_v3=pass_v3,
        pass_all_gate_E_cum83=pass_cum,
        extra=extra,
    )


def plot_v3_charts(
    series_map: Dict[str, pd.Series],
    d_best_sym_dfs: Dict[str, pd.DataFrame],
    funding_ann_map: Dict[str, pd.Series],
    grid_d: pd.DataFrame,
    grid_e: pd.DataFrame,
    corr_df: pd.DataFrame,
    reg_d: Dict[str, Any],
    reg_e: Dict[str, Any],
) -> List[Path]:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.unicode_minus"] = False
    saved: List[Path] = []

    colors = {
        "D_Funding_Arb": "#0891b2",
        "E_Multi12_Trend": "#7c3aed",
        "A_XS_Momentum": "#2563eb",
        "B_TS_Trend_2": "#16a34a",
        "V1_MeanReversion_4H": "#64748b",
    }

    # 1) Equity & Underwater Curves (D, E, A, B)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    for lbl in ("D_Funding_Arb", "E_Multi12_Trend", "A_XS_Momentum", "B_TS_Trend_2"):
        s = series_map[lbl]
        eq = (1.0 + s.fillna(0.0)).cumprod()
        dd = (eq / eq.cummax() - 1.0) * 100.0
        ax1.plot(eq.index, eq.values, label=f"{lbl} (Final={eq.iloc[-1]:.2f}x)", linewidth=1.9, color=colors[lbl])
        ax2.plot(dd.index, dd.values, label=f"{lbl} (MDD={dd.min():.1f}%)", linewidth=1.4, color=colors[lbl])
    ax1.axhline(1.0, color="#94a3b8", linestyle="--", linewidth=0.8)
    ax1.set_title("v3 2021-2026 Net Equity Curves: Funding Arb (D), 12-Asset Trend (E) vs A & B", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Cumulative Equity (1.0 = Start)")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(alpha=0.25)

    ax2.axhline(-5.0, color="#0891b2", linestyle=":", linewidth=1.1, label="Gate D Limit (-5%)")
    ax2.axhline(-25.0, color="#dc2626", linestyle="--", linewidth=1.0, label="Gate E Limit (-25%)")
    ax2.set_title("Underwater Drawdown Curves (%)", fontsize=11)
    ax2.set_ylabel("Drawdown (%)")
    ax2.legend(loc="lower left", fontsize=8.5)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    p1 = CHART_DIR / "equity_underwater_v3.png"
    fig.savefig(p1, dpi=140)
    plt.close(fig)
    saved.append(p1)

    # 2) Strategy D Basis PnL vs Funding PnL Decomposition + 6Y Funding Rate Distribution
    fig, (axb, axf) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    # Portfolio equal-weight cumulative decomposition
    f_cum = sum(df["fund_pnl"] for df in d_best_sym_dfs.values()) / len(d_best_sym_dfs)
    b_cum = sum(df["basis_pnl"] for df in d_best_sym_dfs.values()) / len(d_best_sym_dfs)
    c_cum = sum(-df["cost"] for df in d_best_sym_dfs.values()) / len(d_best_sym_dfs)
    n_cum = sum(df["net_ret"] for df in d_best_sym_dfs.values()) / len(d_best_sym_dfs)

    axb.plot(f_cum.index, f_cum.cumsum() * 100.0, label=f"Funding Income ({f_cum.sum()*100:+.1f}%)", color="#16a34a", linewidth=1.8)
    axb.plot(b_cum.index, b_cum.cumsum() * 100.0, label=f"Basis PnL ({b_cum.sum()*100:+.1f}%)", color="#ea580c", linewidth=1.5)
    axb.plot(c_cum.index, c_cum.cumsum() * 100.0, label=f"Fee+Slip Cost ({c_cum.sum()*100:+.1f}%)", color="#dc2626", linewidth=1.4, linestyle="--")
    axb.plot(n_cum.index, n_cum.cumsum() * 100.0, label=f"Net Cumulative ({n_cum.sum()*100:+.1f}%)", color="#0891b2", linewidth=2.1)
    axb.axhline(0.0, color="#94a3b8", linewidth=0.8)
    axb.set_title("Strategy D: Funding vs Basis vs Cost Decomposition\n(Equal-Weight BTC/ETH/SOL, % of 2N Capital)", fontweight="bold")
    axb.set_ylabel("Cumulative Simple Return (%)")
    axb.legend(loc="upper left", fontsize=8.5)
    axb.grid(alpha=0.25)

    for sym, col in (("BTCUSDT", "#f59e0b"), ("ETHUSDT", "#3b82f6"), ("SOLUSDT", "#8b5cf6")):
        s_ann = (funding_ann_map[sym] * 100.0).clip(-40, 80)
        axf.hist(s_ann.values, bins=60, alpha=0.45, density=True, label=f"{sym} (med={s_ann.median():.1f}%, mean={s_ann.mean():.1f}%)", color=col)
    axf.axvline(8.0, color="#16a34a", linestyle="--", linewidth=1.1, label="Entry E=8%")
    axf.axvline(12.0, color="#dc2626", linestyle=":", linewidth=1.1, label="Entry E=12%")
    axf.axvline(0.0, color="#334155", linewidth=0.9)
    axf.set_title("2021-2026 Daily Annualized Funding Rate Distribution\n(Clipped -40% to +80% for Visibility)", fontweight="bold")
    axf.set_xlabel("Annualized Funding Rate (%)")
    axf.set_ylabel("Density")
    axf.legend(fontsize=8)
    axf.grid(alpha=0.25)

    fig.tight_layout()
    p2 = CHART_DIR / "basis_and_funding_v3.png"
    fig.savefig(p2, dpi=140)
    plt.close(fig)
    saved.append(p2)

    # 3) Correlation Matrix (A/B/D/E/V1) + D/E 2x2 Parameter Heatmaps
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})
    imc = axes[0].imshow(corr_df.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    axes[0].set_xticks(range(len(corr_df.columns)))
    axes[0].set_xticklabels(corr_df.columns, rotation=25, ha="right", fontsize=8)
    axes[0].set_yticks(range(len(corr_df.index)))
    axes[0].set_yticklabels(corr_df.index, fontsize=8)
    axes[0].set_title("Daily Correlation Matrix (A/B/D/E/V1)", fontweight="bold")
    for i in range(len(corr_df.index)):
        for j in range(len(corr_df.columns)):
            axes[0].text(j, i, f"{corr_df.values[i, j]:.2f}", ha="center", va="center", color="black", fontsize=8.5, fontweight="bold")
    fig.colorbar(imc, ax=axes[0], fraction=0.046)

    piv_d = grid_d.pivot(index="E", columns="X", values="sharpe_ann")
    imd = axes[1].imshow(piv_d.values, cmap="RdYlGn", vmin=-0.5, vmax=3.0, aspect="auto")
    axes[1].set_xticks(range(len(piv_d.columns)))
    axes[1].set_xticklabels([f"X={int(c*100)}%" for c in piv_d.columns])
    axes[1].set_yticks(range(len(piv_d.index)))
    axes[1].set_yticklabels([f"E={int(r*100)}%" for r in piv_d.index])
    axes[1].set_title("Strategy D (3-Coin Port)\nNet Sharpe Heatmap", fontweight="bold")
    for ri in range(len(piv_d.index)):
        for ci in range(len(piv_d.columns)):
            v = piv_d.values[ri, ci]
            cagr_v = grid_d[(grid_d["E"] == piv_d.index[ri]) & (grid_d["X"] == piv_d.columns[ci])]["cagr"].iloc[0]
            axes[1].text(ci, ri, f"SR {v:.2f}\nCAGR {cagr_v*100:.1f}%", ha="center", va="center", color="black", fontweight="bold", fontsize=9)
    fig.colorbar(imd, ax=axes[1], fraction=0.046)

    piv_e = grid_e.pivot(index="lookback", columns="vol_target", values="sharpe_ann")
    ime = axes[2].imshow(piv_e.values, cmap="RdYlGn", vmin=-0.5, vmax=2.0, aspect="auto")
    axes[2].set_xticks(range(len(piv_e.columns)))
    axes[2].set_xticklabels([f"VT={int(c*100)}%" for c in piv_e.columns])
    axes[2].set_yticks(range(len(piv_e.index)))
    axes[2].set_yticklabels([f"L={int(r)}d" for r in piv_e.index])
    axes[2].set_title("Strategy E (12-Asset Trend)\nNet Sharpe Heatmap", fontweight="bold")
    for ri in range(len(piv_e.index)):
        for ci in range(len(piv_e.columns)):
            v = piv_e.values[ri, ci]
            mdd_v = grid_e[(grid_e["lookback"] == piv_e.index[ri]) & (grid_e["vol_target"] == piv_e.columns[ci])]["mdd_1x"].iloc[0]
            axes[2].text(ci, ri, f"SR {v:.2f}\n1xMDD {mdd_v*100:.0f}%", ha="center", va="center", color="black", fontweight="bold", fontsize=9)
    fig.colorbar(ime, ax=axes[2], fraction=0.046)

    fig.tight_layout()
    p3 = CHART_DIR / "corr_and_regimes_v3.png"
    fig.savefig(p3, dpi=140)
    plt.close(fig)
    saved.append(p3)

    for p in saved:
        try:
            shutil.copy2(p, ARTIFACT_DIR / p.name)
        except Exception:
            pass
    return saved


def build_negative_results_sft_dataset(report_v3: Dict[str, Any]) -> Path:
    """Produce a structured ChatML negative-results dataset across all 83 v1+v2+v3 trials for local Qwen/LoRA training."""
    sys_msg = (
        "你是嚴格實證導向的量化研究與風控 AI。絕不誇大勝率、絕不忽略手續費/滑價/資金費率與多重檢定偏差（DSR），"
        "凡未經 6 年抗倖存者樣本外檢驗的策略皆須指出真實數學風險與實盤容量限制。"
    )
    samples: List[Dict[str, Any]] = []

    def _add(tag: str, user_q: str, assistant_a: str) -> None:
        samples.append({
            "type": "negative_research_lesson",
            "tag": tag,
            "n_trials_cumulative": N_TRIALS_CUMULATIVE,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_q},
                {"role": "assistant", "content": assistant_a},
            ],
        })

    # Load v1 & v2 reports cleanly
    g1 = json.loads((META_DIR / "gate_report.json").read_text(encoding="utf-8")) if (META_DIR / "gate_report.json").exists() else {}
    g2 = json.loads((META_DIR / "gate_report_v2.json").read_text(encoding="utf-8")) if (META_DIR / "gate_report_v2.json").exists() else {}

    _add(
        "v1_impossible_80wr_rr2",
        "我想要在幣安 USDT-M 永續合約上同時做到勝率 >= 80% 且盈虧比 >= 2.0，用 LightGBM Meta-Labeling 過濾 1H/4H 技術訊號可行嗎？",
        "不可行。在 2021~2026 完整 6 年、30 檔 2021 年前上架抗倖存者幣池、36,763 筆嚴格無前視訊號、次根開盤進場並扣除 0.17% 來回費滑＋0.05% 停損滑價＋真實資金費率後，全部 56 組 (SL, TP) 掃描結果為 0/56 通過，最高 OOS 勝率僅 45.8%。同時要求 WR>=80% 與 RR>=2.0 等同要求長期 PF>=8.0，在公開 OHLCV 技術指標中數學上不可達。",
    )
    _add(
        "v1_meta_labeling_no_gain",
        "用 21 個技術面與資金費率特徵訓練 LightGBM + Isotonic 校準來過濾 1H/4H 幣圈進場訊號，能把負期望策略變成正期望嗎？",
        "不能。6 年 Purged Walk-Forward（6M訓/1M測，Embargo>=24根）實測顯示四組方向全為「模型無增益」：1H 做多由 -0.287% 惡化至 -0.554%（Lift 95% CI [-0.420%, -0.114%]）；1H 做空 -0.156%→-0.185%；4H 做多 -0.382%→-0.653%；4H 做空 -0.202%→-0.266%。Meta-Labeling 無法把缺乏結構性 Alpha 的負期望基線點石成金。",
    )
    _add(
        "v1_short_window_illusion",
        "為什麼近 41 天或 167 天的 1H/4H 回測可以跑出 80%~90% 勝率，拉長到 6 年卻變負報酬？",
        "這是兩個典型量化陷阱：(1) 寬停損（2.0~2.6x ATR）配極小第一停利（0.85~0.95x ATR）是用 0.35~0.45 的低盈虧比換出高勝率假象，一旦遇到趨勢反轉單筆大虧即抹平多次小勝；(2) 短視窗只涵蓋單一市場結構（如偏空震盪期）與今日倖存熱門幣，跨牛熊與弱勢幣後會被 0.17%~0.22% 吃單成本磨損殆盡。",
    )

    # Strategy A, B, C lessons from v2
    sa = g2.get("strategies", {}).get("A_XS_Momentum", {})
    sb = g2.get("strategies", {}).get("B_TS_Trend", {})
    sc = g2.get("strategies", {}).get("C_Funding_Contrarian", {})
    _add(
        "v2_strategy_a_xs_momentum",
        "在幣圈 30 檔主流合約做每週一再平衡的市場中性橫截面動能（多前N、空後N，波動率倒數加權），6 年實測值得上線嗎？",
        f"不值得上線。9 組參數中有 7 組為負夏普，最佳組合 (56/112, n=4) 6 年年化淨夏普僅 {sa.get('sharpe_ann')}、DSR(N=15)={sa.get('dsr_v2_n15',{}).get('dsr')}、DSR(N=75)={sa.get('dsr_cum_n75',{}).get('dsr')}、1x 最大回撤 {sa.get('mdd_1x')}，且鄰居夏普直接翻負（-0.28）。每週 60% 換手乘以 0.22% 成本每年直接侵蝕約 6.8% 報酬。",
    )
    _add(
        "v2_strategy_b_ts_trend",
        "在 BTC 與 ETH 日線做 20/40/55 日突破＋EMA100＋3xATR 吊燈停損＋15% 波動率目標，能通過 DSR 與夏普 >= 1.0 閘門嗎？",
        f"未通過。雖然 L=55d 在 5 個 Regime 中有 4 個正報酬、鄰近參數穩健且與均值回歸低相關 (+0.17)，但 6 年淨夏普僅 {sb.get('sharpe_ann')}、DSR(N=75)={sb.get('dsr_cum_n75',{}).get('dsr')}、日淨期望 95% 下界為負，且 1x 未降槓桿最大回撤達 {sb.get('mdd_1x')}（超過 25% 上限）。",
    )
    _add(
        "v2_strategy_c_funding_contrarian",
        "資金費率 30 日滾動 Z-Score >= 1.5/2.0/2.5 時直接做方向性反向交易（持有 24H、1.5xATR 停損）可行嗎？",
        f"嚴重虧損，絕對不可行。3 組參數全數負報酬：最佳 z=1.5 6 年累積報酬 {sc.get('total_return')}、夏普 {sc.get('sharpe_ann')}、最大回撤 {sc.get('mdd_1x')}。極端資金費率通常出現在強單邊行情中段，方向性逆勢接飛刀配 1.5xATR 緊停損會被連續掃損，且 24H 資費收入遠不足以覆蓋 0.17%~0.22% 吃單成本。",
    )

    # Strategy D & E lessons from v3
    sd = report_v3.get("strategies", {}).get("D_Funding_Arb_Portfolio", {})
    se = report_v3.get("strategies", {}).get("E_Multi12_Trend", {})
    _add(
        "v3_strategy_d_funding_arb",
        "以 100 USDT 小資金在幣安做 BTC/ETH/SOL 現貨多＋永續 1x 空的 Delta-Neutral 資金費率套利，能通過市場中性閘門並穩定獲利嗎？",
        f"實證顯示小資金與閘門條件均受限：3 幣等權組合最佳組 6 年淨年化 {sd.get('cagr')}、淨夏普 {sd.get('sharpe_ann')}、DSR(N=83)={sd.get('dsr_cum_n83',{}).get('dsr')}、含基差最大回撤 {sd.get('mdd')}；更關鍵的是幣安真實最小下單額（BTC 永續 50U、ETH 20U、SOL 5U）使 100U 拆兩腿（每腿 16.7U~50U）根本無法滿足 BTC/ETH 3 倍最小名目容量要求，且 100U 年淨收益扣除交易費與美元無風險利率（~4%）後幾乎無實質經濟效益。",
    )
    _add(
        "v3_strategy_e_multi12_trend",
        "把時間序列突破趨勢從 BTC/ETH 2 檔擴展到 12 檔 2021 前上架主流幣（波動率倒數加權、單檔上限 20%、12%/15% 波動目標），能否把淨夏普拉過 1.0 並通過 DSR>=0.95？",
        f"實測結果為：最佳組合 ({se.get('strategy')}) 6 年淨報酬 {se.get('total_return')}、CAGR {se.get('cagr')}、年化淨夏普 {se.get('sharpe_ann')}、DSR(N=83)={se.get('dsr_cum_n83',{}).get('dsr')}、1x 最大回撤 {se.get('mdd_1x')}、是否通過全 7 道閘門：{se.get('pass_all_gate_E_cum83')}。山寨幣彼此高度同漲同跌（高 Beta 相關），且 0.22% 換手成本與假突破磨損仍顯著拉低淨夏普。",
    )
    _add(
        "v3_micro_capital_reality",
        "只有 59~100 USDT 本金，靠自動化量化合約策略短期滾到 1,000 USDT 現實嗎？",
        "在數學與交易微結構上極不現實。100 USDT 做到 1,000 USDT 是 +900%（10 倍報酬）；在嚴守單筆 1% 風險、低槓桿 2~3x、扣除 0.17%~0.22% 費滑與幣安最小名目門檻下，即使年化 15%~20% 的頂級機構策略一年也僅賺 15~20 USDT（約台幣 500~650 元）。小資金只適合用於系統除錯、流程驗證與紀律訓練，不應以高槓桿或過擬合策略博取暴利。",
    )

    out_p = META_DIR / "negative_results_sft.jsonl"
    with out_p.open("w", encoding="utf-8") as fh:
        for rec in samples:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out_p


def main() -> None:
    t0 = time.time()
    print("[v3] Loading 6Y Parquet + Spot/MarkPrice/ExchangeLimits...", flush=True)
    data_1h, fund_raw, close_1d, qvol_1d, fund_1d = load_archive()
    spot_1d, mark_1d, warm_1d, limits = load_v3_extra(data_1h)
    warm_be = fetch_btc_eth_2020_warmup()

    # Load v1 MR, v2 A, v2 B daily series for full A/B/D/E/V1 correlation matrix
    mr_daily = build_v1_mr_daily_benchmark(data_1h, fund_raw)
    a_daily = run_strategy_a(close_1d, qvol_1d, fund_1d, lb=(56, 112), n=4)["daily_ret"]
    b_daily = run_strategy_b(data_1h, fund_1d, warm_be, lookback=55)["daily_ret"]

    # ---------------- STRATEGY D (4 Trials: E in {8%, 12%} x X in {2%, 4%}) ----------------
    print("[v3] Running Strategy D: Delta-Neutral Funding Rate Carry (4 trials x BTC/ETH/SOL)...", flush=True)
    d_grid_params = [(0.08, 0.02), (0.08, 0.04), (0.12, 0.02), (0.12, 0.04)]
    d_rows = []
    d_detail_store: Dict[Tuple[float, float], Dict[str, Any]] = {}

    # Real 100U capacity check against live Binance Spot & Futures MIN_NOTIONAL
    per_leg_3coin = 100.0 / 2.0 / len(ARB_SYMS)   # 16.67 USDT per leg
    per_leg_1coin = 100.0 / 2.0                   # 50.00 USDT per leg
    cap_report = {}
    for sym in ARB_SYMS:
        min_n = float(limits[sym]["effective_min_notional_usdt"])
        cap_report[sym] = {
            "futures_min_notional": limits[sym]["futures_min_notional_usdt"],
            "spot_min_notional": limits[sym]["spot_min_notional_usdt"],
            "required_3x_min_notional": min_n * 3.0,
            "100u_3coin_notional_per_leg": round(per_leg_3coin, 2),
            "100u_3coin_pass": bool(per_leg_3coin >= min_n * 3.0),
            "100u_1coin_notional_per_leg": round(per_leg_1coin, 2),
            "100u_1coin_pass": bool(per_leg_1coin >= min_n * 3.0),
            "min_capital_needed_for_1coin_usdt": round(min_n * 3.0 * 2.0, 2),
            "min_capital_needed_for_3coin_equal_usdt": round(min_n * 3.0 * 2.0 * 3.0, 2),
        }
    cap_ok_3coin = all(cap_report[s]["100u_3coin_pass"] for s in ARB_SYMS)

    for E, X in d_grid_params:
        per_sym = {}
        for sym in ARB_SYMS:
            per_sym[sym] = run_funding_arb_single(spot_1d[sym], mark_1d[sym], fund_raw[sym], E=E, X=X)
        port_daily = pd.concat([per_sym[s]["daily_ret"] for s in ARB_SYMS], axis=1).mean(axis=1).dropna()
        dsr_c = deflated_sharpe(port_daily, N_TRIALS_CUMULATIVE)
        dsr_3 = deflated_sharpe(port_daily, N_TRIALS_V3)
        tot = float((1.0 + port_daily).prod() - 1.0)
        cagr = float((1.0 + tot) ** (365.0 / max(1, len(port_daily))) - 1.0) if (1.0 + tot) > 0 else -1.0
        d_rows.append(dict(
            E=E, X=X, sharpe_ann=dsr_c["sharpe_ann"], dsr_v3=dsr_3["dsr"], dsr_cum83=dsr_c["dsr"],
            total_ret=round(tot, 4), cagr=round(cagr, 4), mdd=round(max_drawdown(port_daily), 4),
        ))
        d_detail_store[(E, X)] = {"port_daily": port_daily, "per_sym": per_sym}

    df_d = pd.DataFrame(d_rows)
    best_d_row = df_d.sort_values("sharpe_ann", ascending=False).iloc[0]
    best_EX = (float(best_d_row["E"]), float(best_d_row["X"]))
    d_best_bundle = d_detail_store[best_EX]
    d_port_daily = d_best_bundle["port_daily"]
    d_per_sym = d_best_bundle["per_sym"]

    # Evaluate Gate D on 3-coin equal-weight portfolio AND each individual coin!
    al_d = pd.concat([d_port_daily.rename("d"), mr_daily.rename("mr")], axis=1).dropna()
    corr_d_mr = float(al_d["d"].corr(al_d["mr"])) if len(al_d) > 30 else 0.0
    stress_ok_port = all(len(d_per_sym[s]["liq_threat_days_ge_85pct"]) == 0 for s in ARB_SYMS)

    per_sym_evals = {}
    for sym in ARB_SYMS:
        ps = d_per_sym[sym]
        al_s = pd.concat([ps["daily_ret"].rename("s"), mr_daily.rename("mr")], axis=1).dropna()
        c_s = float(al_s["s"].corr(al_s["mr"])) if len(al_s) > 30 else 0.0
        per_sym_evals[sym] = evaluate_gate_d(
            f"D_Funding_Arb_{sym}(E={int(best_EX[0]*100)}%,X={int(best_EX[1]*100)}%)",
            ps["daily_ret"],
            stress_ok=bool(len(ps["liq_threat_days_ge_85pct"]) == 0),
            cap_ok_all=bool(cap_report[sym]["100u_1coin_pass"]),
            corr_mr=c_s,
            extra={
                "n_entries": ps["n_entries"],
                "utilization": ps["utilization"],
                "total_fund_pnl": ps["total_fund_pnl"],
                "total_basis_pnl": ps["total_basis_pnl"],
                "total_cost": ps["total_cost"],
                "worst_basis_widen": ps["worst_basis_widen"],
                "basis_widen_gt_1pct_days": ps["basis_widen_gt_1pct_days"],
                "worst_1d_up_spike": ps["worst_1d_up_spike"],
                "worst_cum_rally_unrebal": ps["worst_cum_rally_unrebal"],
                "margin_warn_days_gt_30pct": ps["margin_warn_days_gt_30pct"],
                "stress_windows": ps["stress_windows"],
            },
        )

    eval_d_port = evaluate_gate_d(
        f"D_Funding_Arb_Portfolio(E={int(best_EX[0]*100)}%,X={int(best_EX[1]*100)}%)",
        d_port_daily,
        stress_ok=stress_ok_port,
        cap_ok_all=cap_ok_3coin,
        corr_mr=corr_d_mr,
        extra=dict(
            best_params={"E": best_EX[0], "X": best_EX[1]},
            opportunity_cost_note="Idle/margin USD opportunity cost (~4.0% US T-bill / Binance Earn) excluded from net return per spec, shown separately in 100U projection table.",
            capacity_100u=cap_report,
            all_4_trials=df_d.to_dict("records"),
        ),
    )

    # ---------------- STRATEGY E (4 Trials: L in {55, 110} x VT in {12%, 15%}) ----------------
    print("[v3] Running Strategy E: 12-Asset Time-Series Trend (4 trials)...", flush=True)
    e_lbs = [55, 110]  # Strictly B_best=55 and 2*B_best=110 (zero re-searching!)
    e_vts = [0.12, 0.15]
    sig_cache_e = {L: _build_trend_signal_matrix(data_1h, warm_1d, L) for L in e_lbs}

    e_rows = []
    e_results: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for il, L in enumerate(e_lbs):
        sig_df, ret_df, vol_df = sig_cache_e[L]
        for iv, vt in enumerate(e_vts):
            res = run_strategy_e(sig_df, ret_df, vol_df, fund_1d, vol_target=vt)
            dsr_c = deflated_sharpe(res["daily_ret"], N_TRIALS_CUMULATIVE)
            dsr_3 = deflated_sharpe(res["daily_ret"], N_TRIALS_V3)
            tot = float((1.0 + res["daily_ret"]).prod() - 1.0)
            cagr = float((1.0 + tot) ** (365.0 / max(1, len(res["daily_ret"]))) - 1.0) if (1.0 + tot) > 0 else -1.0
            e_results[(il, iv)] = res
            e_rows.append(dict(
                il=il, iv=iv, lookback=L, vol_target=vt,
                sharpe_ann=dsr_c["sharpe_ann"], dsr_v3=dsr_3["dsr"], dsr_cum83=dsr_c["dsr"],
                total_ret=round(tot, 4), cagr=round(cagr, 4),
                mdd_1x=round(max_drawdown(res["daily_ret_1x"]), 4),
                mdd_vt=round(max_drawdown(res["daily_ret"]), 4),
                avg_gross_lev=res["avg_gross_lev"],
                ref_weekly_wr=res["ref_weekly_wr"], ref_weekly_rr=res["ref_weekly_rr"],
            ))

    df_e = pd.DataFrame(e_rows)
    best_e_row = df_e.sort_values("sharpe_ann", ascending=False).iloc[0]
    bil, biv = int(best_e_row["il"]), int(best_e_row["iv"])
    nb_e = [
        float(df_e[(df_e["il"] == r) & (df_e["iv"] == c)]["sharpe_ann"].iloc[0])
        for r, c in ((bil - 1, biv), (bil + 1, biv), (bil, biv - 1), (bil, biv + 1))
        if 0 <= r < len(e_lbs) and 0 <= c < len(e_vts)
    ]
    res_e_best = e_results[(bil, biv)]
    eval_e = evaluate_gate_e(
        f"E_Multi12_Trend(L={int(best_e_row['lookback'])}d,VT={int(best_e_row['vol_target']*100)}%)",
        res_e_best["daily_ret"], res_e_best["daily_ret_1x"], mr_daily, nb_e,
        extra=dict(
            best_params={"lookback": int(best_e_row["lookback"]), "vol_target": float(best_e_row["vol_target"])},
            universe=TREND12_SYMS,
            avg_gross_lev=res_e_best["avg_gross_lev"],
            avg_daily_turnover=res_e_best["avg_daily_turnover"],
            total_funding_impact=res_e_best["total_funding_impact"],
            ref_weekly_wr=res_e_best["ref_weekly_wr"],
            ref_weekly_rr=res_e_best["ref_weekly_rr"],
            all_4_trials=df_e.drop(columns=["il", "iv"]).to_dict("records"),
        ),
    )

    # ---------------- CORRELATION MATRIX, MONTHLY TABLE, CHARTS ----------------
    series_map = {
        "D_Funding_Arb": d_port_daily,
        "E_Multi12_Trend": res_e_best["daily_ret"],
        "A_XS_Momentum": a_daily,
        "B_TS_Trend_2": b_daily,
        "V1_MeanReversion_4H": mr_daily,
    }
    daily_df = pd.DataFrame(series_map).fillna(0.0)
    corr_df = daily_df.corr().round(4)
    corr_df.to_csv(META_DIR / "correlation_matrix_v3.csv")

    monthly_df = daily_df.resample("ME").apply(lambda x: (1.0 + x).prod() - 1.0)
    monthly_df.index = monthly_df.index.strftime("%Y-%m")
    monthly_df.round(4).to_csv(META_DIR / "monthly_returns_v3.csv")

    charts = plot_v3_charts(
        series_map,
        {s: d_per_sym[s]["df"] for s in ARB_SYMS},
        {s: d_per_sym[s]["raw_funding_ann_series"] for s in ARB_SYMS},
        df_d,
        df_e.drop(columns=["il", "iv"]),
        corr_df,
        eval_d_port["regimes"],
        eval_e["regimes"],
    )

    # ---------------- 100U REALISTIC EARNINGS PROJECTION TABLE ----------------
    # Compare 100U actual achievable net annual earnings (USD & TWD @ 32.5) vs 4% USD risk-free baseline
    sol_d = per_sym_evals["SOLUSDT"]
    proj_100u = [
        {
            "option": "美元/USDT 無風險理財（基準 4.0% 年化）",
            "feasible_at_100u": True,
            "cagr_pct": 4.0,
            "annual_net_usdt": 4.0,
            "monthly_net_usdt": 0.33,
            "annual_net_twd_at_32_5": 130,
            "mdd_pct": 0.0,
            "note": "零交易費、零基差/強平風險、免維運",
        },
        {
            "option": f"策略 D（3幣等權 BTC/ETH/SOL，E={int(best_EX[0]*100)}%/X={int(best_EX[1]*100)}%）",
            "feasible_at_100u": cap_ok_3coin,
            "cagr_pct": round(eval_d_port["cagr"] * 100.0, 2),
            "annual_net_usdt": round(100.0 * eval_d_port["cagr"], 2),
            "monthly_net_usdt": round(100.0 * eval_d_port["cagr"] / 12.0, 2),
            "annual_net_twd_at_32_5": round(100.0 * eval_d_port["cagr"] * 32.5),
            "mdd_pct": round(eval_d_port["mdd"] * 100.0, 2),
            "note": "100U不可執行：BTC永續最小名目50U(需300U單幣/900U三幣)、ETH最小20U(需120U單幣)",
        },
        {
            "option": f"策略 D（單幣 SOLUSDT，100U 可行：每腿 50U >= 15U）",
            "feasible_at_100u": bool(cap_report["SOLUSDT"]["100u_1coin_pass"]),
            "cagr_pct": round(sol_d["cagr"] * 100.0, 2),
            "annual_net_usdt": round(100.0 * sol_d["cagr"], 2),
            "monthly_net_usdt": round(100.0 * sol_d["cagr"] / 12.0, 2),
            "annual_net_twd_at_32_5": round(100.0 * sol_d["cagr"] * 32.5),
            "mdd_pct": round(sol_d["mdd"] * 100.0, 2),
            "note": f"SOL 單幣在 100U 滿足3倍最小名目，但需人工監控急漲補保證金（最差未補單波上漲 {sol_d['extra']['worst_cum_rally_unrebal']*100:.1f}%）",
        },
        {
            "option": f"策略 E（12幣趨勢，{eval_e['strategy']}）",
            "feasible_at_100u": False,
            "cagr_pct": round(eval_e["cagr"] * 100.0, 2),
            "annual_net_usdt": round(100.0 * eval_e["cagr"], 2),
            "monthly_net_usdt": round(100.0 * eval_e["cagr"] / 12.0, 2),
            "annual_net_twd_at_32_5": round(100.0 * eval_e["cagr"] * 32.5),
            "mdd_pct": round(eval_e["mdd_portfolio"] * 100.0, 2),
            "note": "100U 無法分散買入 12 檔合約（單檔 10~20U 低於 BTC/ETH 最小名目）且未過閘門",
        },
    ]

    passed_d = [k for k, v in [("D_Portfolio", eval_d_port), *[(f"D_{s}", per_sym_evals[s]) for s in ARB_SYMS]] if v["pass_all_gate_D"]]
    passed_e = [eval_e["strategy"]] if eval_e["pass_all_gate_E_cum83"] else []

    if passed_d or passed_e:
        verdict = f"部分通過嚴格閘門（累積 N_trials=83）：{', '.join(passed_d + passed_e)}（進入影子模式驗證 >=100 筆）"
        concluded_no_alpha = False
    else:
        verdict = "無可上線 Alpha，研究結案（策略 D 與策略 E 均未通過各自嚴格閘門；維持實盤暫停，已自動產出負面結果資料集供本地模型訓練）"
        concluded_no_alpha = True

    report_v3 = {
        "status": "completed",
        "verdict": verdict,
        "live_deployment_allowed": bool(len(passed_d + passed_e) > 0),
        "passed_gate_D": passed_d,
        "passed_gate_E": passed_e,
        "multiple_testing": {
            "N_trials_v3": N_TRIALS_V3,
            "N_trials_v3_breakdown": {"D_funding_arb": 4, "E_multi_trend": 4},
            "N_trials_prior": {"v1_meta": 60, "v2_ABC": 15},
            "N_trials_cumulative": N_TRIALS_CUMULATIVE,
        },
        "strategies": {
            "D_Funding_Arb_Portfolio": eval_d_port,
            "D_Funding_Arb_Per_Symbol": per_sym_evals,
            "E_Multi12_Trend": eval_e,
        },
        "projection_100u_table": proj_100u,
        "correlation_matrix": corr_df.to_dict(),
        "charts": [str(p) for p in charts],
        "monthly_returns_csv": str(META_DIR / "monthly_returns_v3.csv"),
    }

    if concluded_no_alpha:
        neg_p = build_negative_results_sft_dataset(report_v3)
        report_v3["negative_results_dataset"] = str(neg_p)
        print(f"[v3] Generated negative_results_sft.jsonl -> {neg_p}", flush=True)

    (META_DIR / "gate_report_v3.json").write_text(
        json.dumps(report_v3, default=float, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[v3] DONE in {time.time() - t0:.1f}s | VERDICT: {verdict}", flush=True)
    print(f"  D_Port ({best_EX}): CAGR={eval_d_port['cagr']*100:+.2f}% SR={eval_d_port['sharpe_ann']:.2f} DSR(83)={eval_d_port['dsr_cum_n83']['dsr']:.4f} MDD={eval_d_port['mdd']*100:.2f}% Pass={eval_d_port['pass_all_gate_D']} (exCap={eval_d_port['pass_gate_D_if_sufficient_capital']})", flush=True)
    for s in ARB_SYMS:
        ev = per_sym_evals[s]
        print(f"    D_{s}: CAGR={ev['cagr']*100:+.2f}% SR={ev['sharpe_ann']:.2f} DSR(83)={ev['dsr_cum_n83']['dsr']:.4f} MDD={ev['mdd']*100:.2f}% Pass={ev['pass_all_gate_D']} (exCap={ev['pass_gate_D_if_sufficient_capital']})", flush=True)
    print(f"  E_Trend ({eval_e['strategy']}): CAGR={eval_e['cagr']*100:+.2f}% SR={eval_e['sharpe_ann']:.2f} DSR(83)={eval_e['dsr_cum_n83']['dsr']:.4f} 1xMDD={eval_e['mdd_1x']*100:.2f}% vtMDD={eval_e['mdd_portfolio']*100:.2f}% Pass(v3/cum83)={eval_e['pass_all_gate_E_v3']}/{eval_e['pass_all_gate_E_cum83']}", flush=True)


if __name__ == "__main__":
    main()
