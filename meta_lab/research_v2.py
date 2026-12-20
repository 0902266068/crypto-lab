"""v2 Institutional Alpha Research & Strict 7-Gate Verification (2021-01 ~ 2026-12).

Zero-leakage, anti-survivorship, real-cost + real-funding verification across 3 uncorrelated Alpha sleeves:
  - Strategy A: Cross-Sectional Momentum (Market-Neutral, 30 pre-2021 perps, weekly Monday 00:00 UTC, 9 trials)
  - Strategy B: Time-Series Trend (BTC + ETH 1D breakout + EMA100 + 3xATR Chandelier + 15% vol target, 3 trials)
  - Strategy C: Funding Rate Extreme Contrarian (30 pre-2021 perps, 90-bar funding Z + 80pct crowding + 24H hold + 1.5xATR SL, 3 trials)

Pre-registered multiple-testing trial counts:
  - N_trials_v2 = 15 (9 + 3 + 3)
  - N_trials_cumulative = 75 (60 v1 meta-labeling trials + 15 v2 trials)

Enforces ALL 7 strict gates with ZERO relaxation:
  1. Net Annualized Sharpe >= 1.0 AND Deflated Sharpe Ratio (DSR) >= 0.95
  2. Date-clustered Bootstrap (B=2000): Net daily expectancy 95% CI lower bound > 0
  3. Max Drawdown <= 25% (at 1x gross leverage)
  4. >= 3 of 5 regimes positive net return AND no single regime > 60% of total positive profit
  5. Parameter neighborhood robustness: ALL adjacent parameter combos Sharpe >= 60% of best Sharpe
  6. Daily return Pearson correlation with existing Mean-Reversion engine < 0.30
  7. Win Rate & Payoff Ratio (RR) reported for reference only (never gated)
"""
from __future__ import annotations

import io
import json
import shutil
import time
import warnings
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
META_DIR = Path(__file__).resolve().parent
PARQUET_DIR = ROOT / "data" / "meta_parquet"
KLINES_DIR = PARQUET_DIR / "klines_1h"
FUNDING_DIR = PARQUET_DIR / "funding"
CHART_DIR = META_DIR / "charts"
ARTIFACT_DIR = Path(r"C:\Users\小黎\.gemini\antigravity\brain\c6ca0106-bfca-40b8-94c5-9765954cdf97")

FEE_RT = 0.0017
SLIP = 0.0005
EVAL_START = pd.Timestamp("2021-01-01", tz="UTC")
EVAL_END = pd.Timestamp("2026-12-20", tz="UTC")
MIN_DAILY_QVOL = 5_000_000.0  # Point-in-time historical liquidity floor ($5M/day)

N_TRIALS_V2 = 15          # 9 (A) + 3 (B) + 3 (C)
N_TRIALS_CUMULATIVE = 75  # 60 (v1 meta sweep/baseline) + 15 (v2)

REGIMES: Dict[str, Tuple[str, str]] = {
    "bull_2021": ("2021-01-01", "2021-11-10"),
    "bear_2022": ("2021-11-10", "2023-01-01"),
    "range_2023_24": ("2023-01-01", "2024-10-01"),
    "bull_2024_25": ("2024-10-01", "2025-10-01"),
    "cycle_2025_26": ("2025-10-01", "2026-12-31"),
}


def deflated_sharpe(ret: pd.Series, n_trials: int, periods: int = 365) -> Dict[str, Any]:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio with full calculation breakdown."""
    r = np.asarray(ret.dropna(), dtype=float)
    T = int(len(r))
    if T < 30 or float(np.std(r, ddof=1)) <= 1e-12:
        return dict(T=T, sr_period=0.0, sharpe_ann=0.0, sr0_period=0.0, sr0_ann=0.0, g3=0.0, g4=3.0, z=0.0, dsr=0.0, n_trials=n_trials)
    sr = float(np.mean(r) / np.std(r, ddof=1))
    g3 = float(skew(r, bias=False))
    g4 = float(kurtosis(r, fisher=False, bias=False))  # non-excess kurtosis (normal = 3)
    emc = 0.5772156649
    nt = max(2, int(n_trials))
    sr0 = float(np.sqrt(1.0 / T) * ((1.0 - emc) * norm.ppf(1.0 - 1.0 / nt) + emc * norm.ppf(1.0 - 1.0 / (nt * np.e))))
    var_sr = max(1e-12, 1.0 - g3 * sr + ((g4 - 1.0) / 4.0) * (sr ** 2))
    z = float((sr - sr0) * np.sqrt(T - 1) / np.sqrt(var_sr))
    dsr = float(norm.cdf(z))
    return dict(
        T=T,
        n_trials=nt,
        sr_period=round(sr, 6),
        sharpe_ann=round(sr * float(np.sqrt(periods)), 4),
        sr0_period=round(sr0, 6),
        sr0_ann=round(sr0 * float(np.sqrt(periods)), 4),
        g3=round(g3, 4),
        g4=round(g4, 4),
        z=round(z, 4),
        dsr=round(dsr, 6),
    )


def boot_daily_exp_ci(ret: pd.Series, B: int = 2000, seed: int = 42) -> Tuple[float, float]:
    """Date-clustered bootstrap 95% CI on daily net return stream."""
    r = np.asarray(ret.dropna(), dtype=float)
    n = len(r)
    if n < 30:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    means = r[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (round(float(lo), 6), round(float(hi), 6))


def max_drawdown(ret: pd.Series) -> float:
    r = ret.fillna(0.0)
    eq = (1.0 + r).cumprod()
    peak = eq.cummax()
    dd = eq / peak - 1.0
    return float(dd.min()) if len(dd) else 0.0


def eval_regimes(ret: pd.Series) -> Dict[str, Any]:
    """Check 5 regimes: count positive regimes & verify no single regime > 60% of total positive profit."""
    out: Dict[str, Any] = {}
    pos_cnt = 0
    pos_sums: Dict[str, float] = {}
    for name, (a, b) in REGIMES.items():
        ta, tb = pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")
        sub = ret[(ret.index >= ta) & (ret.index < tb)].dropna()
        if len(sub) < 10:
            out[name] = dict(days=len(sub), total_ret=0.0, sharpe_ann=0.0, mdd=0.0)
            continue
        tot = float((1.0 + sub).prod() - 1.0)
        simple_sum = float(sub.sum())
        sd = float(sub.std(ddof=1))
        sh = float(sub.mean() / sd * np.sqrt(365)) if sd > 1e-12 else 0.0
        out[name] = dict(
            days=int(len(sub)),
            total_ret=round(tot, 4),
            sum_ret=round(simple_sum, 4),
            sharpe_ann=round(sh, 3),
            mdd=round(max_drawdown(sub), 4),
        )
        if tot > 0:
            pos_cnt += 1
            pos_sums[name] = max(0.0, simple_sum)
    tot_pos = sum(pos_sums.values())
    max_share = (max(pos_sums.values()) / tot_pos) if (tot_pos > 1e-9 and pos_sums) else 1.0
    return dict(
        per_regime=out,
        positive_regimes=pos_cnt,
        max_single_regime_profit_share=round(float(max_share), 4),
        pass_regime_gate=bool(pos_cnt >= 3 and max_share <= 0.60),
    )


def fetch_btc_eth_2020_warmup() -> Dict[str, pd.DataFrame]:
    """Download 2020-08 ~ 2020-11 daily warmup for BTC & ETH from Binance Vision so EMA100 & 55d are warm on 2021-01-01."""
    warm: Dict[str, pd.DataFrame] = {}
    months = ["2020-08", "2020-09", "2020-10", "2020-11"]
    with httpx.Client(timeout=15.0) as client:
        for sym in ("BTCUSDT", "ETHUSDT"):
            rows = []
            for ym in months:
                u = f"https://data.binance.vision/data/futures/um/monthly/klines/{sym}/1d/{sym}-1d-{ym}.zip"
                try:
                    r = client.get(u)
                    if r.status_code == 200:
                        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                            raw = zf.read(zf.namelist()[0]).decode("utf-8", errors="ignore")
                        for ln in raw.splitlines():
                            p = ln.split(",")
                            if p and p[0].strip().isdigit():
                                rows.append(p[:12])
                except Exception:
                    pass
            if rows:
                df = pd.DataFrame(rows, columns=[
                    "open_time", "open", "high", "low", "close", "volume",
                    "close_time", "quote_vol", "trades", "tbv", "tbqv", "ig"
                ])
                df["ts"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
                for c in ("open", "high", "low", "close", "volume", "quote_vol"):
                    df[c] = df[c].astype(float)
                warm[sym] = df[["ts", "open", "high", "low", "close", "volume", "quote_vol"]].sort_values("ts")
    return warm


def load_archive() -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load 30-coin 1H Parquet + real funding + build exact UTC 1D close/funding/qvol matrices."""
    data_1h: Dict[str, pd.DataFrame] = {}
    fund_raw: Dict[str, pd.DataFrame] = {}
    close_cols: Dict[str, pd.Series] = {}
    qvol_cols: Dict[str, pd.Series] = {}
    fund_cols: Dict[str, pd.Series] = {}

    for p in sorted(KLINES_DIR.glob("*.parquet")):
        sym = p.stem
        df = pd.read_parquet(p)
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        df = df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
        data_1h[sym] = df

        d1 = df.set_index("ts").resample("1D", origin="epoch").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "quote_vol": "sum"}
        ).dropna(subset=["close"])
        close_cols[sym] = d1["close"]
        qvol_cols[sym] = d1["quote_vol"]

        fp = FUNDING_DIR / f"{sym}.parquet"
        if fp.exists():
            fdf = pd.read_parquet(fp)
            fdf["ts"] = pd.to_datetime(fdf["ts"], utc=True)
            fdf = fdf.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
            fund_raw[sym] = fdf
            f1 = fdf.set_index("ts")["fundingRate"].resample("1D", origin="epoch").sum()
            fund_cols[sym] = f1
        else:
            fund_raw[sym] = pd.DataFrame(columns=["ts", "fundingTime", "fundingRate"])
            fund_cols[sym] = pd.Series(dtype=float)

    close_1d = pd.DataFrame(close_cols).sort_index()
    qvol_1d = pd.DataFrame(qvol_cols).reindex(close_1d.index).fillna(0.0)
    fund_1d = pd.DataFrame(fund_cols).reindex(close_1d.index).fillna(0.0)
    return data_1h, fund_raw, close_1d, qvol_1d, fund_1d


# =============================================================================
# STRATEGY A: Cross-Sectional Momentum (Market Neutral, Weekly Monday 00:00 UTC)
# =============================================================================
def run_strategy_a(
    close_1d: pd.DataFrame,
    qvol_1d: pd.DataFrame,
    fund_1d: pd.DataFrame,
    lb: Tuple[int, int],
    n: int,
) -> Dict[str, Any]:
    ret = close_1d.pct_change()
    # Skip most recent 1 day (shift(1)) to avoid 1-day short-term reversal!
    score = 0.5 * close_1d.shift(1).pct_change(lb[0]) + 0.5 * close_1d.shift(1).pct_change(lb[1])
    vol = ret.rolling(30).std()
    liq = qvol_1d.rolling(7).mean()  # Point-in-time historical 7-day avg daily volume

    # Set complete target weight rows ONLY on Mondays, then forward-fill cleanly (no stale weight carry!)
    w = pd.DataFrame(np.nan, index=close_1d.index, columns=close_1d.columns)
    for d in close_1d.index[close_1d.index.dayofweek == 0]:
        s = score.loc[d].dropna()
        v = vol.loc[d].reindex(s.index)
        lq = liq.loc[d].reindex(s.index)
        valid = s.index[(v > 1e-6) & (lq >= MIN_DAILY_QVOL) & v.notna()]
        s = s.loc[valid]
        w.loc[d, :] = 0.0
        if len(s) < 2 * n:
            continue
        L = s.nlargest(n).index
        S = s.nsmallest(n).index
        wl = 1.0 / vol.loc[d, L]
        wl = 0.5 * wl / wl.sum()
        ws = 1.0 / vol.loc[d, S]
        ws = -0.5 * ws / ws.sum()
        w.loc[d, L] = wl
        w.loc[d, S] = ws

    w = w.ffill().fillna(0.0)
    w = w.shift(1).fillna(0.0)  # Hold starting next day (strictly zero lookahead!)

    gross = (w * ret.fillna(0.0)).sum(axis=1)
    turn = w.diff().abs().sum(axis=1).fillna(0.0)
    cost = turn * (FEE_RT + SLIP)
    fcost = (w * fund_1d.fillna(0.0)).sum(axis=1)
    net = (gross - cost - fcost)
    net = net[(net.index >= EVAL_START) & (net.index <= EVAL_END)]
    # Start only after strategy actually activates (avoid leading flat warmup days inflating/distorting)
    active_days = w.abs().sum(axis=1) > 0.01
    first_active = active_days[(active_days) & (active_days.index >= EVAL_START)].index.min()
    if pd.notna(first_active):
        net = net[net.index >= first_active]

    # Reference weekly win rate & RR (reported only, never gated)
    wk_ret = (1.0 + net).resample("W-MON").prod() - 1.0
    w_pos, w_neg = wk_ret[wk_ret > 0], -wk_ret[wk_ret < 0]
    wr_wk = float((wk_ret > 0).mean()) if len(wk_ret) else 0.0
    rr_wk = float(w_pos.mean() / w_neg.mean()) if (len(w_pos) and len(w_neg)) else 0.0

    return dict(
        daily_ret=net,
        daily_ret_1x=net,  # Already 1.0x gross (0.5 long + 0.5 short)
        avg_weekly_turnover=round(float(turn.reindex(net.index).sum() / max(1.0, len(net) / 7.0)), 4),
        total_funding_impact=round(float((-fcost.reindex(net.index)).sum()), 4),
        ref_weekly_wr=round(wr_wk, 4),
        ref_weekly_rr=round(rr_wk, 4),
        n_active_days=int(len(net)),
    )


# =============================================================================
# STRATEGY B: Time-Series Trend (BTC & ETH, 1D Breakout + EMA100 + 3xATR Chandelier)
# =============================================================================
def _ts_trend_single(df_1d: pd.DataFrame, fund_1d_s: pd.Series, lookback: int) -> Tuple[pd.Series, pd.Series, List[float]]:
    d = df_1d.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    idx = pd.DatetimeIndex(d["ts"])
    o = d["open"].values
    h = d["high"].values
    lo = d["low"].values
    c = d["close"].values
    n = len(d)

    sc = pd.Series(c)
    ema100 = sc.ewm(span=100, adjust=False).mean().values
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum(h - lo, np.maximum(np.abs(h - pc), np.abs(lo - pc)))
    atr14 = pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False).mean().values
    hi_n = pd.Series(h).rolling(lookback).max().shift(1).values
    lo_n = pd.Series(lo).rolling(lookback).min().shift(1).values
    ann_vol = (sc.pct_change().rolling(20).std() * np.sqrt(365.0)).values
    f_arr = fund_1d_s.reindex(idx).fillna(0.0).values

    r_1x = np.zeros(n, dtype=float)
    r_vt = np.zeros(n, dtype=float)
    trade_rets: List[float] = []

    pos = 0          # +1 long, -1 short, 0 flat
    pending = 0      # queued entry for next open
    entry_px = 0.0
    trail_ext = 0.0  # highest high (long) / lowest low (short) since entry
    trade_cum = 1.0
    lev_cur = 1.0

    for i in range(101, n):
        # 1) Execute pending entry at today's open (strictly causal!)
        if pos == 0 and pending != 0:
            pos = pending
            pending = 0
            entry_px = float(o[i])
            trail_ext = float(h[i]) if pos == 1 else float(lo[i])
            v_prev = float(ann_vol[i - 1]) if (not np.isnan(ann_vol[i - 1]) and ann_vol[i - 1] > 0.05) else 0.50
            lev_cur = min(2.0, 0.15 / v_prev)  # 15% annualized vol target, hard cap 2x
            trade_cum = 1.0 - (FEE_RT / 2.0)   # half RT fee on entry

            # Check same-day Chandelier stop using prior ATR
            a_prev = float(atr14[i - 1])
            stop = (entry_px - 3.0 * a_prev) if pos == 1 else (entry_px + 3.0 * a_prev)
            hit = (lo[i] <= stop) if pos == 1 else (h[i] >= stop)
            if hit:
                day_r = pos * (stop - entry_px) / entry_px - FEE_RT - SLIP
                r_1x[i] = day_r
                r_vt[i] = day_r * lev_cur
                trade_rets.append(day_r)
                pos = 0
                continue
            day_r = pos * (c[i] - entry_px) / entry_px - (FEE_RT / 2.0) - pos * f_arr[i]
            r_1x[i] = day_r
            r_vt[i] = day_r * lev_cur
            trade_cum *= (1.0 + day_r)
            continue

        # 2) Manage existing position with strictly causal prior-bar 3xATR Chandelier stop
        if pos != 0:
            a_prev = float(atr14[i - 1])
            stop = (trail_ext - 3.0 * a_prev) if pos == 1 else (trail_ext + 3.0 * a_prev)
            v_prev = float(ann_vol[i - 1]) if (not np.isnan(ann_vol[i - 1]) and ann_vol[i - 1] > 0.05) else 0.50
            lev_cur = min(2.0, 0.15 / v_prev)
            hit = (lo[i] <= stop) if pos == 1 else (h[i] >= stop)
            if hit:
                exit_px = min(float(o[i]), stop) if pos == 1 else max(float(o[i]), stop)
                day_r = pos * (exit_px - c[i - 1]) / c[i - 1] - (FEE_RT / 2.0) - SLIP
                r_1x[i] = day_r
                r_vt[i] = day_r * lev_cur
                trade_cum *= (1.0 + day_r)
                trade_rets.append(trade_cum - 1.0)
                pos = 0
            else:
                day_r = pos * (c[i] - c[i - 1]) / c[i - 1] - pos * f_arr[i]
                r_1x[i] = day_r
                r_vt[i] = day_r * lev_cur
                trade_cum *= (1.0 + day_r)
                trail_ext = max(trail_ext, float(h[i])) if pos == 1 else min(trail_ext, float(lo[i]))

        # 3) Check new breakout signal at bar i close -> queued for i+1 open!
        if pos == 0 and not np.isnan(hi_n[i]) and not np.isnan(ema100[i]):
            if c[i] > hi_n[i] and c[i] > ema100[i]:
                pending = 1
            elif c[i] < lo_n[i] and c[i] < ema100[i]:
                pending = -1

    s1x = pd.Series(r_1x, index=idx)
    svt = pd.Series(r_vt, index=idx)
    s1x = s1x[(s1x.index >= EVAL_START) & (s1x.index <= EVAL_END)]
    svt = svt[(svt.index >= EVAL_START) & (svt.index <= EVAL_END)]
    return svt, s1x, trade_rets


def run_strategy_b(
    data_1h: Dict[str, pd.DataFrame],
    fund_1d: pd.DataFrame,
    warm_2020: Dict[str, pd.DataFrame],
    lookback: int,
) -> Dict[str, Any]:
    vt_parts, x1_parts, all_trades = [], [], []
    for sym in ("BTCUSDT", "ETHUSDT"):
        d1 = data_1h[sym].set_index("ts").resample("1D", origin="epoch").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "quote_vol": "sum"}
        ).dropna(subset=["close"]).reset_index()
        if sym in warm_2020:
            d1 = pd.concat([warm_2020[sym], d1], ignore_index=True).drop_duplicates("ts").sort_values("ts")
        svt, s1x, tr = _ts_trend_single(d1, fund_1d[sym], lookback)
        vt_parts.append(svt)
        x1_parts.append(s1x)
        all_trades.extend(tr)

    # Equal 50/50 portfolio across BTC & ETH (gross vol-targeted leverage <= 2.0x; 1x stream <= 1.0x)
    net_vt = (0.5 * vt_parts[0] + 0.5 * vt_parts[1]).dropna()
    net_1x = (0.5 * x1_parts[0] + 0.5 * x1_parts[1]).dropna()
    tr_arr = np.array(all_trades, dtype=float)
    w, l = tr_arr[tr_arr > 0], -tr_arr[tr_arr <= 0]
    return dict(
        daily_ret=net_vt,
        daily_ret_1x=net_1x,
        n_trades=int(len(tr_arr)),
        ref_trade_wr=round(float((tr_arr > 0).mean()), 4) if len(tr_arr) else 0.0,
        ref_trade_rr=round(float(w.mean() / l.mean()), 4) if (len(w) and len(l)) else 0.0,
    )


# =============================================================================
# STRATEGY C: Funding Rate Extreme Contrarian (30 Coins, 8H Funding + 1H Exec)
# =============================================================================
def run_strategy_c(
    data_1h: Dict[str, pd.DataFrame],
    fund_raw: Dict[str, pd.DataFrame],
    z_thr: float,
) -> Dict[str, Any]:
    """90-settlement (30d) rolling funding Z >= z_thr -> Short; <= -z_thr -> Long.
    Crowding confirmation: 24H notional quote-volume change > rolling 30d 80th percentile
    (transparently replacing unavailable 6-year historical Binance OI archive).
    Entry: next 1H bar open; Hold: 24H; SL: 1.5x ATR(1H) checked SL-first + 0.05% SL slip + real funding.
    """
    trade_events: List[Tuple[pd.Timestamp, float, int]] = []  # (exit_day, net_ret, side)

    for sym, df in data_1h.items():
        fdf = fund_raw.get(sym)
        if fdf is None or len(fdf) < 120 or len(df) < 800:
            continue

        # 90-settlement (30-day) rolling funding Z-score (strictly causal)
        fr = fdf["fundingRate"].values
        fr_s = pd.Series(fr)
        fmu = fr_s.rolling(90).mean().values
        fsd = fr_s.rolling(90).std().values
        fz = np.where(fsd > 1e-9, (fr - fmu) / fsd, 0.0)
        # Use exact epoch milliseconds (fundingTime & open_time) to avoid Pandas 3.0 us vs ns ambiguity!
        f_ts_ms = fdf["fundingTime"].astype("int64").values

        # 1H arrays & causal crowding proxy (24H notional quote_vol growth > rolling 30d 80th pct)
        o = df["open"].values
        h = df["high"].values
        lo = df["low"].values
        c = df["close"].values
        ts_arr = df["ts"]
        ts_ms = df["open_time"].astype("int64").values
        pc = np.roll(c, 1); pc[0] = c[0]
        tr = np.maximum(h - lo, np.maximum(np.abs(h - pc), np.abs(lo - pc)))
        atr1h = pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False).mean().values
        qv24 = df["quote_vol"].rolling(24).sum()
        qv_chg = qv24.pct_change(24)
        qv_p80 = qv_chg.rolling(720, min_periods=240).quantile(0.80)
        crowd_ok = (qv_chg > qv_p80).values & (qv24.values >= MIN_DAILY_QVOL)

        next_ok_i = 0
        for idx_f in range(95, len(fdf)):
            z_val = float(fz[idx_f])
            if abs(z_val) < z_thr:
                continue
            tf_ms = int(f_ts_ms[idx_f])
            # Strictly enter on the 1H bar opening AT OR AFTER funding settlement timestamp
            i = int(np.searchsorted(ts_ms, tf_ms, side="left"))
            if i < 720 or i + 24 >= len(df) or i < next_ok_i:
                continue
            if ts_arr.iloc[i] < EVAL_START or ts_arr.iloc[i] > EVAL_END:
                continue
            # Crowding check uses strictly bar i-1 (known before bar i open!)
            if not bool(crowd_ok[i - 1]):
                continue
            a = float(atr1h[i - 1])
            e = float(o[i])
            if np.isnan(a) or a <= 0 or e <= 0:
                continue

            side = -1 if z_val >= z_thr else 1
            sl = e - side * 1.5 * a
            exit_k = min(i + 23, len(df) - 1)
            raw_r = 0.0
            hit_sl = False
            for k in range(i, exit_k + 1):
                if (side == 1 and lo[k] <= sl) or (side == -1 and h[k] >= sl):
                    raw_r = side * (sl - e) / e - FEE_RT - SLIP
                    exit_k = k
                    hit_sl = True
                    break
            if not hit_sl:
                raw_r = side * (float(c[exit_k]) - e) / e - FEE_RT

            # Real funding settlements strictly during (entry_open_ms, exit_close_ms] (exact 1H = 3,600,000 ms!)
            idx0 = int(np.searchsorted(f_ts_ms, int(ts_ms[i]), side="right"))
            idx1 = int(np.searchsorted(f_ts_ms, int(ts_ms[exit_k]) + 3_600_000, side="right"))
            fund_paid = float(side * np.sum(fr[idx0:idx1])) if idx1 > idx0 else 0.0
            net_r = raw_r - fund_paid
            trade_events.append((ts_arr.iloc[exit_k].floor("D"), net_r, side))
            next_ok_i = exit_k + 1

    # Aggregate into realistic 1x-capped daily portfolio returns (1/max(n_day, 4) per trade, max 1.0x gross)
    all_days = pd.date_range(EVAL_START, EVAL_END, freq="1D", tz="UTC")
    daily = pd.Series(0.0, index=all_days)
    if trade_events:
        tdf = pd.DataFrame(trade_events, columns=["day", "ret", "side"])
        for day, grp in tdf.groupby("day"):
            if day in daily.index:
                wt = 1.0 / max(len(grp), 4)
                daily.loc[day] = float(grp["ret"].sum() * wt)
        tr_arr = tdf["ret"].values
        w, l = tr_arr[tr_arr > 0], -tr_arr[tr_arr <= 0]
        wr, rr = float((tr_arr > 0).mean()), float(w.mean() / l.mean()) if (len(w) and len(l)) else 0.0
        n_tr = len(tr_arr)
        n_l, n_s = int((tdf["side"] == 1).sum()), int((tdf["side"] == -1).sum())
    else:
        wr, rr, n_tr, n_l, n_s = 0.0, 0.0, 0, 0, 0

    return dict(
        daily_ret=daily,
        daily_ret_1x=daily,
        n_trades=n_tr,
        n_long=n_l,
        n_short=n_s,
        ref_trade_wr=round(wr, 4),
        ref_trade_rr=round(rr, 4),
    )


# =============================================================================
# Existing v1 Mean-Reversion Engine Daily Return Benchmark (for Gate #6 Corr < 0.3)
# =============================================================================
def build_v1_mr_daily_benchmark(data_1h: Dict[str, pd.DataFrame], fund_raw: Dict[str, pd.DataFrame]) -> pd.Series:
    from meta_lab.pipeline import generate_signals_4h, label_from_cache, precompute_feature_cache, resample_4h
    data_4h = {s: resample_4h(df) for s, df in data_1h.items()}
    sig4 = generate_signals_4h(data_4h)
    c4 = precompute_feature_cache(sig4, data_4h, fund_raw)
    d4 = label_from_cache(c4, sl_m=1.3, tp_m=1.8, tmax=6)
    all_days = pd.date_range(EVAL_START, EVAL_END, freq="1D", tz="UTC")
    daily = pd.Series(0.0, index=all_days)
    if not d4.empty:
        for day, grp in d4.groupby("day"):
            if day in daily.index:
                daily.loc[day] = float(grp["ret"].sum() / max(len(grp), 4))
    return daily


def evaluate_all_7_gates(
    name: str,
    daily_ret: pd.Series,
    daily_ret_1x: pd.Series,
    mr_daily: pd.Series,
    neighbor_sharpes: List[float],
    extra: Dict[str, Any],
) -> Dict[str, Any]:
    dsr_v2 = deflated_sharpe(daily_ret, N_TRIALS_V2, periods=365)
    dsr_cum = deflated_sharpe(daily_ret, N_TRIALS_CUMULATIVE, periods=365)
    exp_lo, exp_hi = boot_daily_exp_ci(daily_ret, B=2000)
    mdd_1x = max_drawdown(daily_ret_1x)
    mdd_port = max_drawdown(daily_ret)
    reg = eval_regimes(daily_ret)

    aligned = pd.concat([daily_ret.rename("s"), mr_daily.rename("mr")], axis=1).dropna()
    corr_mr = float(aligned["s"].corr(aligned["mr"])) if (len(aligned) > 30 and aligned["s"].std() > 1e-12 and aligned["mr"].std() > 1e-12) else 0.0

    best_sh = dsr_v2["sharpe_ann"]
    min_nb_sh = min(neighbor_sharpes) if neighbor_sharpes else 0.0
    g5_robust = bool(best_sh > 0 and neighbor_sharpes and all(ns >= 0.60 * best_sh for ns in neighbor_sharpes))

    g1_v2 = bool(best_sh >= 1.0 and dsr_v2["dsr"] >= 0.95)
    g1_cum = bool(best_sh >= 1.0 and dsr_cum["dsr"] >= 0.95)
    g2 = bool(not np.isnan(exp_lo) and exp_lo > 0.0)
    g3 = bool(mdd_1x >= -0.25)
    g4 = bool(reg["pass_regime_gate"])
    g6 = bool(corr_mr < 0.30)

    pass_all_v2 = bool(g1_v2 and g2 and g3 and g4 and g5_robust and g6)
    pass_all_cum = bool(g1_cum and g2 and g3 and g4 and g5_robust and g6)

    tot_ret = float((1.0 + daily_ret.fillna(0.0)).prod() - 1.0)
    cagr = float((1.0 + tot_ret) ** (365.0 / max(1, len(daily_ret))) - 1.0) if (1.0 + tot_ret) > 0 else -1.0

    return dict(
        strategy=name,
        total_return=round(tot_ret, 4),
        cagr=round(cagr, 4),
        sharpe_ann=best_sh,
        dsr_v2_n15=dsr_v2,
        dsr_cum_n75=dsr_cum,
        daily_exp_mean=round(float(daily_ret.mean()), 6),
        daily_exp_ci95=[exp_lo, exp_hi],
        mdd_1x=round(mdd_1x, 4),
        mdd_portfolio=round(mdd_port, 4),
        regimes=reg,
        neighbor_sharpes=[round(x, 4) for x in neighbor_sharpes],
        min_neighbor_ratio=round(min_nb_sh / best_sh, 4) if best_sh > 1e-9 else 0.0,
        corr_with_v1_mr=round(corr_mr, 4),
        gates=dict(
            G1_sharpe_ge_1_and_dsr_ge_095_v2=g1_v2,
            G1_sharpe_ge_1_and_dsr_ge_095_cum75=g1_cum,
            G2_boot_exp_ci95_lo_gt_0=g2,
            G3_mdd_1x_le_25pct=g3,
            G4_regimes_3of5_and_share_le_60pct=g4,
            G5_neighbor_sharpe_ge_60pct=g5_robust,
            G6_corr_vs_mr_lt_030=g6,
        ),
        pass_all_gates_v2=pass_all_v2,
        pass_all_gates_strict_cum75=pass_all_cum,
        extra_reference=extra,
    )


def plot_all_charts(
    series_map: Dict[str, pd.Series],
    grid_a: pd.DataFrame,
    grid_b: pd.DataFrame,
    grid_c: pd.DataFrame,
    corr_df: pd.DataFrame,
    reg_summaries: Dict[str, Dict[str, Any]],
) -> List[Path]:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.unicode_minus"] = False
    saved: List[Path] = []

    # 1) Equity Curves + Underwater Drawdown Curves
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    colors = {"A_XS_Momentum": "#2563eb", "B_TS_Trend": "#16a34a", "C_Funding_Contrarian": "#ea580c", "V1_MeanReversion_4H": "#64748b"}
    for lbl, s in series_map.items():
        eq = (1.0 + s.fillna(0.0)).cumprod()
        dd = (eq / eq.cummax() - 1.0) * 100.0
        col = colors.get(lbl, "#334155")
        ax1.plot(eq.index, eq.values, label=f"{lbl} (Final={eq.iloc[-1]:.2f}x)", linewidth=1.8, color=col)
        ax2.plot(dd.index, dd.values, label=f"{lbl} (MDD={dd.min():.1f}%)", linewidth=1.3, color=col)
    ax1.axhline(1.0, color="#94a3b8", linestyle="--", linewidth=0.8)
    ax1.set_title("2021-2026 Net Equity Curves (After 0.17% Fee + 0.05% Slippage + Real Funding)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Cumulative Equity (1.0 = Start)")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(alpha=0.25)

    ax2.axhline(-25.0, color="#dc2626", linestyle="--", linewidth=1.0, label="Gate 3 Limit (-25%)")
    ax2.set_title("Underwater Drawdown Curves (%)", fontsize=11)
    ax2.set_ylabel("Drawdown (%)")
    ax2.legend(loc="lower left", fontsize=8.5)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    p1 = CHART_DIR / "equity_underwater_v2.png"
    fig.savefig(p1, dpi=140)
    plt.close(fig)
    saved.append(p1)

    # 2) Parameter Heatmaps (A: 3x3 grid; B & C: 1D robustness bars)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    piv = grid_a.pivot(index="lb", columns="n", values="sharpe_ann")
    piv = piv.reindex(["14/28", "28/56", "56/112"])
    im = axes[0].imshow(piv.values, cmap="RdYlGn", vmin=-0.5, vmax=2.0, aspect="auto")
    axes[0].set_xticks(range(len(piv.columns)))
    axes[0].set_xticklabels([f"n={c}" for c in piv.columns])
    axes[0].set_yticks(range(len(piv.index)))
    axes[0].set_yticklabels(piv.index)
    axes[0].set_title("Strategy A: XS Momentum\nNet Sharpe Heatmap (9 Trials)", fontweight="bold")
    for r_i in range(len(piv.index)):
        for c_i in range(len(piv.columns)):
            val = piv.values[r_i, c_i]
            axes[0].text(c_i, r_i, f"{val:.2f}", ha="center", va="center", color="black", fontweight="bold", fontsize=10)
    fig.colorbar(im, ax=axes[0], fraction=0.046)

    axes[1].bar(grid_b["lookback"].astype(str), grid_b["sharpe_ann"], color="#16a34a", alpha=0.85, width=0.5)
    axes[1].axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.0, label="Sharpe >= 1.0")
    axes[1].set_title("Strategy B: BTC/ETH Trend\nNet Sharpe by Breakout Window", fontweight="bold")
    axes[1].set_xlabel("Breakout Days")
    axes[1].set_ylabel("Net Annualized Sharpe")
    for idx_b, row_b in grid_b.iterrows():
        axes[1].text(idx_b, row_b["sharpe_ann"] + 0.04, f"{row_b['sharpe_ann']:.2f}\n(DSR {row_b['dsr_v2']:.2f})", ha="center", fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)

    axes[2].bar(grid_c["z_thr"].astype(str), grid_c["sharpe_ann"], color="#ea580c", alpha=0.85, width=0.5)
    axes[2].axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.0, label="Sharpe >= 1.0")
    axes[2].set_title("Strategy C: Funding Contrarian\nNet Sharpe by Z Threshold", fontweight="bold")
    axes[2].set_xlabel("Funding Z-Score Threshold")
    for idx_c, row_c in grid_c.iterrows():
        axes[2].text(idx_c, row_c["sharpe_ann"] + (0.04 if row_c["sharpe_ann"] >= 0 else -0.14), f"{row_c['sharpe_ann']:.2f}\n(DSR {row_c['dsr_v2']:.2f})", ha="center", fontsize=8.5)
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    p2 = CHART_DIR / "param_heatmaps_v2.png"
    fig.savefig(p2, dpi=140)
    plt.close(fig)
    saved.append(p2)

    # 3) Correlation Matrix + 5-Regime Returns
    fig, (axc, axr) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.0, 1.45]})
    imc = axc.imshow(corr_df.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    axc.set_xticks(range(len(corr_df.columns)))
    axc.set_xticklabels(corr_df.columns, rotation=22, ha="right", fontsize=8.5)
    axc.set_yticks(range(len(corr_df.index)))
    axc.set_yticklabels(corr_df.index, fontsize=8.5)
    axc.set_title("Daily Return Correlation Matrix\n(Gate 6: Corr vs V1 MR < 0.30)", fontweight="bold")
    for i in range(len(corr_df.index)):
        for j in range(len(corr_df.columns)):
            axc.text(j, i, f"{corr_df.values[i, j]:.2f}", ha="center", va="center", color="black", fontsize=9, fontweight="bold")
    fig.colorbar(imc, ax=axc, fraction=0.046)

    reg_names = list(REGIMES.keys())
    x = np.arange(len(reg_names))
    w_bar = 0.25
    for k_idx, (sname, rinfo) in enumerate(reg_summaries.items()):
        vals = [rinfo["per_regime"][rn]["total_ret"] * 100.0 for rn in reg_names]
        axr.bar(x + (k_idx - 1) * w_bar, vals, width=w_bar, label=sname, color=colors.get(sname, "#475569"), alpha=0.88)
    axr.axhline(0.0, color="#334155", linewidth=0.9)
    axr.set_xticks(x)
    axr.set_xticklabels(reg_names, rotation=15, fontsize=8.5)
    axr.set_ylabel("Regime Net Return (%)")
    axr.set_title("5-Regime Net Returns (2021-2026)\n(Gate 4: >=3 Positive & Max Share <=60%)", fontweight="bold")
    axr.legend(fontsize=8.5)
    axr.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    p3 = CHART_DIR / "corr_and_regimes_v2.png"
    fig.savefig(p3, dpi=140)
    plt.close(fig)
    saved.append(p3)

    # Copy charts to artifact directory so Markdown Artifact embeds work cleanly
    for p in saved:
        try:
            shutil.copy2(p, ARTIFACT_DIR / p.name)
        except Exception:
            pass
    return saved


def main() -> None:
    t0 = time.time()
    print("[v2] Loading 6-year 30-coin Parquet archive + 2020 BTC/ETH warmup...", flush=True)
    data_1h, fund_raw, close_1d, qvol_1d, fund_1d = load_archive()
    warm_2020 = fetch_btc_eth_2020_warmup()
    print(f"[v2] Daily matrix: {close_1d.shape} ({close_1d.index.min().date()} -> {close_1d.index.max().date()})", flush=True)

    print("[v2] Building v1 4H Mean-Reversion daily benchmark (for Gate 6 correlation)...", flush=True)
    mr_daily = build_v1_mr_daily_benchmark(data_1h, fund_raw)

    # ---------------- STRATEGY A (9 Trials) ----------------
    print("[v2] Running Strategy A: Cross-Sectional Momentum (9 trials)...", flush=True)
    lbs = [(14, 28), (28, 56), (56, 112)]
    ns = [4, 5, 6]
    a_results: Dict[Tuple[int, int], Dict[str, Any]] = {}
    a_rows = []
    for i_lb, lb in enumerate(lbs):
        for i_n, n in enumerate(ns):
            res = run_strategy_a(close_1d, qvol_1d, fund_1d, lb=lb, n=n)
            dsr2 = deflated_sharpe(res["daily_ret"], N_TRIALS_V2)
            dsrc = deflated_sharpe(res["daily_ret"], N_TRIALS_CUMULATIVE)
            a_results[(i_lb, i_n)] = res
            a_rows.append(dict(
                i_lb=i_lb, i_n=i_n, lb=f"{lb[0]}/{lb[1]}", n=n,
                sharpe_ann=dsr2["sharpe_ann"], dsr_v2=dsr2["dsr"], dsr_cum75=dsrc["dsr"],
                total_ret=round(float((1 + res["daily_ret"]).prod() - 1), 4),
                mdd_1x=round(max_drawdown(res["daily_ret_1x"]), 4),
                ref_weekly_wr=res["ref_weekly_wr"], ref_weekly_rr=res["ref_weekly_rr"],
            ))
    df_a = pd.DataFrame(a_rows)
    best_a_row = df_a.sort_values("sharpe_ann", ascending=False).iloc[0]
    bi_lb, bi_n = int(best_a_row["i_lb"]), int(best_a_row["i_n"])
    nb_a = [
        float(df_a[(df_a["i_lb"] == r) & (df_a["i_n"] == c)]["sharpe_ann"].iloc[0])
        for r, c in ((bi_lb - 1, bi_n), (bi_lb + 1, bi_n), (bi_lb, bi_n - 1), (bi_lb, bi_n + 1))
        if 0 <= r < len(lbs) and 0 <= c < len(ns)
    ]
    res_a_best = a_results[(bi_lb, bi_n)]
    eval_a = evaluate_all_7_gates(
        f"A_XS_Momentum(lb={best_a_row['lb']},n={int(best_a_row['n'])})",
        res_a_best["daily_ret"], res_a_best["daily_ret_1x"], mr_daily, nb_a,
        extra=dict(
            best_params=dict(lb=best_a_row["lb"], n=int(best_a_row["n"])),
            avg_weekly_turnover=res_a_best["avg_weekly_turnover"],
            total_funding_impact=res_a_best["total_funding_impact"],
            ref_weekly_wr=res_a_best["ref_weekly_wr"],
            ref_weekly_rr=res_a_best["ref_weekly_rr"],
            all_9_trials=df_a.drop(columns=["i_lb", "i_n"]).to_dict("records"),
        ),
    )

    # ---------------- STRATEGY B (3 Trials) ----------------
    print("[v2] Running Strategy B: BTC/ETH Time-Series Trend (3 trials)...", flush=True)
    b_lbs = [20, 40, 55]
    b_results: Dict[int, Dict[str, Any]] = {}
    b_rows = []
    for idx_b, lb_b in enumerate(b_lbs):
        res = run_strategy_b(data_1h, fund_1d, warm_2020, lookback=lb_b)
        dsr2 = deflated_sharpe(res["daily_ret"], N_TRIALS_V2)
        dsrc = deflated_sharpe(res["daily_ret"], N_TRIALS_CUMULATIVE)
        b_results[idx_b] = res
        b_rows.append(dict(
            idx=idx_b, lookback=lb_b,
            sharpe_ann=dsr2["sharpe_ann"], dsr_v2=dsr2["dsr"], dsr_cum75=dsrc["dsr"],
            total_ret=round(float((1 + res["daily_ret"]).prod() - 1), 4),
            mdd_1x=round(max_drawdown(res["daily_ret_1x"]), 4),
            mdd_vt=round(max_drawdown(res["daily_ret"]), 4),
            n_trades=res["n_trades"], ref_trade_wr=res["ref_trade_wr"], ref_trade_rr=res["ref_trade_rr"],
        ))
    df_b = pd.DataFrame(b_rows)
    best_b_row = df_b.sort_values("sharpe_ann", ascending=False).iloc[0]
    bi_b = int(best_b_row["idx"])
    nb_b = [float(df_b[df_b["idx"] == j]["sharpe_ann"].iloc[0]) for j in (bi_b - 1, bi_b + 1) if 0 <= j < len(b_lbs)]
    res_b_best = b_results[bi_b]
    eval_b = evaluate_all_7_gates(
        f"B_TS_Trend(L={int(best_b_row['lookback'])}d)",
        res_b_best["daily_ret"], res_b_best["daily_ret_1x"], mr_daily, nb_b,
        extra=dict(
            best_params=dict(lookback=int(best_b_row["lookback"])),
            n_trades=res_b_best["n_trades"],
            ref_trade_wr=res_b_best["ref_trade_wr"],
            ref_trade_rr=res_b_best["ref_trade_rr"],
            all_3_trials=df_b.drop(columns=["idx"]).to_dict("records"),
        ),
    )

    # ---------------- STRATEGY C (3 Trials) ----------------
    print("[v2] Running Strategy C: Funding Rate Extreme Contrarian (3 trials)...", flush=True)
    c_zs = [1.5, 2.0, 2.5]
    c_results: Dict[int, Dict[str, Any]] = {}
    c_rows = []
    for idx_c, zt in enumerate(c_zs):
        res = run_strategy_c(data_1h, fund_raw, z_thr=zt)
        dsr2 = deflated_sharpe(res["daily_ret"], N_TRIALS_V2)
        dsrc = deflated_sharpe(res["daily_ret"], N_TRIALS_CUMULATIVE)
        c_results[idx_c] = res
        c_rows.append(dict(
            idx=idx_c, z_thr=zt,
            sharpe_ann=dsr2["sharpe_ann"], dsr_v2=dsr2["dsr"], dsr_cum75=dsrc["dsr"],
            total_ret=round(float((1 + res["daily_ret"]).prod() - 1), 4),
            mdd_1x=round(max_drawdown(res["daily_ret_1x"]), 4),
            n_trades=res["n_trades"], n_long=res["n_long"], n_short=res["n_short"],
            ref_trade_wr=res["ref_trade_wr"], ref_trade_rr=res["ref_trade_rr"],
        ))
    df_c = pd.DataFrame(c_rows)
    best_c_row = df_c.sort_values("sharpe_ann", ascending=False).iloc[0]
    bi_c = int(best_c_row["idx"])
    nb_c = [float(df_c[df_c["idx"] == j]["sharpe_ann"].iloc[0]) for j in (bi_c - 1, bi_c + 1) if 0 <= j < len(c_zs)]
    res_c_best = c_results[bi_c]
    eval_c = evaluate_all_7_gates(
        f"C_Funding_Contrarian(z={float(best_c_row['z_thr'])})",
        res_c_best["daily_ret"], res_c_best["daily_ret_1x"], mr_daily, nb_c,
        extra=dict(
            best_params=dict(z_thr=float(best_c_row["z_thr"])),
            crowding_proxy_note="Binance REST OI retains only 30d & Vision monthly metrics=404; crowding confirmed causally via 24H quote_vol growth > rolling 30d 80th percentile.",
            n_trades=res_c_best["n_trades"], n_long=res_c_best["n_long"], n_short=res_c_best["n_short"],
            ref_trade_wr=res_c_best["ref_trade_wr"], ref_trade_rr=res_c_best["ref_trade_rr"],
            all_3_trials=df_c.drop(columns=["idx"]).to_dict("records"),
        ),
    )

    # ---------------- MONTHLY TABLES, CORRELATION MATRIX, CHARTS ----------------
    series_map = {
        "A_XS_Momentum": res_a_best["daily_ret"],
        "B_TS_Trend": res_b_best["daily_ret"],
        "C_Funding_Contrarian": res_c_best["daily_ret"],
        "V1_MeanReversion_4H": mr_daily,
    }
    daily_df = pd.DataFrame(series_map).fillna(0.0)
    corr_df = daily_df.corr().round(4)
    corr_df.to_csv(META_DIR / "correlation_matrix_v2.csv")

    monthly_df = daily_df.resample("ME").apply(lambda x: (1.0 + x).prod() - 1.0)
    monthly_df.index = monthly_df.index.strftime("%Y-%m")
    monthly_df.round(4).to_csv(META_DIR / "monthly_returns_v2.csv")

    charts = plot_all_charts(
        series_map, df_a, df_b, df_c, corr_df,
        {"A_XS_Momentum": eval_a["regimes"], "B_TS_Trend": eval_b["regimes"], "C_Funding_Contrarian": eval_c["regimes"]},
    )

    passed_v2 = [e["strategy"] for e in (eval_a, eval_b, eval_c) if e["pass_all_gates_v2"]]
    passed_cum = [e["strategy"] for e in (eval_a, eval_b, eval_c) if e["pass_all_gates_strict_cum75"]]
    if passed_cum:
        verdict = f"通過全 7 道嚴格閘門（含累積 N_trials=75 DSR 扣減）：{', '.join(passed_cum)}（須先跑影子模式再上線）"
    elif passed_v2:
        verdict = f"通過 v2 單批 N_trials=15 全 7 閘門（{', '.join(passed_v2)}），但於跨批次累積 N_trials=75 扣減下未過 DSR>=0.95；謹慎僅進影子模式觀察"
    else:
        verdict = "無可上線 Alpha（A/B/C 三條策略均未同時通過全 7 道嚴格驗收閘門，禁止放寬閘門、維持實盤暫停）"

    report = {
        "verdict": verdict,
        "live_deployment_allowed": bool(len(passed_cum) > 0),
        "passed_strategies_strict_cum75": passed_cum,
        "passed_strategies_v2_n15": passed_v2,
        "multiple_testing": {
            "N_trials_v2": N_TRIALS_V2,
            "N_trials_cumulative_v1_plus_v2": N_TRIALS_CUMULATIVE,
            "breakdown": {"v1_meta_sweep": 56, "v1_meta_baseline": 4, "v2_A": 9, "v2_B": 3, "v2_C": 3},
            "dsr_formula": "z = (sr - sr0) * sqrt(T-1) / sqrt(1 - g3*sr + ((g4-1)/4)*sr^2); sr0 = sqrt(1/T)*((1-emc)*Phi^-1(1-1/N) + emc*Phi^-1(1-1/(N*e)))",
        },
        "strategies": {
            "A_XS_Momentum": eval_a,
            "B_TS_Trend": eval_b,
            "C_Funding_Contrarian": eval_c,
        },
        "correlation_matrix": corr_df.to_dict(),
        "charts": [str(p) for p in charts],
        "monthly_returns_csv": str(META_DIR / "monthly_returns_v2.csv"),
    }
    (META_DIR / "gate_report_v2.json").write_text(
        json.dumps(report, default=float, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[v2] DONE in {time.time() - t0:.1f}s | VERDICT: {verdict}", flush=True)
    for k, ev in report["strategies"].items():
        print(
            f"  {ev['strategy']:<36} | Ret={ev['total_return']*100:+6.1f}% CAGR={ev['cagr']*100:+5.1f}% "
            f"Sharpe={ev['sharpe_ann']:+5.2f} DSR(15)={ev['dsr_v2_n15']['dsr']:.3f} DSR(75)={ev['dsr_cum_n75']['dsr']:.3f} "
            f"MDD1x={ev['mdd_1x']*100:5.1f}% CorrMR={ev['corr_with_v1_mr']:+.2f} "
            f"Pass(v2/cum)={ev['pass_all_gates_v2']}/{ev['pass_all_gates_strict_cum75']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
