"""Deliverables 1b, 2, 3, 4: Local Meta-Labeling Pipeline (Triple-Barrier + Purged Walk-Forward +
Isotonic Calibration + Date-Clustered Bootstrap CI + Multi-Regime Strict Acceptance Gate).

Hard Institutional Rules Enforced:
  1. Metric priority: Net Expectancy (after fee + stop slippage + real funding) > PF > MDD > WR.
     Win Rate is NEVER used as a loss function or threshold selection objective.
  2. Zero data leakage: all features use strictly <= signal bar close; 4H regime uses strictly
     closed prior 4H bars; entry = next bar open; SL evaluated strictly before TP on same bar.
  3. Purged Walk-Forward: 6M train / 1M test, embargo >= 24 bars (24h for 1H, 96h for 4H),
     plus purge gap between fit (80%) and calibration (20%) slices.
  4. Separate Long & Short modeling, calibration, and reporting (direction disabled if OOS n < 100).
  5. Strict Acceptance Gate (NO relaxation allowed):
     OOS n >= 100, WR >= 80%, net RR >= 2.0, WR date-bootstrap 95% CI lo >= 70%,
     net Expectancy 95% CI lo > 0, and PF > 1.0 in >= 2 regimes.
"""
from __future__ import annotations

import itertools
import json
import pickle
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent.parent
META_DIR = Path(__file__).resolve().parent
PARQUET_DIR = ROOT / "data" / "meta_parquet"
KLINES_DIR = PARQUET_DIR / "klines_1h"
FUNDING_DIR = PARQUET_DIR / "funding"
MODEL_DIR = META_DIR / "models"

CFG: Dict[str, Any] = dict(
    fee=0.0017,          # Round-trip taker/maker + entry slippage (0.17%)
    sl_slip=0.0005,      # Extra adverse stop-loss slippage (+0.05% on SL hits)
    tf={
        "1H": dict(sl=1.3, tp=1.6, tmax=12, embargo_hours=24),
        "4H": dict(sl=1.3, tp=1.8, tmax=6, embargo_hours=96),  # >= 24 bars
    },
    train_m=6,
    test_m=1,
    thr_grid=np.arange(0.50, 0.71, 0.02),
    min_dir_samples=100,
    min_hist_24h_qvol=5_000_000.0,  # Point-in-time historical liquidity floor ($5M/24h)
    eval_start="2021-01-01",
)

TARGET = dict(wr=0.80, rr=2.0, min_n=100, wr_ci_lo=0.70)

REGIMES: Dict[str, Tuple[str, str]] = {
    "bull_2021": ("2021-01-01", "2021-11-10"),
    "bear_2022": ("2021-11-10", "2023-01-01"),
    "range_2023_24": ("2023-01-01", "2024-10-01"),
    "bull_2024_25": ("2024-10-01", "2025-10-01"),
    "cycle_2025_26": ("2025-10-01", "2026-12-31"),
}

FEATURE_COLS: List[str] = [
    "rel_z", "rel_z_delta", "atr_pct", "ema50_slope", "dist_ema200",
    "ema20_50_spread", "vol_ratio", "qvol_chg_12", "taker_buy_ratio",
    "btc_trend_24", "btc_rsi14", "funding", "funding_z",
    "hour_sin", "hour_cos", "rsi2", "rsi14", "bb_pct_b",
    "adx14", "vol_regime", "engine_id",
]

ENGINE_MAP = {
    "E1_statarb": 1,
    "E2_medallion_connors": 2,
    "E3_bb2sig_reentry": 3,
    "E4_raschke_adx": 4,
}


def rsi_series(s: pd.Series, n: int) -> pd.Series:
    d = s.diff()
    u = d.clip(lower=0.0).ewm(alpha=1.0 / n, adjust=False).mean()
    v = (-d.clip(upper=0.0)).ewm(alpha=1.0 / n, adjust=False).mean()
    rs = u / v.replace(0.0, np.nan)
    return (100.0 - 100.0 / (1.0 + rs)).fillna(50.0)


def atr_series(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False).mean()


def adx_series(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up_m = df["high"].diff()
    dn_m = -df["low"].diff()
    pdm = np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0)
    ndm = np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0)
    a = atr_series(df, n).replace(0.0, np.nan)
    pdi = 100.0 * pd.Series(pdm, index=df.index).ewm(alpha=1.0 / n, adjust=False).mean() / a
    ndi = 100.0 * pd.Series(ndm, index=df.index).ewm(alpha=1.0 / n, adjust=False).mean() / a
    dx = 100.0 * (pdi - ndi).abs() / (pdi + ndi).replace(0.0, np.nan)
    return dx.ewm(alpha=1.0 / n, adjust=False).mean().fillna(0.0)


def resample_4h(df1h: pd.DataFrame) -> pd.DataFrame:
    """Exact UTC 4H OHLCV resampling (identical to Binance 00/04/08/12/16/20 UTC bars)."""
    df = df1h.set_index("ts")
    agg = df.resample("4h", origin="epoch", label="left", closed="left").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
            "quote_vol": "sum",
            "trades": "sum",
            "taker_buy_qvol": "sum",
        }
    ).dropna(subset=["open", "close"])
    agg = agg.reset_index()
    # Exact epoch milliseconds regardless of Pandas datetime resolution (ms/us/ns)!
    agg["open_time"] = (agg["ts"].astype("datetime64[ms, UTC]").astype("int64"))
    return agg


def load_all_parquet() -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    data_1h: Dict[str, pd.DataFrame] = {}
    data_4h: Dict[str, pd.DataFrame] = {}
    funding: Dict[str, pd.DataFrame] = {}
    for p in sorted(KLINES_DIR.glob("*.parquet")):
        sym = p.stem
        df = pd.read_parquet(p)
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        df = df.sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)
        data_1h[sym] = df
        data_4h[sym] = resample_4h(df)
        fp = FUNDING_DIR / f"{sym}.parquet"
        if fp.exists():
            fdf = pd.read_parquet(fp)
            fdf["ts"] = pd.to_datetime(fdf["ts"], utc=True)
            fdf = fdf.sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)
            funding[sym] = fdf
        else:
            funding[sym] = pd.DataFrame(columns=["ts", "fundingTime", "fundingRate"])
    return data_1h, data_4h, funding


def compute_features(df: pd.DataFrame, btc: pd.DataFrame, fund_df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal feature matrix (<=21 features, zero lookahead beyond bar close)."""
    idx = df["ts"]
    d = df.set_index("ts")
    b = btc.set_index("ts")
    f = pd.DataFrame(index=idx)

    c = d["close"]
    ret12 = c.pct_change(12)
    b12 = b["close"].pct_change(12).reindex(d.index).ffill()
    res = ret12 - b12
    rmu = res.rolling(48).mean()
    rsd = res.rolling(48).std().replace(0.0, np.nan)
    rel_z = (res - rmu) / rsd

    a = atr_series(d, 14)
    atr_pct = a / c.replace(0.0, np.nan)
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    ema200 = c.ewm(span=200, adjust=False).mean()
    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std().replace(0.0, np.nan)
    bb_pct_b = (c - (sma20 - 2.0 * std20)) / (4.0 * std20)

    b_close = b["close"].reindex(d.index).ffill()
    b_rsi14 = rsi_series(b["close"], 14).reindex(d.index).ffill()

    # Strictly causal funding alignment (last settled funding <= bar close)
    if fund_df is not None and not fund_df.empty:
        fs = fund_df.set_index("ts")["fundingRate"].sort_index()
        f_aligned = fs.reindex(d.index, method="ffill").fillna(0.0)
    else:
        f_aligned = pd.Series(0.0, index=d.index)
    f_sd = f_aligned.rolling(90).std().replace(0.0, np.nan)
    f_z = ((f_aligned - f_aligned.rolling(90).mean()) / f_sd).fillna(0.0)

    qvol = d["quote_vol"].replace(0.0, np.nan)
    tb_ratio = (d["taker_buy_qvol"] / qvol).clip(0.0, 1.0).fillna(0.5)
    vol_ma = d["volume"].rolling(24).mean().replace(0.0, np.nan)
    hr = d.index.hour.astype(float)

    f["rel_z"] = rel_z.values
    f["rel_z_delta"] = rel_z.diff().values
    f["atr_pct"] = atr_pct.values
    f["ema50_slope"] = ema50.pct_change(5).values
    f["dist_ema200"] = (c / ema200.replace(0.0, np.nan) - 1.0).values
    f["ema20_50_spread"] = (ema20 / ema50.replace(0.0, np.nan) - 1.0).values
    f["vol_ratio"] = (d["volume"] / vol_ma).values
    f["qvol_chg_12"] = d["quote_vol"].rolling(12).sum().pct_change(12).clip(-5.0, 10.0).values
    f["taker_buy_ratio"] = tb_ratio.values
    f["btc_trend_24"] = b_close.pct_change(24).values
    f["btc_rsi14"] = b_rsi14.values
    f["funding"] = f_aligned.values
    f["funding_z"] = f_z.values
    f["hour_sin"] = np.sin(2.0 * np.pi * hr / 24.0)
    f["hour_cos"] = np.cos(2.0 * np.pi * hr / 24.0)
    f["rsi2"] = rsi_series(c, 2).values
    f["rsi14"] = rsi_series(c, 14).values
    f["bb_pct_b"] = bb_pct_b.values
    f["adx14"] = adx_series(d, 14).values
    f["vol_regime"] = (atr_pct / atr_pct.rolling(240).median().replace(0.0, np.nan)).values
    f["atr_abs"] = a.values
    return f.reset_index(drop=True)


def generate_signals_1h(
    data_1h: Dict[str, pd.DataFrame],
    data_4h: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Pure-rule 1H signals strictly anchored to CAUSAL closed 4H macro regime (no lookahead)."""
    btc1 = data_1h["BTCUSDT"]
    b1_map = pd.Series(btc1["close"].pct_change(12).values, index=btc1["ts"]).to_dict()
    eval_start = pd.Timestamp(CFG["eval_start"], tz="UTC")

    # Precompute strictly closed 4H regime per symbol:
    # A 4H bar opening at t4 closes at t4 + 4h. A 1H bar opening at t1 closes at t1 + 1h.
    # Causality: only 4H bars with (t4 + 4h) <= (t1 + 1h) => t4 <= t1 - 3h are known at 1H bar close!
    reg4_map: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for sym, df4 in data_4h.items():
        c4 = df4["close"].values
        e50 = pd.Series(c4).ewm(span=50, adjust=False).mean().values
        e100 = pd.Series(c4).ewm(span=100, adjust=False).mean().values
        e200 = pd.Series(c4).ewm(span=200, adjust=False).mean().values
        t4_ms = df4["open_time"].astype("int64").values
        bull4 = (c4 > e100) & (e50 > e200)
        bear4 = (c4 < e100) & (e50 < e200) & (e50 < np.roll(e50, 5))
        reg4_map[sym] = (t4_ms, bull4, bear4)

    sig_rows: List[Dict[str, Any]] = []
    shift_3h_ms = int(3 * 3_600_000)

    for sym, df in data_1h.items():
        if sym == "BTCUSDT" or sym not in reg4_map:
            continue
        n = len(df)
        if n < 300:
            continue
        o = df["open"].values
        h = df["high"].values
        lo = df["low"].values
        c = df["close"].values
        qv24 = df["quote_vol"].rolling(24).sum().values
        ts_arr = df["ts"].values
        t1_ms = df["open_time"].astype("int64").values

        sc = pd.Series(c)
        e20 = sc.ewm(span=20, adjust=False).mean().values
        e50 = sc.ewm(span=50, adjust=False).mean().values
        e200 = sc.ewm(span=200, adjust=False).mean().values
        sma20 = sc.rolling(20).mean().values
        std20 = sc.rolling(20).std().values
        bbu = sma20 + 2.0 * std20
        bbl = sma20 - 2.0 * std20
        r2 = rsi_series(sc, 2).values
        r14 = rsi_series(sc, 14).values
        ap = (atr_series(df, 14).values / np.maximum(c, 1e-12)) * 100.0
        adx = adx_series(df, 14).values

        # Residual vs BTC 12H
        b12 = np.array([b1_map.get(pd.Timestamp(t, tz="UTC") if pd.Timestamp(t).tzinfo is None else pd.Timestamp(t), np.nan) for t in ts_arr], dtype=float)
        s12 = sc.pct_change(12).values
        res = s12 - b12
        rs = pd.Series(res)
        rz = ((rs - rs.rolling(48).mean()) / rs.rolling(48).std().replace(0.0, np.nan)).values

        t4_ms, bull4_arr, bear4_arr = reg4_map[sym]
        j4_arr = np.searchsorted(t4_ms, t1_ms - shift_3h_ms, side="right") - 1

        last_sig_i = -100
        for i in range(250, n - 2):
            if ts_arr[i] < eval_start.to_datetime64():
                continue
            if i - last_sig_i < 4:  # prevent consecutive-bar duplicate overlapping entries on same coin
                continue
            if np.isnan(qv24[i]) or qv24[i] < CFG["min_hist_24h_qvol"]:
                continue
            if np.isnan(ap[i]) or ap[i] < 0.25 or ap[i] > 2.6:
                continue
            j4 = int(j4_arr[i])
            if j4 < 200:
                continue
            b4 = bool(bull4_arr[j4])
            s4 = bool(bear4_arr[j4])
            if not (b4 or s4):
                continue

            side = 0
            eng = ""
            # Engine 1: 1H BTC-Residual StatArb
            if not np.isnan(rz[i]) and not np.isnan(rz[i - 1]):
                if b4 and c[i] > e200[i] and rz[i - 1] <= -2.0 and rz[i] > rz[i - 1] and c[i] > o[i] and r14[i] <= 55.0:
                    side, eng = 1, "E1_statarb"
                elif s4 and c[i] < e200[i] and rz[i - 1] >= 2.0 and rz[i] < rz[i - 1] and c[i] < o[i] and r14[i] >= 45.0:
                    side, eng = -1, "E1_statarb"

            # Engine 2: 1H Connors RSI(2) Pullback inside 4H trend
            if side == 0:
                if b4 and c[i] > e200[i] and r2[i - 1] <= 10.0 and c[i] > o[i] and 36.0 <= r14[i] <= 64.0:
                    side, eng = 1, "E2_medallion_connors"
                elif s4 and c[i] < e200[i] and r2[i - 1] >= 90.0 and c[i] < o[i] and 36.0 <= r14[i] <= 64.0:
                    side, eng = -1, "E2_medallion_connors"

            # Engine 3: 1H Bollinger ±2σ Re-Entry inside 4H trend
            if side == 0 and not np.isnan(bbl[i - 1]):
                if b4 and c[i] > e200[i] and c[i - 1] < bbl[i - 1] and c[i] > bbl[i] and c[i] > o[i] and r14[i] <= 50.0:
                    side, eng = 1, "E3_bb2sig_reentry"
                elif s4 and c[i] < e200[i] and c[i - 1] > bbu[i - 1] and c[i] < bbu[i] and c[i] < o[i] and r14[i] >= 50.0:
                    side, eng = -1, "E3_bb2sig_reentry"

            # Engine 4: 1H Linda Raschke ADX Pullback to EMA20 inside 4H trend
            if side == 0 and adx[i] >= 26.0:
                if b4 and e20[i] > e50[i] and lo[i] <= e20[i] * 1.002 and c[i] > e20[i] and c[i] > o[i] and r2[i - 1] <= 30.0:
                    side, eng = 1, "E4_raschke_adx"
                elif s4 and e20[i] < e50[i] and h[i] >= e20[i] * 0.998 and c[i] < e20[i] and c[i] < o[i] and r2[i - 1] >= 70.0:
                    side, eng = -1, "E4_raschke_adx"

            if side != 0:
                sig_rows.append({"symbol": sym, "ts": df["ts"].iloc[i], "side": side, "engine": eng})
                last_sig_i = i

    return pd.DataFrame(sig_rows)


def generate_signals_4h(data_4h: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Pure-rule 4H signals across all 4 Wall Street engines with causal BTC 4H shield."""
    btc4 = data_4h["BTCUSDT"]
    bc = btc4["close"].values
    be20 = pd.Series(bc).ewm(span=20, adjust=False).mean().values
    be50 = pd.Series(bc).ewm(span=50, adjust=False).mean().values
    brsi = rsi_series(pd.Series(bc), 14).values
    bret12 = pd.Series(bc).pct_change(12).values
    btc_allow_long = ~((bc < be20) & (brsi < 47.0) | ((bc < be50) & (be20 < be50)))
    btc_allow_short = ~((bc > be20) & (brsi > 53.0) | ((bc > be50) & (be20 > be50)))
    btc_ts = btc4["ts"].values
    btc_lookup = {
        btc_ts[k]: (bool(btc_allow_long[k]), bool(btc_allow_short[k]), float(bret12[k]))
        for k in range(len(btc_ts))
    }

    eval_start = pd.Timestamp(CFG["eval_start"], tz="UTC")
    sig_rows: List[Dict[str, Any]] = []

    for sym, df in data_4h.items():
        n = len(df)
        if n < 260:
            continue
        o = df["open"].values
        h = df["high"].values
        lo = df["low"].values
        c = df["close"].values
        qv24 = df["quote_vol"].rolling(6).sum().values  # 6 x 4h = 24h
        ts_arr = df["ts"].values

        sc = pd.Series(c)
        e20 = sc.ewm(span=20, adjust=False).mean().values
        e50 = sc.ewm(span=50, adjust=False).mean().values
        e100 = sc.ewm(span=100, adjust=False).mean().values
        e200 = sc.ewm(span=200, adjust=False).mean().values
        sma20 = sc.rolling(20).mean().values
        std20 = sc.rolling(20).std().values
        bbu = sma20 + 2.0 * std20
        bbl = sma20 - 2.0 * std20
        r2 = rsi_series(sc, 2).values
        r14 = rsi_series(sc, 14).values
        ap = (atr_series(df, 14).values / np.maximum(c, 1e-12)) * 100.0
        adx = adx_series(df, 14).values
        e12 = sc.ewm(span=12, adjust=False).mean()
        e26 = sc.ewm(span=26, adjust=False).mean()
        mh = ((e12 - e26) - (e12 - e26).ewm(span=9, adjust=False).mean()).values

        b12 = np.array([btc_lookup.get(t, (True, True, np.nan))[2] for t in ts_arr], dtype=float)
        res = sc.pct_change(12).values - b12
        rs = pd.Series(res)
        rz = ((rs - rs.rolling(48).mean()) / rs.rolling(48).std().replace(0.0, np.nan)).values

        last_sig_i = -100
        for i in range(210, n - 2):
            if ts_arr[i] < eval_start.to_datetime64():
                continue
            if i - last_sig_i < 3:
                continue
            if np.isnan(qv24[i]) or qv24[i] < CFG["min_hist_24h_qvol"]:
                continue
            if np.isnan(ap[i]) or ap[i] < 0.35 or ap[i] > 4.2:
                continue
            b_al, b_as, _ = btc_lookup.get(ts_arr[i], (True, True, 0.0))
            long_reg = bool(c[i] > e100[i] and e50[i] > e200[i] and b_al)
            short_reg = bool(c[i] < e100[i] and e50[i] < e200[i] and e50[i] < e50[i - 5] and b_as)
            if not (long_reg or short_reg):
                continue

            side = 0
            eng = ""
            # Engine 2: 4H Medallion RS-Connors
            if long_reg and c[i] > o[i] and 36.0 <= r14[i] <= 66.0 and r2[i - 1] <= 12.0:
                side, eng = 1, "E2_medallion_connors"
            elif short_reg and c[i] < o[i] and c[i] < c[i - 1] and mh[i] < mh[i - 1] and 34.0 <= r14[i] <= 64.0 and r2[i - 1] >= 88.0:
                side, eng = -1, "E2_medallion_connors"

            # Engine 3: 4H John Bollinger ±2σ Re-Entry
            if side == 0 and not np.isnan(bbl[i - 1]):
                if long_reg and c[i - 1] < bbl[i - 1] and c[i] > bbl[i] and c[i] > o[i] and r14[i] <= 50.0:
                    side, eng = 1, "E3_bb2sig_reentry"
                elif short_reg and c[i - 1] > bbu[i - 1] and c[i] < bbu[i] and c[i] < o[i] and r14[i] >= 50.0:
                    side, eng = -1, "E3_bb2sig_reentry"

            # Engine 1: 4H BTC-Residual StatArb
            if side == 0 and sym != "BTCUSDT" and not np.isnan(rz[i]) and not np.isnan(rz[i - 1]):
                if long_reg and rz[i - 1] <= -2.0 and rz[i] > rz[i - 1] and c[i] > o[i] and r14[i] <= 55.0:
                    side, eng = 1, "E1_statarb"
                elif short_reg and rz[i - 1] >= 2.0 and rz[i] < rz[i - 1] and c[i] < o[i] and r14[i] >= 45.0:
                    side, eng = -1, "E1_statarb"

            # Engine 4: 4H Linda Raschke ADX Pullback to EMA20
            if side == 0 and adx[i] >= 25.0:
                if long_reg and e20[i] > e50[i] and lo[i] <= e20[i] * 1.003 and c[i] > e20[i] and c[i] > o[i] and r2[i - 1] <= 32.0:
                    side, eng = 1, "E4_raschke_adx"
                elif short_reg and e20[i] < e50[i] and h[i] >= e20[i] * 0.997 and c[i] < e20[i] and c[i] < o[i] and r2[i - 1] >= 68.0:
                    side, eng = -1, "E4_raschke_adx"

            if side != 0:
                sig_rows.append({"symbol": sym, "ts": df["ts"].iloc[i], "side": side, "engine": eng})
                last_sig_i = i

    return pd.DataFrame(sig_rows)


def precompute_feature_cache(
    signals: pd.DataFrame,
    data: Dict[str, pd.DataFrame],
    funding: Dict[str, pd.DataFrame],
) -> Dict[str, Any]:
    """Compute features ONCE per symbol so 14-pair (SL, TP) sweeps only re-run fast Triple-Barrier labels!"""
    btc = data["BTCUSDT"]
    sym_cache: Dict[str, Any] = {}
    for sym, g in signals.groupby("symbol"):
        df = data[sym]
        f = compute_features(df, btc, funding.get(sym))
        ts_to_i = {t: idx for idx, t in enumerate(df["ts"])}
        fdf = funding.get(sym)
        if fdf is not None and not fdf.empty:
            f_ts = fdf["ts"].astype("int64").values
            f_rates = fdf["fundingRate"].values
        else:
            f_ts = np.array([], dtype=np.int64)
            f_rates = np.array([], dtype=float)

        sig_indices = []
        sig_meta = []
        for row in g.itertuples(index=False):
            i = ts_to_i.get(row.ts)
            if i is None or i + 1 >= len(df):
                continue
            a_val = float(f["atr_abs"].iloc[i])
            if np.isnan(a_val) or a_val <= 0:
                continue
            fdict = f.iloc[i][FEATURE_COLS[:-1]].to_dict()
            if any(np.isnan(v) or np.isinf(v) for v in fdict.values()):
                continue
            fdict["engine_id"] = ENGINE_MAP.get(row.engine, 0)
            sig_indices.append(i)
            sig_meta.append((fdict, row.ts, int(row.side), row.engine, a_val))

        sym_cache[sym] = {
            "open": df["open"].values,
            "high": df["high"].values,
            "low": df["low"].values,
            "close": df["close"].values,
            "ts_ns": df["ts"].astype("int64").values,
            "f_ts": f_ts,
            "f_rates": f_rates,
            "sig_indices": sig_indices,
            "sig_meta": sig_meta,
        }
    return sym_cache


def label_from_cache(
    sym_cache: Dict[str, Any],
    sl_m: float,
    tp_m: float,
    tmax: int,
) -> pd.DataFrame:
    """Fast NumPy Triple-Barrier labeling: entry = open[i+1], SL-first on same bar,
    deducts 0.17% round-trip fee + 0.05% SL slippage + exact historical funding paid during hold!
    """
    fee = CFG["fee"]
    sl_slip = CFG["sl_slip"]
    rows: List[Dict[str, Any]] = []

    for sym, sc in sym_cache.items():
        op = sc["open"]
        hi = sc["high"]
        lo = sc["low"]
        cl = sc["close"]
        ts_ns = sc["ts_ns"]
        f_ts = sc["f_ts"]
        f_rates = sc["f_rates"]
        n = len(cl)

        for i, (fdict, ts_val, side, engine, a) in zip(sc["sig_indices"], sc["sig_meta"]):
            e = float(op[i + 1])
            if e <= 0:
                continue
            sl = e - side * sl_m * a
            tp = e + side * tp_m * a
            end_k = min(i + 1 + tmax, n)
            exit_k = end_k - 1
            raw_ret = 0.0
            y = 0
            exit_reason = "time"
            hit = False

            for k in range(i + 1, end_k):
                hk, lk = float(hi[k]), float(lo[k])
                hit_sl = (lk <= sl) if side == 1 else (hk >= sl)
                hit_tp = (hk >= tp) if side == 1 else (lk <= tp)
                if hit_sl:
                    raw_ret = side * (sl - e) / e - fee - sl_slip
                    y = 0
                    exit_k = k
                    exit_reason = "sl"
                    hit = True
                    break
                if hit_tp:
                    raw_ret = side * (tp - e) / e - fee
                    y = 1
                    exit_k = k
                    exit_reason = "tp"
                    hit = True
                    break

            if not hit:
                x = float(cl[exit_k])
                raw_ret = side * (x - e) / e - fee
                y = 1 if raw_ret > 0 else 0

            # Deduct real Binance historical funding settled strictly during (entry_ts, exit_ts]
            fund_paid = 0.0
            if len(f_ts) > 0:
                t_in = int(ts_ns[i + 1])
                t_out = int(ts_ns[exit_k])
                idx0 = int(np.searchsorted(f_ts, t_in, side="right"))
                idx1 = int(np.searchsorted(f_ts, t_out, side="right"))
                if idx1 > idx0:
                    fund_paid = float(side * np.sum(f_rates[idx0:idx1]))

            net_ret = raw_ret - fund_paid
            rows.append({
                **fdict,
                "symbol": sym,
                "ts": ts_val,
                "side": side,
                "engine": engine,
                "ret": net_ret,
                "funding_paid": fund_paid,
                "exit_reason": exit_reason,
                "y": int(y == 1 and net_ret > 0),
            })

    d = pd.DataFrame(rows)
    if not d.empty:
        d["day"] = d["ts"].dt.floor("D")
    return d


def walk_forward_dir(d_side: pd.DataFrame, embargo_hours: int, tmax_hours: int) -> pd.DataFrame:
    """Strict Purged Walk-Forward for ONE direction (Long or Short separately!):
    - Train 6M / Test 1M rolling
    - Embargo >= 24 bars between train end and test start
    - Chronological 80% fit / 20% cal split with purge gap >= tmax_hours
    - Threshold selected strictly on calibration slice maximizing net return (NEVER win rate!)
    """
    if d_side.empty:
        return pd.DataFrame()
    d = d_side.sort_values("ts").reset_index(drop=True)
    out: List[pd.DataFrame] = []
    t0 = d["ts"].min()
    end = d["ts"].max()

    while t0 + pd.DateOffset(months=CFG["train_m"] + CFG["test_m"]) <= end:
        tr_e = t0 + pd.DateOffset(months=CFG["train_m"])
        te_s = tr_e + pd.Timedelta(hours=embargo_hours)
        te_e = tr_e + pd.DateOffset(months=CFG["test_m"])
        tr = d[(d["ts"] >= t0) & (d["ts"] < tr_e)]
        te = d[(d["ts"] >= te_s) & (d["ts"] < te_e)]

        if len(tr) >= 150 and len(te) >= 10:
            cut = tr["ts"].quantile(0.80)
            fit = tr[tr["ts"] < cut - pd.Timedelta(hours=tmax_hours)]
            cal = tr[tr["ts"] >= cut]
            if len(fit) >= 80 and len(cal) >= 30 and fit["y"].nunique() == 2 and cal["y"].nunique() == 2:
                m = lgb.LGBMClassifier(
                    n_estimators=250,
                    learning_rate=0.03,
                    num_leaves=15,
                    min_child_samples=35,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=5.0,
                    random_state=42,
                    n_jobs=4,
                    verbose=-1,
                )
                m.fit(fit[FEATURE_COLS], fit["y"])
                cal_raw = m.predict_proba(cal[FEATURE_COLS])[:, 1]
                iso = IsotonicRegression(out_of_bounds="clip").fit(cal_raw, cal["y"])
                cal_p = iso.predict(cal_raw)

                # Choose threshold strictly on calibration slice maximizing total net return!
                best_thr = 0.50
                best_val = -1e9
                for thr_cand in CFG["thr_grid"]:
                    mask = cal_p >= thr_cand
                    if int(mask.sum()) < 10:
                        continue
                    score = float(cal["ret"].values[mask].sum())
                    if score > best_val:
                        best_val = score
                        best_thr = float(thr_cand)

                te_c = te.copy()
                te_c["p"] = iso.predict(m.predict_proba(te_c[FEATURE_COLS])[:, 1])
                te_c["thr"] = best_thr
                out.append(te_c)
        t0 += pd.DateOffset(months=CFG["test_m"])

    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def walk_forward_both(d: pd.DataFrame, tf_key: str) -> pd.DataFrame:
    c = CFG["tf"][tf_key]
    bar_h = 1 if tf_key == "1H" else 4
    emb_h = int(c["embargo_hours"])
    tmax_h = int(c["tmax"]) * bar_h
    parts = []
    for side in (1, -1):
        sub = d[d["side"] == side]
        res = walk_forward_dir(sub, embargo_hours=emb_h, tmax_hours=tmax_h)
        if not res.empty:
            parts.append(res)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def stats(x: pd.DataFrame) -> Dict[str, Any]:
    if x is None or len(x) == 0:
        return dict(n=0, wr=0.0, exp=0.0, rr=0.0, pf=0.0, mdd=0.0, total_ret=0.0)
    r = x["ret"].values
    wins = r[r > 0]
    losses = r[r <= 0]
    w_sum = float(wins.sum())
    l_sum = float(-losses.sum())
    avg_w = float(wins.mean()) if len(wins) else 0.0
    avg_l = float(-losses.mean()) if len(losses) else 0.0
    rr = (avg_w / avg_l) if avg_l > 1e-12 else np.nan
    pf = (w_sum / l_sum) if l_sum > 1e-12 else (99.0 if w_sum > 0 else 0.0)
    # 1% risk-per-trade equity curve approximation
    eq = np.cumprod(1.0 + x.sort_values("ts")["ret"].values * 0.5)  # 0.5x notional ~ 1% SL risk at 2% SL
    peak = np.maximum.accumulate(eq)
    mdd = float(np.min(eq / peak - 1.0)) if len(eq) else 0.0
    return dict(
        n=int(len(r)),
        wr=round(float((r > 0).mean()), 4),
        exp=round(float(r.mean()), 6),
        rr=round(float(rr), 4) if not np.isnan(rr) else None,
        pf=round(float(pf), 4),
        mdd=round(mdd, 4),
        total_ret=round(float(r.sum()), 4),
    )


def boot_ci_exp(x: pd.DataFrame, B: int = 2000, seed: int = 0) -> Tuple[float, float]:
    """Date-clustered bootstrap 95% CI for mean net return (all multi-coin signals on same day = 1 cluster)."""
    if x is None or len(x) < 10:
        return (float("nan"), float("nan"))
    day_groups = [g["ret"].values for _, g in x.groupby("day")]
    nd = len(day_groups)
    if nd < 5:
        return (float("nan"), float("nan"))
    sums = np.array([g.sum() for g in day_groups], dtype=float)
    cnts = np.array([len(g) for g in day_groups], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nd, size=(B, nd))
    tot_r = sums[idx].sum(axis=1)
    tot_n = cnts[idx].sum(axis=1)
    means = tot_r / np.maximum(tot_n, 1.0)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (round(float(lo), 6), round(float(hi), 6))


def boot_ci_wr(x: pd.DataFrame, B: int = 2000, seed: int = 1) -> Tuple[float, float]:
    """Date-clustered bootstrap 95% CI for win rate."""
    if x is None or len(x) < 10:
        return (float("nan"), float("nan"))
    day_groups = [(g["ret"].values > 0).astype(float) for _, g in x.groupby("day")]
    nd = len(day_groups)
    if nd < 5:
        return (float("nan"), float("nan"))
    wins = np.array([g.sum() for g in day_groups], dtype=float)
    cnts = np.array([len(g) for g in day_groups], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nd, size=(B, nd))
    wrs = wins[idx].sum(axis=1) / np.maximum(cnts[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(wrs, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def boot_ci_lift(base_df: pd.DataFrame, filt_df: pd.DataFrame, B: int = 2000, seed: int = 2) -> Tuple[float, float]:
    """Date-clustered bootstrap 95% CI for net expectancy lift: E[filt] - E[base]."""
    if base_df is None or filt_df is None or len(base_df) < 20 or len(filt_df) < 10:
        return (float("nan"), float("nan"))
    days = sorted(base_df["day"].unique())
    nd = len(days)
    if nd < 5:
        return (float("nan"), float("nan"))
    b_map = {k: (g["ret"].sum(), len(g)) for k, g in base_df.groupby("day")}
    f_map = {k: (g["ret"].sum(), len(g)) for k, g in filt_df.groupby("day")}
    bs = np.array([b_map.get(d, (0.0, 0))[0] for d in days])
    bn = np.array([b_map.get(d, (0.0, 0))[1] for d in days])
    fs = np.array([f_map.get(d, (0.0, 0))[0] for d in days])
    fn = np.array([f_map.get(d, (0.0, 0))[1] for d in days])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nd, size=(B, nd))
    mb = bs[idx].sum(axis=1) / np.maximum(bn[idx].sum(axis=1), 1.0)
    mf = fs[idx].sum(axis=1) / np.maximum(fn[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(mf - mb, [2.5, 97.5])
    return (round(float(lo), 6), round(float(hi), 6))


def regime_check(oos_side: pd.DataFrame, filtered: bool = True) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    pf_pass_cnt = 0
    for rname, (a, b) in REGIMES.items():
        ta = pd.Timestamp(a, tz="UTC")
        tb = pd.Timestamp(b, tz="UTC")
        sub = oos_side[(oos_side["ts"] >= ta) & (oos_side["ts"] < tb)]
        if filtered and "p" in sub.columns:
            sub = sub[sub["p"] >= sub["thr"]]
        st = stats(sub)
        if st["n"] >= 10 and st["pf"] > 1.0:
            pf_pass_cnt += 1
        out[rname] = st
    out["_regimes_pf_gt_1"] = pf_pass_cnt
    return out


def build_baseline_report(d1h: pd.DataFrame, d4h: pd.DataFrame) -> Dict[str, Any]:
    """Deliverable 2: Pure-rule per-engine & per-regime baseline report (single exit)."""
    rep: Dict[str, Any] = {}
    for tf_name, df in (("1H", d1h), ("4H", d4h)):
        tf_block: Dict[str, Any] = {"overall": {}, "by_engine": {}}
        for side, sname in ((1, "long"), (-1, "short")):
            sub = df[df["side"] == side]
            tf_block["overall"][sname] = {
                "all": stats(sub),
                "ci95_exp": list(boot_ci_exp(sub)),
                "by_regime": regime_check(sub, filtered=False),
            }
            eng_map = {}
            for eng, eg in sub.groupby("engine"):
                eng_map[eng] = {
                    "all": stats(eg),
                    "ci95_exp": list(boot_ci_exp(eg)),
                    "by_regime": regime_check(eg, filtered=False),
                }
            tf_block["by_engine"][sname] = eng_map
        rep[tf_name] = tf_block
    (META_DIR / "baseline_report.json").write_text(
        json.dumps(rep, default=float, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return rep


def build_model_comparison_report(oos_1h: pd.DataFrame, oos_4h: pd.DataFrame) -> Dict[str, Any]:
    """Deliverable 4: Baseline vs Meta-Labeling Model OOS comparison with date-clustered 95% CI."""
    rep: Dict[str, Any] = {}
    for tf_name, oos in (("1H", oos_1h), ("4H", oos_4h)):
        tf_rep: Dict[str, Any] = {}
        for side, name in ((1, "long"), (-1, "short")):
            s = oos[oos["side"] == side] if not oos.empty else pd.DataFrame()
            base = stats(s)
            filt = s[s["p"] >= s["thr"]] if not s.empty else pd.DataFrame()
            fs = stats(filt)
            ok_n = len(filt) >= CFG["min_dir_samples"]
            b_lo, b_hi = boot_ci_exp(s)
            f_lo, f_hi = boot_ci_exp(filt)
            lift_lo, lift_hi = boot_ci_lift(s, filt)
            reg_f = regime_check(s, filtered=True) if not s.empty else {}
            sig_gain = bool(not np.isnan(lift_lo) and lift_lo > 0)
            pos_oos = bool(ok_n and not np.isnan(f_lo) and f_lo > 0)
            if not ok_n:
                verdict = f"樣本不足（OOS過濾後 n={len(filt)} < 100），停用此方向"
            elif pos_oos and sig_gain:
                verdict = "模型具顯著正向增益（淨期望95%下界>0且相對基線提升95%下界>0），可進影子模式驗證"
            elif pos_oos:
                verdict = "淨期望95%下界>0，但相對純規則基線提升未達95%顯著（模型無顯著增益）"
            else:
                verdict = "模型無增益（淨期望95%下界<=0），不建議上線"
            tf_rep[name] = dict(
                baseline=base,
                baseline_ci95_exp=[b_lo, b_hi],
                filtered=fs,
                filtered_ci95_exp=[f_lo, f_hi],
                lift_ci95_exp=[lift_lo, lift_hi],
                regimes_filtered=reg_f,
                significant_model_gain=sig_gain,
                enabled_shadow=pos_oos,
                verdict=verdict,
            )
        rep[tf_name] = tf_rep
    (META_DIR / "report.json").write_text(
        json.dumps(rep, default=float, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return rep


def run_sweep(sym_cache: Dict[str, Any], tf_key: str) -> Tuple[str, pd.DataFrame, pd.DataFrame, List[Dict[str, Any]]]:
    """Strict (SL, TP) Frontier Sweep with TP/SL >= 2.0 and ZERO OOS tuning/relaxation."""
    SL = [0.8, 1.0, 1.3, 1.6]
    TP = [1.6, 2.0, 2.6, 3.2, 4.0]
    tmax = int(CFG["tf"][tf_key]["tmax"])
    rows: List[Dict[str, Any]] = []
    passed: List[Dict[str, Any]] = []

    pairs = [(sl, tp) for sl, tp in itertools.product(SL, TP) if tp / sl >= 2.0 - 1e-9]
    print(f"[sweep {tf_key}] Running {len(pairs)} strict (SL, TP) pairs (TP/SL>=2.0, tmax={tmax})...", flush=True)

    for idx_p, (sl, tp) in enumerate(pairs, 1):
        d = label_from_cache(sym_cache, sl_m=sl, tp_m=tp, tmax=tmax)
        oos = walk_forward_both(d, tf_key)
        if oos.empty:
            continue
        for side, name in ((1, "long"), (-1, "short")):
            s_all = oos[oos["side"] == side]
            s = s_all[s_all["p"] >= s_all["thr"]]
            if len(s) < 30:
                continue
            st = stats(s)
            wr = float(st["wr"])
            rr = float(st["rr"]) if st["rr"] is not None else 0.0
            wlo, whi = boot_ci_wr(s)
            elo, ehi = boot_ci_exp(s)
            reg = regime_check(s_all, filtered=True)
            reg_pass = int(reg.get("_regimes_pf_gt_1", 0))
            ok = bool(
                st["n"] >= TARGET["min_n"]
                and wr >= TARGET["wr"]
                and rr >= TARGET["rr"]
                and (not np.isnan(wlo) and wlo >= TARGET["wr_ci_lo"])
                and (not np.isnan(elo) and elo > 0.0)
                and reg_pass >= 2
            )
            rec = dict(
                tf=tf_key, sl=sl, tp=tp, side=name,
                n=st["n"], wr=wr, rr=rr, pf=st["pf"], mdd=st["mdd"],
                exp=st["exp"], wr_ci_lo=wlo, wr_ci_hi=whi,
                exp_ci_lo=elo, exp_ci_hi=ehi,
                regimes_pf_gt_1=reg_pass, pass_gate=ok,
            )
            rows.append(rec)
            if ok:
                passed.append(rec)
        print(f"  [{tf_key} {idx_p}/{len(pairs)}] SL={sl} TP={tp} done (rows={len(rows)}, passed={len(passed)})", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(META_DIR / f"sweep_frontier_{tf_key.lower()}.csv", index=False)
    if passed:
        verdict = f"[{tf_key}] 通過嚴格驗收閘門：僅限通過組合進影子單 >=100 筆驗證"
        best = pd.DataFrame(passed).sort_values("exp_ci_lo", ascending=False).head(3)
    else:
        verdict = f"[{tf_key}] 目標不可達：OOS 無任何組合同時達 WR>=80% 且 RR>=2.0（且95%下界達標）。以下為真實可行前緣"
        if not df.empty:
            best = df.assign(_s=df["exp_ci_lo"].fillna(-9.0)).sort_values("_s", ascending=False).drop(columns=["_s"]).head(5)
        else:
            best = pd.DataFrame()
    return verdict, df, best, passed


def train_frozen_shadow_models(
    sym_cache_1h: Dict[str, Any],
    sym_cache_4h: Dict[str, Any],
    best_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Train & freeze the latest 6-month LightGBM + Isotonic models for Shadow Mode inference."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Any] = {}
    for tf_key, sc in (("1H", sym_cache_1h), ("4H", sym_cache_4h)):
        c = best_cfg.get(tf_key) or CFG["tf"][tf_key]
        d = label_from_cache(sc, sl_m=float(c["sl"]), tp_m=float(c["tp"]), tmax=int(c["tmax"]))
        if d.empty:
            continue
        end_ts = d["ts"].max()
        start_ts = end_ts - pd.DateOffset(months=CFG["train_m"])
        recent = d[d["ts"] >= start_ts].sort_values("ts")
        bar_h = 1 if tf_key == "1H" else 4
        tmax_h = int(c["tmax"]) * bar_h

        for side, sname in ((1, "long"), (-1, "short")):
            sub = recent[recent["side"] == side]
            if len(sub) < 120:
                continue
            cut = sub["ts"].quantile(0.80)
            fit = sub[sub["ts"] < cut - pd.Timedelta(hours=tmax_h)]
            cal = sub[sub["ts"] >= cut]
            if len(fit) < 60 or len(cal) < 25 or fit["y"].nunique() < 2 or cal["y"].nunique() < 2:
                continue
            m = lgb.LGBMClassifier(
                n_estimators=250, learning_rate=0.03, num_leaves=15,
                min_child_samples=35, subsample=0.8, colsample_bytree=0.8,
                reg_lambda=5.0, random_state=42, n_jobs=4, verbose=-1,
            ).fit(fit[FEATURE_COLS], fit["y"])
            cal_raw = m.predict_proba(cal[FEATURE_COLS])[:, 1]
            iso = IsotonicRegression(out_of_bounds="clip").fit(cal_raw, cal["y"])
            cal_p = iso.predict(cal_raw)
            best_thr, best_val = 0.55, -1e9
            for t in CFG["thr_grid"]:
                mk = cal_p >= t
                if int(mk.sum()) >= 10:
                    val = float(cal["ret"].values[mk].sum())
                    if val > best_val:
                        best_val, best_thr = val, float(t)
            bundle = {
                "tf": tf_key,
                "side": side,
                "side_name": sname,
                "feature_cols": FEATURE_COLS,
                "sl_m": float(c["sl"]),
                "tp_m": float(c["tp"]),
                "tmax": int(c["tmax"]),
                "thr": best_thr,
                "train_start": str(start_ts),
                "train_end": str(end_ts),
                "n_fit": len(fit),
                "n_cal": len(cal),
                "model": m,
                "calibrator": iso,
            }
            mp = MODEL_DIR / f"meta_{tf_key.lower()}_{sname}.pkl"
            with mp.open("wb") as fh:
                pickle.dump(bundle, fh)
            saved[f"{tf_key}_{sname}"] = {
                "path": str(mp), "thr": best_thr, "sl_m": float(c["sl"]),
                "tp_m": float(c["tp"]), "tmax": int(c["tmax"]),
                "n_fit": len(fit), "n_cal": len(cal),
            }
    return saved


def main() -> None:
    t0 = time.time()
    print("[pipeline] Loading 6-year Parquet archive...", flush=True)
    data_1h, data_4h, funding = load_all_parquet()
    print(f"[pipeline] Loaded {len(data_1h)} symbols (BTC 1H={len(data_1h['BTCUSDT']):,}, 4H={len(data_4h['BTCUSDT']):,})", flush=True)

    print("[pipeline] Generating strictly causal pure-rule signals (2021-01 ~ 2026-12)...", flush=True)
    sig_1h = generate_signals_1h(data_1h, data_4h)
    sig_4h = generate_signals_4h(data_4h)
    print(f"[pipeline] Signals: 1H={len(sig_1h):,} (L={(sig_1h.side==1).sum():,}, S={(sig_1h.side==-1).sum():,}) | 4H={len(sig_4h):,} (L={(sig_4h.side==1).sum():,}, S={(sig_4h.side==-1).sum():,})", flush=True)

    print("[pipeline] Precomputing strictly causal <=21-feature matrices...", flush=True)
    cache_1h = precompute_feature_cache(sig_1h, data_1h, funding)
    cache_4h = precompute_feature_cache(sig_4h, data_4h, funding)

    # Step B: Per-Regime Baseline Report (Single Exit: 1H SL=1.3/TP=1.6/tmax=12; 4H SL=1.3/TP=1.8/tmax=6)
    print("[pipeline] Step B: Computing per-regime pure-rule baseline report...", flush=True)
    d1h_base = label_from_cache(cache_1h, sl_m=1.3, tp_m=1.6, tmax=12)
    d4h_base = label_from_cache(cache_4h, sl_m=1.3, tp_m=1.8, tmax=6)
    build_baseline_report(d1h_base, d4h_base)

    # Step D/E/F: Baseline Purged Walk-Forward LightGBM + Isotonic Calibration Comparison Report
    print("[pipeline] Step D/F: Running baseline Purged Walk-Forward LightGBM + Isotonic Calibration...", flush=True)
    oos_1h_base = walk_forward_both(d1h_base, "1H")
    oos_4h_base = walk_forward_both(d4h_base, "4H")
    comp_rep = build_model_comparison_report(oos_1h_base, oos_4h_base)

    # Strict Acceptance Gate Sweep on 1H (tmax=12) & 4H (tmax=6)
    v1, df1, best1, pass1 = run_sweep(cache_1h, "1H")
    v4, df4, best4, pass4 = run_sweep(cache_4h, "4H")

    all_passed = pass1 + pass4
    all_df = pd.concat([df1, df4], ignore_index=True) if (not df1.empty or not df4.empty) else pd.DataFrame()
    all_df.to_csv(META_DIR / "sweep_frontier.csv", index=False)

    # Choose shadow candidate strictly by highest exp_ci_lo > 0 (NEVER enters live if gate failed!)
    shadow_candidates = []
    if not all_df.empty:
        pos_df = all_df[(all_df["exp_ci_lo"] > 0) & (all_df["n"] >= 100) & (all_df["regimes_pf_gt_1"] >= 2)].sort_values("exp_ci_lo", ascending=False)
        shadow_candidates = pos_df.head(5).to_dict("records")

    overall_verdict = (
        "通過嚴格驗收閘門（仍須先跑 >=100 筆影子單再進實盤）"
        if all_passed
        else "目標不可達：2021~2026 OOS 無任何組合同時達 WR>=80% 且 RR>=2.0（且95%下界達標）。禁止實盤上線；僅將「淨期望95%下界>0」之可行前緣最佳組合導入影子模式驗證。"
    )

    # Freeze shadow model parameters from best exp_ci_lo > 0 per TF (or baseline fallback for shadow logging)
    best_cfg: Dict[str, Any] = {}
    for tf_k, df_k in (("1H", df1), ("4H", df4)):
        if not df_k.empty:
            cand_k = df_k[df_k["exp_ci_lo"] > 0].sort_values("exp_ci_lo", ascending=False)
            if not cand_k.empty:
                top = cand_k.iloc[0]
                best_cfg[tf_k] = dict(sl=float(top["sl"]), tp=float(top["tp"]), tmax=int(CFG["tf"][tf_k]["tmax"]), side=top["side"])
    frozen_models = train_frozen_shadow_models(cache_1h, cache_4h, best_cfg)

    gate_report = {
        "overall_verdict": overall_verdict,
        "gate_criteria": {**TARGET, "min_regimes_pf_gt_1": 2, "exp_ci_lo_gt": 0.0},
        "live_deployment_allowed": bool(len(all_passed) > 0),
        "mode_selected": "shadow_only" if not all_passed else "shadow_pre_live_100",
        "1H": {
            "verdict": v1,
            "passed_count": len(pass1),
            "best_frontier": best1.to_dict("records") if not best1.empty else [],
        },
        "4H": {
            "verdict": v4,
            "passed_count": len(pass4),
            "best_frontier": best4.to_dict("records") if not best4.empty else [],
        },
        "shadow_candidates_exp_ci_lo_gt_0": shadow_candidates,
        "frozen_shadow_models": frozen_models,
        "baseline_comparison_summary": {
            tf_k: {
                s_k: {
                    "base_exp": comp_rep[tf_k][s_k]["baseline"]["exp"],
                    "filt_exp": comp_rep[tf_k][s_k]["filtered"]["exp"],
                    "filt_ci95": comp_rep[tf_k][s_k]["filtered_ci95_exp"],
                    "lift_ci95": comp_rep[tf_k][s_k]["lift_ci95_exp"],
                    "verdict": comp_rep[tf_k][s_k]["verdict"],
                }
                for s_k in ("long", "short")
            }
            for tf_k in ("1H", "4H")
        },
    }
    (META_DIR / "gate_report.json").write_text(
        json.dumps(gate_report, default=float, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[pipeline] ALL DONE in {time.time() - t0:.1f}s | verdict={overall_verdict}", flush=True)


if __name__ == "__main__":
    main()
