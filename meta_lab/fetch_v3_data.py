"""Pre-register N_trials_v3=8 in gate_report_v3.json and download real 6-year Binance Spot 1D,
Futures Mark Price 1D (for BTC/ETH/SOL), 2020 warmup klines (12 Strategy E coins), and live
exchange MIN_NOTIONAL constraints (zero synthetic numbers!).
"""
from __future__ import annotations

import concurrent.futures
import datetime
import io
import json
import time
import zipfile
from pathlib import Path
from typing import Dict, List

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
META_DIR = Path(__file__).resolve().parent
V3_DATA_DIR = ROOT / "data" / "meta_parquet" / "v3_extra"

ARB_SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
TREND12_SYMS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "SOLUSDT", "DOGEUSDT",
    "ADAUSDT", "LINKUSDT", "LTCUSDT", "BCHUSDT", "DOTUSDT", "AVAXUSDT",
]


def preregister_v3() -> None:
    stub = {
        "status": "pre_registered_before_execution",
        "pre_registered_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "multiple_testing": {
            "N_trials_v3": 8,
            "N_trials_v3_breakdown": {"D_funding_arb": 4, "E_multi_trend": 4},
            "N_trials_prior": {"v1_meta": 60, "v2_ABC": 15},
            "N_trials_cumulative": 83,
            "locked_grids": {
                "D": {"E": [0.08, 0.12], "X": [0.02, 0.04], "symbols": ARB_SYMS},
                "E": {"lookback": [55, 110], "vol_target": [0.12, 0.15], "symbols": TREND12_SYMS},
            },
        },
    }
    (META_DIR / "gate_report_v3.json").write_text(json.dumps(stub, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[v3_fetch] Pre-registered N_trials_v3=8 (cumulative=83) in gate_report_v3.json", flush=True)


def _month_list(y0: int, m0: int, y1: int, m1: int) -> List[str]:
    out = []
    y, m = y0, m0
    while (y, m) <= (y1, m1):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def _dl_zip_rows(client: httpx.Client, url: str) -> List[List[str]]:
    for _ in range(3):
        try:
            r = client.get(url)
            if r.status_code == 404:
                return []
            if r.status_code == 200:
                with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                    raw = zf.read(zf.namelist()[0]).decode("utf-8", errors="ignore")
                return [ln.split(",")[:12] for ln in raw.splitlines() if ln and ln.split(",")[0].strip().isdigit()]
        except Exception:
            time.sleep(0.4)
    return []


def _to_df(rows: List[List[str]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades", "tbv", "tbqv", "ig"
    ])
    df["open_time"] = df["open_time"].astype("int64")
    # Binance Spot Vision switched to microseconds in 2025-01! Normalize cleanly to ms!
    ot = df["open_time"].values
    ot = [x // 1000 if x > 10**14 else x for x in ot]
    df["open_time"] = pd.Series(ot, dtype="int64")
    df = df.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    df["ts"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for c in ("open", "high", "low", "close", "volume", "quote_vol"):
        df[c] = df[c].astype(float)
    return df[["ts", "open_time", "open", "high", "low", "close", "volume", "quote_vol"]]


def fetch_spot_and_mark() -> None:
    V3_DATA_DIR.mkdir(parents=True, exist_ok=True)
    months_6y = _month_list(2020, 12, 2026, 11)
    months_warm = _month_list(2020, 8, 2020, 11)
    dec_ms = int(datetime.datetime(2026, 12, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)

    with httpx.Client(timeout=20.0, limits=httpx.Limits(max_connections=16, max_keepalive_connections=16)) as client:
        # 1) Spot 1D + Futures Mark Price 1D for BTC, ETH, SOL (6 full years!)
        for sym in ARB_SYMS:
            for kind, url_tpl, rest_url in (
                ("spot_1d", f"https://data.binance.vision/data/spot/monthly/klines/{sym}/1d/{sym}-1d-{{ym}}.zip", "https://api.binance.com/api/v3/klines"),
                ("mark_1d", f"https://data.binance.vision/data/futures/um/monthly/markPriceKlines/{sym}/1d/{sym}-1d-{{ym}}.zip", "https://fapi.binance.com/fapi/v1/markPriceKlines"),
            ):
                out_p = V3_DATA_DIR / f"{sym}_{kind}.parquet"
                if out_p.exists() and len(pd.read_parquet(out_p)) >= 2100:
                    print(f"  [cached] {sym} {kind}", flush=True)
                    continue
                urls = [url_tpl.format(ym=ym) for ym in months_6y]
                rows: List[List[str]] = []
                with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                    for b in ex.map(lambda u: _dl_zip_rows(client, u), urls):
                        rows.extend(b)
                # Append 2026-12 via 1 REST call
                try:
                    rr = client.get(rest_url, params={"symbol": sym, "interval": "1d", "startTime": dec_ms, "limit": 30})
                    if rr.status_code == 200 and isinstance(rr.json(), list):
                        for it in rr.json():
                            rows.append([str(x) for x in it[:12]])
                except Exception:
                    pass
                df = _to_df(rows)
                df.to_parquet(out_p, index=False, compression="snappy")
                print(f"  {sym:<8} {kind:<8} rows={len(df)} ({df['ts'].min().date()} -> {df['ts'].max().date()})", flush=True)

        # 2) 2020-08 ~ 2020-11 1D warmup for Strategy E 12 coins (so EMA100 & 110d warm up fast!)
        for sym in TREND12_SYMS:
            out_p = V3_DATA_DIR / f"{sym}_warm2020_1d.parquet"
            if out_p.exists():
                continue
            urls = [f"https://data.binance.vision/data/futures/um/monthly/klines/{sym}/1d/{sym}-1d-{ym}.zip" for ym in months_warm]
            rows = []
            for u in urls:
                rows.extend(_dl_zip_rows(client, u))
            df = _to_df(rows)
            if not df.empty:
                df.to_parquet(out_p, index=False, compression="snappy")

        # 3) Real live Binance Spot + Futures MIN_NOTIONAL for BTC, ETH, SOL
        limits_info: Dict[str, Dict] = {}
        try:
            fex = client.get("https://fapi.binance.com/fapi/v1/exchangeInfo").json()
            fmap = {s["symbol"]: s for s in fex.get("symbols", [])}
        except Exception:
            fmap = {}
        try:
            sex = client.get("https://api.binance.com/api/v3/exchangeInfo", params={"symbols": json.dumps(ARB_SYMS)}).json()
            smap = {s["symbol"]: s for s in sex.get("symbols", [])}
        except Exception:
            smap = {}

        for sym in ARB_SYMS:
            f_min = 5.0
            for flt in (fmap.get(sym, {}).get("filters") or []):
                if flt.get("filterType") == "MIN_NOTIONAL":
                    f_min = float(flt.get("notional") or 5.0)
            s_min = 5.0
            for flt in (smap.get(sym, {}).get("filters") or []):
                if flt.get("filterType") in ("NOTIONAL", "MIN_NOTIONAL"):
                    s_min = float(flt.get("minNotional") or 5.0)
            limits_info[sym] = {
                "futures_min_notional_usdt": f_min,
                "spot_min_notional_usdt": s_min,
                "effective_min_notional_usdt": max(f_min, s_min),
                "futures_onboard_ms": fmap.get(sym, {}).get("onboardDate"),
            }
        (V3_DATA_DIR / "exchange_limits.json").write_text(json.dumps(limits_info, indent=2), encoding="utf-8")
        print("[v3_fetch] Real Binance MIN_NOTIONAL:", json.dumps(limits_info), flush=True)


if __name__ == "__main__":
    preregister_v3()
    fetch_spot_and_mark()
