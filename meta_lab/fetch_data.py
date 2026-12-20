"""Deliverable 1a: Point-in-Time Historical Binance USDT-M Perpetuals Dataset Builder (2021-01 ~ 2026-12).

Uses Binance's official public AWS S3/CloudFront bulk archive (https://data.binance.vision) for
2020-12 ~ 2026-11 (ZERO REST API weight/rate-limits!) + 1 single REST call per symbol for the
current month (2026-12).

Universe: 30 Binance USDT-M Perpetuals ALL onboarded BEFORE 2021-01-01 (anti-survivorship mix
of majors + 2021 secular drawdown/legacy coins).
Saves compressed Parquet files to D:\\crypto-lab\\data\\meta_parquet\\.
"""
from __future__ import annotations

import concurrent.futures
import datetime
import io
import json
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "meta_parquet"
KLINES_DIR = OUT_DIR / "klines_1h"
FUNDING_DIR = OUT_DIR / "funding"

PRE_2021_UNIVERSE: List[str] = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "SOLUSDT", "DOGEUSDT",
    "ADAUSDT", "LINKUSDT", "LTCUSDT", "BCHUSDT", "TRXUSDT", "AVAXUSDT",
    "DOTUSDT", "ATOMUSDT", "UNIUSDT", "AAVEUSDT", "FILUSDT", "NEARUSDT",
    "ETCUSDT", "XLMUSDT", "ALGOUSDT", "VETUSDT", "THETAUSDT", "SUSHIUSDT",
    "COMPUSDT", "CRVUSDT", "ZECUSDT", "XTZUSDT", "NEOUSDT", "QTUMUSDT",
]

START_UTC = datetime.datetime(2020, 12, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)


def _month_list(end_dt: datetime.datetime) -> List[str]:
    """Generate YYYY-MM strings from 2020-12 up to the month BEFORE end_dt."""
    out: List[str] = []
    y, m = 2020, 12
    while (y, m) < (end_dt.year, end_dt.month):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def _download_vision_csv(client: httpx.Client, url: str) -> List[List[str]]:
    for attempt in range(3):
        try:
            r = client.get(url)
            if r.status_code == 404:
                return []
            if r.status_code == 200:
                with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                    name = zf.namelist()[0]
                    raw = zf.read(name).decode("utf-8", errors="ignore")
                rows = []
                for ln in raw.splitlines():
                    if not ln:
                        continue
                    parts = ln.split(",")
                    if parts and parts[0].strip().isdigit():
                        rows.append(parts)
                return rows
            time.sleep(0.5 * (attempt + 1))
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return []


def fetch_symbol_1h(sym: str, months: List[str], cur_month_start_ms: int, end_ms: int, force: bool = False) -> Tuple[str, int]:
    out_p = KLINES_DIR / f"{sym}.parquet"
    if out_p.exists() and not force:
        df_ex = pd.read_parquet(out_p, columns=["open_time"])
        if len(df_ex) >= 48000:
            return sym, len(df_ex)

    rows: List[List[str]] = []
    urls = [
        f"https://data.binance.vision/data/futures/um/monthly/klines/{sym}/1h/{sym}-1h-{ym}.zip"
        for ym in months
    ]
    with httpx.Client(timeout=20.0, limits=httpx.Limits(max_connections=12, max_keepalive_connections=12)) as client:
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            for batch in ex.map(lambda u: _download_vision_csv(client, u), urls):
                rows.extend(batch)
        # Fetch current incomplete month via 1 lightweight REST call
        try:
            r = client.get(
                "https://fapi.binance.com/fapi/v1/klines",
                params={"symbol": sym, "interval": "1h", "startTime": cur_month_start_ms, "endTime": end_ms, "limit": 1000},
            )
            if r.status_code == 200 and isinstance(r.json(), list):
                for b in r.json():
                    rows.append([str(x) for x in b])
        except Exception:
            pass

    if not rows:
        return sym, 0

    df = pd.DataFrame(
        [r[:12] for r in rows],
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_vol", "trades", "taker_buy_vol", "taker_buy_qvol", "ignore",
        ],
    )
    df["open_time"] = df["open_time"].astype("int64")
    df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume", "quote_vol", "taker_buy_vol", "taker_buy_qvol"):
        df[col] = df[col].astype("float64")
    df["trades"] = df["trades"].astype("float64").astype("int64")
    df["ts"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df[["ts", "open_time", "open", "high", "low", "close", "volume", "quote_vol", "trades", "taker_buy_qvol"]]
    KLINES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_p, index=False, compression="snappy")
    return sym, len(df)


def fetch_symbol_funding(sym: str, months: List[str], cur_month_start_ms: int, end_ms: int, force: bool = False) -> Tuple[str, int]:
    out_p = FUNDING_DIR / f"{sym}.parquet"
    if out_p.exists() and not force:
        df_ex = pd.read_parquet(out_p, columns=["fundingTime"])
        if len(df_ex) >= 5500:
            return sym, len(df_ex)

    rows: List[Tuple[int, float]] = []
    urls = [
        f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{ym}.zip"
        for ym in months
    ]
    with httpx.Client(timeout=20.0, limits=httpx.Limits(max_connections=12, max_keepalive_connections=12)) as client:
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            for batch in ex.map(lambda u: _download_vision_csv(client, u), urls):
                for parts in batch:
                    if len(parts) >= 3:
                        try:
                            rows.append((int(parts[0]), float(parts[2])))
                        except ValueError:
                            pass
        # Fetch current incomplete month funding via 1 REST call
        try:
            r = client.get(
                "https://fapi.binance.com/fapi/v1/fundingRate",
                params={"symbol": sym, "startTime": cur_month_start_ms, "endTime": end_ms, "limit": 200},
            )
            if r.status_code == 200 and isinstance(r.json(), list):
                for it in r.json():
                    rows.append((int(it["fundingTime"]), float(it["fundingRate"])))
        except Exception:
            pass

    if not rows:
        return sym, 0

    df = pd.DataFrame(rows, columns=["fundingTime", "fundingRate"])
    df = df.drop_duplicates(subset=["fundingTime"]).sort_values("fundingTime").reset_index(drop=True)
    df["ts"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True)
    df = df[["ts", "fundingTime", "fundingRate"]]
    FUNDING_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_p, index=False, compression="snappy")
    return sym, len(df)


def main(force: bool = False) -> None:
    t0 = time.time()
    end_ms = int(time.time() * 1000)
    try:
        r_srv = httpx.get("https://fapi.binance.com/fapi/v1/time", timeout=6.0)
        if r_srv.status_code == 200 and "serverTime" in r_srv.json():
            end_ms = int(r_srv.json()["serverTime"])
    except Exception:
        pass
    end_dt = datetime.datetime.fromtimestamp(end_ms / 1000, datetime.timezone.utc)
    cur_month_start = datetime.datetime(end_dt.year, end_dt.month, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)
    cur_month_start_ms = int(cur_month_start.timestamp() * 1000)
    months = _month_list(end_dt)

    print(f"[fetch_data] Downloading {len(PRE_2021_UNIVERSE)} pre-2021 perpetuals ({len(months)} months Vision + {end_dt.strftime('%Y-%m')} REST)", flush=True)

    k_counts: Dict[str, int] = {}
    f_counts: Dict[str, int] = {}

    for sym in PRE_2021_UNIVERSE:
        _, kc = fetch_symbol_1h(sym, months, cur_month_start_ms, end_ms, force=force)
        _, fc = fetch_symbol_funding(sym, months, cur_month_start_ms, end_ms, force=force)
        k_counts[sym] = kc
        f_counts[sym] = fc
        print(f"  {sym:<10} 1H={kc:>6,} | funding={fc:>5,}", flush=True)

    manifest = {
        "generated_utc": end_dt.isoformat(),
        "start_utc": START_UTC.isoformat(),
        "months_downloaded": months,
        "symbols": PRE_2021_UNIVERSE,
        "klines_1h_counts": k_counts,
        "funding_counts": f_counts,
        "oi_note": "Binance REST openInterestHist retains only 30d and data.binance.vision lacks monthly metrics archives (404); 6Y historical features use 100% real fundingRate + real kline quote_vol/taker_buy_qvol order-flow proxies without synthetic OI.",
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[fetch_data] DONE in {time.time() - t0:.1f}s | total_1h_bars={sum(k_counts.values()):,} | total_funding={sum(f_counts.values()):,}", flush=True)


if __name__ == "__main__":
    main()
