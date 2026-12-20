import time
from typing import Any, Dict, List, Optional, Tuple
import httpx
import pandas as pd
import yfinance as yf

# Cache for Binance USDT symbols & large paginated backtest histories (5-min TTL)
_CRYPTO_SYMBOLS_CACHE: Dict[str, Any] = {"ts": 0.0, "symbols": []}
_LARGE_OHLCV_CACHE: Dict[Tuple[str, str, int], Tuple[float, pd.DataFrame]] = {}

POPULAR_US_STOCKS = [
    {"symbol": "NVDA", "name": "NVIDIA 輝達"},
    {"symbol": "AAPL", "name": "Apple 蘋果"},
    {"symbol": "MSFT", "name": "Microsoft 微軟"},
    {"symbol": "TSLA", "name": "Tesla 特斯拉"},
    {"symbol": "AMZN", "name": "Amazon 亞馬遜"},
    {"symbol": "GOOGL", "name": "Alphabet 谷歌"},
    {"symbol": "META", "name": "Meta 臉書"},
    {"symbol": "AMD", "name": "AMD 超微"},
    {"symbol": "AVGO", "name": "Broadcom 博通"},
    {"symbol": "TSM", "name": "TSMC 台積電ADR"},
    {"symbol": "INTC", "name": "Intel 英特爾"},
    {"symbol": "MU", "name": "Micron 美光"},
    {"symbol": "QCOM", "name": "Qualcomm 高通"},
    {"symbol": "ARM", "name": "ARM 安謀"},
    {"symbol": "SMCI", "name": "Super Micro 美超微"},
    {"symbol": "PLTR", "name": "Palantir 帕蘭泰爾"},
    {"symbol": "NFLX", "name": "Netflix 網飛"},
    {"symbol": "ORCL", "name": "Oracle 甲骨文"},
    {"symbol": "CRM", "name": "Salesforce"},
    {"symbol": "ADBE", "name": "Adobe"},
    {"symbol": "COIN", "name": "Coinbase 加密交易所"},
    {"symbol": "MSTR", "name": "MicroStrategy 微策略"},
    {"symbol": "HOOD", "name": "Robinhood"},
    {"symbol": "JPM", "name": "JPMorgan 摩根大通"},
    {"symbol": "BAC", "name": "Bank of America 美銀"},
    {"symbol": "GS", "name": "Goldman Sachs 高盛"},
    {"symbol": "V", "name": "Visa"},
    {"symbol": "MA", "name": "Mastercard"},
    {"symbol": "BRK-B", "name": "Berkshire 波克夏B"},
    {"symbol": "WMT", "name": "Walmart 沃爾瑪"},
    {"symbol": "COST", "name": "Costco 好市多"},
    {"symbol": "KO", "name": "Coca-Cola 可口可樂"},
    {"symbol": "PEP", "name": "PepsiCo 百事"},
    {"symbol": "DIS", "name": "Disney 迪士尼"},
    {"symbol": "MCD", "name": "McDonald's 麥當勞"},
    {"symbol": "LLY", "name": "Eli Lilly 禮來"},
    {"symbol": "UNH", "name": "UnitedHealth 聯合健康"},
    {"symbol": "XOM", "name": "ExxonMobil 埃克森美孚"},
    {"symbol": "BA", "name": "Boeing 波音"},
    {"symbol": "SPY", "name": "S&P 500 ETF"},
    {"symbol": "QQQ", "name": "Nasdaq 100 ETF"},
    {"symbol": "DIA", "name": "道瓊工業 ETF"},
    {"symbol": "IWM", "name": "羅素 2000 ETF"},
    {"symbol": "SOXX", "name": "費城半導體 ETF"},
    {"symbol": "TQQQ", "name": "納斯達克 3倍做多"},
    {"symbol": "SQQQ", "name": "納斯達克 3倍做空"},
    {"symbol": "TLT", "name": "20年期美債 ETF"},
    {"symbol": "GLD", "name": "黃金 ETF"},
    {"symbol": "SLV", "name": "白銀 ETF"},
]

POPULAR_TW_STOCKS = [
    {"symbol": "2330.TW", "name": "台積電"},
    {"symbol": "2317.TW", "name": "鴻海"},
    {"symbol": "2454.TW", "name": "聯發科"},
    {"symbol": "2308.TW", "name": "台達電"},
    {"symbol": "2382.TW", "name": "廣達"},
    {"symbol": "3231.TW", "name": "緯創"},
    {"symbol": "6669.TW", "name": "緯穎"},
    {"symbol": "2376.TW", "name": "技嘉"},
    {"symbol": "2357.TW", "name": "華碩"},
    {"symbol": "2356.TW", "name": "英業達"},
    {"symbol": "2303.TW", "name": "聯電"},
    {"symbol": "3711.TW", "name": "日月光投控"},
    {"symbol": "3008.TW", "name": "大立光"},
    {"symbol": "2345.TW", "name": "智邦"},
    {"symbol": "3017.TW", "name": "奇鋐"},
    {"symbol": "3324.TWO", "name": "雙鴻"},
    {"symbol": "2327.TW", "name": "國巨"},
    {"symbol": "2395.TW", "name": "研華"},
    {"symbol": "2301.TW", "name": "光寶科"},
    {"symbol": "3034.TW", "name": "聯詠"},
    {"symbol": "2379.TW", "name": "瑞昱"},
    {"symbol": "2408.TW", "name": "南亞科"},
    {"symbol": "2603.TW", "name": "長榮"},
    {"symbol": "2609.TW", "name": "陽明"},
    {"symbol": "2615.TW", "name": "萬海"},
    {"symbol": "2618.TW", "name": "長榮航"},
    {"symbol": "2610.TW", "name": "華航"},
    {"symbol": "1519.TW", "name": "華城"},
    {"symbol": "1513.TW", "name": "中興電"},
    {"symbol": "1503.TW", "name": "士電"},
    {"symbol": "2881.TW", "name": "富邦金"},
    {"symbol": "2882.TW", "name": "國泰金"},
    {"symbol": "2891.TW", "name": "中信金"},
    {"symbol": "2886.TW", "name": "兆豐金"},
    {"symbol": "2884.TW", "name": "玉山金"},
    {"symbol": "2892.TW", "name": "第一金"},
    {"symbol": "5880.TW", "name": "合庫金"},
    {"symbol": "2885.TW", "name": "元大金"},
    {"symbol": "2412.TW", "name": "中華電"},
    {"symbol": "2002.TW", "name": "中鋼"},
    {"symbol": "1216.TW", "name": "統一"},
    {"symbol": "0050.TW", "name": "元大台灣50"},
    {"symbol": "006208.TW", "name": "富邦台50"},
    {"symbol": "0056.TW", "name": "元大高股息"},
    {"symbol": "00878.TW", "name": "國泰永續高股息"},
    {"symbol": "00919.TW", "name": "群益台灣精選高息"},
    {"symbol": "00929.TW", "name": "復華台灣科技優息"},
    {"symbol": "00940.TW", "name": "元大台灣價值高息"},
    {"symbol": "00713.TW", "name": "元大台灣高息低波"},
    {"symbol": "00679B.TWO", "name": "元大美債20年"},
    {"symbol": "00687B.TWO", "name": "國泰20年美債"},
]

POPULAR_CRYPTO = [
    {"symbol": "BTCUSDT", "name": "Bitcoin"},
    {"symbol": "ETHUSDT", "name": "Ethereum"},
    {"symbol": "SOLUSDT", "name": "Solana"},
    {"symbol": "BNBUSDT", "name": "BNB"},
    {"symbol": "XRPUSDT", "name": "XRP"},
    {"symbol": "DOGEUSDT", "name": "Dogecoin"},
    {"symbol": "ADAUSDT", "name": "Cardano"},
    {"symbol": "AVAXUSDT", "name": "Avalanche"},
    {"symbol": "LINKUSDT", "name": "Chainlink"},
    {"symbol": "SUIUSDT", "name": "Sui"},
]


def _binance_get(path: str, params: Optional[Dict[str, Any]] = None, timeout: float = 8.0):
    """Try Binance public data mirror first (works on US cloud hosts like Render), fallback to api.binance.com."""
    last_err = None
    with httpx.Client(timeout=timeout) as client:
        for base in ("https://data-api.binance.vision", "https://api.binance.com"):
            try:
                r = client.get(f"{base}{path}", params=params)
                if r.status_code == 200:
                    return r.json()
                last_err = ValueError(f"HTTP {r.status_code}")
            except Exception as e:
                last_err = e
    raise last_err or ValueError("Binance API unavailable")


def get_crypto_symbols(query: str = "") -> List[Dict[str, str]]:
    now = time.time()
    if not _CRYPTO_SYMBOLS_CACHE["symbols"] or now - _CRYPTO_SYMBOLS_CACHE["ts"] > 3600:
        try:
            data = _binance_get("/api/v3/exchangeInfo", timeout=8.0)
            syms = [
                {"symbol": s["symbol"], "name": f"{s['baseAsset']}/{s['quoteAsset']}"}
                for s in data.get("symbols", [])
                if s.get("status") == "TRADING" and s.get("quoteAsset") == "USDT"
            ]
            if syms:
                _CRYPTO_SYMBOLS_CACHE["symbols"] = syms
                _CRYPTO_SYMBOLS_CACHE["ts"] = now
        except Exception:
            if not _CRYPTO_SYMBOLS_CACHE["symbols"]:
                _CRYPTO_SYMBOLS_CACHE["symbols"] = POPULAR_CRYPTO

    syms = _CRYPTO_SYMBOLS_CACHE["symbols"]
    if not query:
        # Put popular ones first, then ALL remaining Binance USDT pairs
        pop_set = {p["symbol"] for p in POPULAR_CRYPTO}
        rest = [s for s in syms if s["symbol"] not in pop_set]
        return POPULAR_CRYPTO + rest

    q = query.strip().upper()
    return [s for s in syms if q in s["symbol"] or q in s["name"].upper()][:100]


def get_symbols(market: str, query: str = "") -> List[Dict[str, str]]:
    if market == "crypto":
        return get_crypto_symbols(query)
    base = POPULAR_US_STOCKS if market == "us" else POPULAR_TW_STOCKS
    if not query:
        return base
    q = query.strip().upper()
    matched = [s for s in base if q in s["symbol"].upper() or q in s["name"].upper()]
    if not matched:
        # Allow arbitrary user input
        sym = normalize_symbol(market, query)
        matched = [{"symbol": sym, "name": "自訂代碼"}]
    return matched


def normalize_symbol(market: str, symbol: str) -> str:
    s = symbol.strip().upper()
    if market == "crypto":
        s = s.replace("/", "").replace("-", "")
        if not s.endswith("USDT") and not s.endswith("USD"):
            s = s + "USDT"
        return s
    if market == "tw":
        if not s.endswith(".TW") and not s.endswith(".TWO"):
            s = s + ".TW"
        return s
    return s


def to_tradingview_symbol(market: str, symbol: str) -> str:
    s = normalize_symbol(market, symbol)
    if market == "crypto":
        return f"BINANCE:{s}"
    if market == "tw":
        code = s.replace(".TWO", "").replace(".TW", "")
        return f"TWSE:{code}"
    return s


def _fetch_binance_ohlcv(symbol: str, interval: str, limit: int = 300) -> pd.DataFrame:
    iv_map = {"5m": "5m", "15m": "15m", "30m": "30m", "45m": "15m", "1h": "1h", "4h": "4h", "1d": "1d", "1wk": "1w"}
    b_iv = iv_map.get(interval, "1h")
    limit = max(1, min(10000, int(limit or 300)))
    cache_key = (symbol, interval, limit)
    if limit >= 1500:
        cached = _LARGE_OHLCV_CACHE.get(cache_key)
        if cached and (time.time() - cached[0] < 300.0):
            return cached[1].copy()

    need = min(limit * 3, 30000) if interval == "45m" else limit

    def _paginate(base_url: str, path: str, max_per_req: int) -> List[Any]:
        collected: List[Any] = []
        end_time: Optional[int] = None
        seen_first: Optional[int] = None
        # Cap total pages cleanly so 10,000 bars completes in ~7-10 lightweight keep-alive requests (~1.5s)
        max_pages = max(1, (need + max_per_req - 1) // max_per_req + 1)
        with httpx.Client(timeout=12.0) as client:
            for _ in range(max_pages):
                rem = need - len(collected)
                if rem <= 0:
                    break
                params: Dict[str, Any] = {
                    "symbol": symbol,
                    "interval": b_iv,
                    "limit": min(rem, max_per_req),
                }
                if end_time is not None:
                    params["endTime"] = end_time
                r = client.get(f"{base_url}{path}", params=params)
                if r.status_code != 200:
                    break
                batch = r.json()
                if not isinstance(batch, list) or not batch:
                    break
                first_ts = int(batch[0][0])
                if seen_first is not None and first_ts >= seen_first:
                    break
                seen_first = first_ts
                collected = batch + collected
                if len(batch) < min(rem, max_per_req):
                    break
                end_time = first_ts - 1
        return collected

    rows: List[Any] = []
    # Prefer Binance USDT-M Perpetual Futures klines (supports 1500/req + exact execution prices + Futures-only pairs!)
    try:
        rows = _paginate("https://fapi.binance.com", "/fapi/v1/klines", 1500)
    except Exception:
        rows = []
    if not rows:
        for base in ("https://data-api.binance.vision", "https://api.binance.com"):
            try:
                rows = _paginate(base, "/api/v3/klines", 1000)
                if rows:
                    break
            except Exception:
                continue
    if not rows:
        raise ValueError(f"找不到加密貨幣數據: {symbol}")

    df = pd.DataFrame(
        rows,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "qav", "trades", "tbbav", "tbqav", "ignore"
        ],
    )
    df["open_time"] = df["open_time"].astype("int64")
    df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").tail(need)
    out = pd.DataFrame({
        "time": (df["open_time"].values // 1000),
        "open": df["open"].astype(float).values,
        "high": df["high"].astype(float).values,
        "low": df["low"].astype(float).values,
        "close": df["close"].astype(float).values,
        "volume": df["volume"].astype(float).values,
    })
    if interval == "45m" and not out.empty:
        out["dt"] = pd.to_datetime(out["time"], unit="s")
        out = out.set_index("dt").resample("45min").agg({
            "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
        }).dropna().tail(limit)
        out["time"] = (out.index.astype("int64") // 10**9)
        out = out.reset_index(drop=True)[["time", "open", "high", "low", "close", "volume"]]
    else:
        out = out.tail(limit).reset_index(drop=True)

    if limit >= 1500 and not out.empty:
        # Evict oldest entries if cache grows beyond 16 items
        if len(_LARGE_OHLCV_CACHE) >= 16:
            oldest_k = min(_LARGE_OHLCV_CACHE.items(), key=lambda kv: kv[1][0])[0]
            _LARGE_OHLCV_CACHE.pop(oldest_k, None)
        _LARGE_OHLCV_CACHE[cache_key] = (time.time(), out.copy())
    return out


def _fetch_yfinance_ohlcv(ticker: str, interval: str, limit: int = 300) -> pd.DataFrame:
    limit = max(1, min(10000, int(limit or 300)))
    # Automatically stretch Yahoo Finance lookback to maximum allowed history when limit > 1000
    if limit > 1000:
        iv_cfg = {
            "5m": ("5m", "60d"),
            "15m": ("15m", "60d"),
            "30m": ("30m", "60d"),
            "45m": ("15m", "60d"),
            "1h": ("60m", "730d"),
            "4h": ("60m", "730d"),
            "1d": ("1d", "max"),
            "1wk": ("1wk", "max"),
        }
    else:
        iv_cfg = {
            "5m": ("5m", "15d"),
            "15m": ("15m", "30d"),
            "30m": ("30m", "60d"),
            "45m": ("15m", "45d"),
            "1h": ("60m", "90d"),
            "4h": ("60m", "180d"),
            "1d": ("1d", "2y"),
            "1wk": ("1wk", "5y"),
        }
    yf_iv, period = iv_cfg.get(interval, ("1d", "max" if limit > 1000 else "1y"))
    df = yf.download(ticker, period=period, interval=yf_iv, progress=False, auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if interval in ("4h", "45m") and not df.empty:
        rule = "4h" if interval == "4h" else "45min"
        df = df.resample(rule).agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }).dropna()

    df = df.tail(limit)
    ts = (df.index.astype("int64") // 10**9)
    out = pd.DataFrame({
        "time": ts.astype("int64"),
        "open": df["Open"].astype(float).values,
        "high": df["High"].astype(float).values,
        "low": df["Low"].astype(float).values,
        "close": df["Close"].astype(float).values,
        "volume": df["Volume"].astype(float).values if "Volume" in df.columns else 0.0,
    })
    return out.reset_index(drop=True)


def fetch_ohlcv(market: str, symbol: str, interval: str = "1h", limit: int = 300) -> Tuple[pd.DataFrame, str]:
    norm = normalize_symbol(market, symbol)
    if market == "crypto":
        try:
            df = _fetch_binance_ohlcv(norm, interval, limit)
            return df, norm
        except Exception:
            # Fallback to yfinance
            yf_sym = norm.replace("USDT", "-USD")
            df = _fetch_yfinance_ohlcv(yf_sym, interval, limit)
            if df.empty:
                raise ValueError(f"無法取得 {norm} 的行情數據，請確認幣種代碼是否正確。")
            return df, norm

    if market == "tw":
        df = _fetch_yfinance_ohlcv(norm, interval, limit)
        if df.empty and norm.endswith(".TW"):
            alt = norm[:-3] + ".TWO"
            df = _fetch_yfinance_ohlcv(alt, interval, limit)
            if not df.empty:
                return df, alt
        if df.empty:
            raise ValueError(f"無法取得台股 {norm} 的行情數據，請確認股票代號是否正確（例如 2330 或 0050）。")
        return df, norm

    # US stock
    df = _fetch_yfinance_ohlcv(norm, interval, limit)
    if df.empty:
        raise ValueError(f"無法取得美股 {norm} 的行情數據，請確認代碼是否正確（例如 AAPL、NVDA）。")
    return df, norm
