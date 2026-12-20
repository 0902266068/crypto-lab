import hashlib
import hmac
import os
import threading
import time
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import pandas as pd

from backend.market_data import fetch_ohlcv, get_symbols, to_tradingview_symbol
from backend.analysis import compute_indicators, build_analysis_summary, run_backtest, learn_fibonacci_stats, detect_trend, detect_statarb_1h
from backend.paper_trader import load_state, reset_account, execute_paper_trade, update_trade_note, update_position_meta, TRADE_LOCK
from backend import pionex_client
from backend import binance_client
from backend import lora_trainer
from backend import line_notifier
from backend.llm_trader import (
    fetch_market_news, ask_freellmapi_decision, evaluate_news_credibility_fallback,
    ask_ollama_gate, load_ai_memory, save_ai_memory, reflect_on_trades, reflect_and_learn_async,
    review_open_position_ai, load_history_kb, get_ai_engine_status,
    deduplicate_training_dataset, sync_local_ollama_trader_model,
)

_AUTO_STOP = threading.Event()


@asynccontextmanager
async def lifespan(_app):
    # Background real-time auto-trader only runs under the real server (not in tests / plain imports)
    _AUTO_STOP.clear()
    _start_auto_threads()
    if binance_client.get_status().get("configured"):
        threading.Thread(target=binance_client.test_connection_and_balances, daemon=True, name="binance-boot-sync").start()
    def _boot_ai_sync():
        try:
            st = load_state()
            deduplicate_training_dataset(trades=st.get("trades", []), backup=True)
            mem = load_ai_memory()
            ok, msg = sync_local_ollama_trader_model(mem)
            if ok:
                mem["local_model_synced_at"] = int(time.time())
                mem["local_sync_note"] = msg
                save_ai_memory(mem)
            lora_trainer.maybe_trigger_auto_lora()
        except Exception as e:
            print(f"[ai-boot-sync] {e}")
    threading.Thread(target=_boot_ai_sync, daemon=True, name="ai-dataset-boot-sync").start()
    yield
    _AUTO_STOP.set()


app = FastAPI(title="Crypto & Stock Lab - 量化分析與模擬複盤系統", lifespan=lifespan)

# --- Bank-Grade Remote Phone Read-Only PIN Gate (protects Cloudflare Tunnel / remote access) ---
_REMOTE_ALLOWED_POSTS = {"/api/remote/login", "/api/backtest", "/api/ai/scan_all", "/api/line/webhook"}
_REMOTE_COOKIE_NAME = "_cl_remote"


def _get_remote_pin() -> str:
    env_p = Path(__file__).resolve().parent.parent / ".env"
    if env_p.exists():
        for raw in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = raw.strip()
            if ln.startswith("REMOTE_VIEW_PIN="):
                return ln.split("=", 1)[1].strip().strip('"').strip("'")
    return os.getenv("REMOTE_VIEW_PIN", "").strip()


def _remote_cookie_token(pin: str) -> str:
    return hmac.new(pin.encode("utf-8"), b"crypto-lab-remote-ro-v1", hashlib.sha256).hexdigest()


def _is_remote_request(request: Request) -> bool:
    if request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for"):
        return True
    host = (request.client.host if request.client else "") or ""
    return host not in ("127.0.0.1", "::1", "localhost")


def _is_remote_authenticated(request: Request) -> bool:
    pin = _get_remote_pin()
    if not pin:
        return False
    cookie_val = request.cookies.get(_REMOTE_COOKIE_NAME, "")
    return bool(cookie_val) and hmac.compare_digest(cookie_val, _remote_cookie_token(pin))


_REMOTE_PIN_HTML = """<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#090e1a"><title>安全驗證｜全市場量化系統</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:"Segoe UI","Microsoft JhengHei",system-ui,sans-serif;background:#090e1a;color:#f1f5f9;min-height:100vh;display:flex;align-items:center;justify-content:center;padding:20px}
  .box{width:100%;max-width:340px;background:#131c31;border:1px solid rgba(148,163,184,.25);border-radius:16px;padding:24px 20px;box-shadow:0 16px 40px rgba(0,0,0,.5);text-align:center}
  h2{font-size:18px;color:#38bdf8;margin-bottom:6px}
  p{font-size:12.5px;color:#94a3b8;margin-bottom:18px;line-height:1.5}
  input{width:100%;font-size:24px;letter-spacing:8px;text-align:center;padding:12px;border-radius:10px;border:1px solid rgba(56,189,248,.4);background:#090e1a;color:#fff;margin-bottom:12px}
  button{width:100%;padding:12px;font-size:15px;font-weight:700;border:none;border-radius:10px;background:linear-gradient(135deg,#38bdf8,#0ea5e9);color:#090e1a;cursor:pointer}
  #err{color:#f87171;font-size:12.5px;margin-top:10px;min-height:18px}
</style></head><body><div class="box">
  <h2>🔐 遠端即時監看驗證</h2>
  <p>手機唯讀模式（與家裡主機 100% 即時同步，禁止遠端下單或重置帳戶）</p>
  <form id="f"><input id="pin" type="password" inputmode="numeric" maxlength="12" placeholder="輸入 PIN 碼" autofocus required />
  <button type="submit">解鎖進入看盤</button></form><div id="err"></div>
</div><script>
document.getElementById("f").addEventListener("submit",async(e)=>{
  e.preventDefault();const err=document.getElementById("err");err.textContent="驗證中...";
  const r=await fetch("/api/remote/login",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({pin:document.getElementById("pin").value})});
  if(r.ok){location.reload();}else{const d=await r.json().catch(()=>({}));err.textContent=d.detail||"PIN 碼錯誤";}
});
</script></body></html>"""


@app.middleware("http")
async def remote_security_middleware(request: Request, call_next):
    # Render cloud runs without REMOTE_VIEW_PIN and has no local .env keys
    if not os.getenv("RENDER") and _is_remote_request(request):
        path = request.url.path
        method = request.method.upper()
        if path == "/api/remote/login" and method == "POST":
            return await call_next(request)
        if not _is_remote_authenticated(request):
            if path.startswith("/api/"):
                return JSONResponse(status_code=401, content={"detail": "請先輸入手機存取 PIN 碼"})
            return HTMLResponse(content=_REMOTE_PIN_HTML, status_code=200)
        if method not in ("GET", "HEAD", "OPTIONS") and path not in _REMOTE_ALLOWED_POSTS:
            return JSONResponse(status_code=403, content={"detail": "🛡️ 遠端手機唯讀保護：為確保資金安全，下單／風控修改／重置帳戶僅限家裡電腦本機操作"})
    return await call_next(request)


class RemoteLoginRequest(BaseModel):
    pin: str = ""


@app.post("/api/remote/login")
def api_remote_login(req: RemoteLoginRequest):
    pin = _get_remote_pin()
    if not pin:
        raise HTTPException(status_code=403, detail="尚未於本機 .env 設定 REMOTE_VIEW_PIN")
    if not hmac.compare_digest((req.pin or "").strip(), pin):
        raise HTTPException(status_code=401, detail="PIN 碼錯誤，請重新輸入")
    resp = JSONResponse({"ok": True})
    resp.set_cookie(
        key=_REMOTE_COOKIE_NAME,
        value=_remote_cookie_token(pin),
        max_age=30 * 86400,
        httponly=True,
        samesite="lax",
    )
    return resp

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/symbols")
def api_symbols(market: str = Query("crypto"), q: str = Query("")):
    return {"market": market, "symbols": get_symbols(market, q)}


@app.get("/api/ohlcv")
def api_ohlcv(
    market: str = Query("crypto"),
    symbol: str = Query("BTCUSDT"),
    interval: str = Query("1h"),
    limit: int = Query(300, ge=30, le=1000),
):
    try:
        df, norm_sym = fetch_ohlcv(market, symbol, interval, limit)
        ind_df = compute_indicators(df)
        summary = build_analysis_summary(ind_df)

        candles = []
        ma7, ma25, bb_u, bb_m, bb_l = [], [], [], [], []
        for _, r in ind_df.iterrows():
            ts = int(r["time"])
            candles.append({
                "time": ts,
                "open": round(float(r["open"]), 10),
                "high": round(float(r["high"]), 10),
                "low": round(float(r["low"]), 10),
                "close": round(float(r["close"]), 10),
                "volume": round(float(r["volume"]), 4),
            })
            if pd.notna(r["ma7"]):
                ma7.append({"time": ts, "value": round(float(r["ma7"]), 10)})
            if pd.notna(r["ma25"]):
                ma25.append({"time": ts, "value": round(float(r["ma25"]), 10)})
            if pd.notna(r["bb_upper"]):
                bb_u.append({"time": ts, "value": round(float(r["bb_upper"]), 10)})
            if pd.notna(r["bb_mid"]):
                bb_m.append({"time": ts, "value": round(float(r["bb_mid"]), 10)})
            if pd.notna(r["bb_lower"]):
                bb_l.append({"time": ts, "value": round(float(r["bb_lower"]), 10)})

        return {
            "market": market,
            "symbol": norm_sym,
            "tv_symbol": to_tradingview_symbol(market, norm_sym),
            "interval": interval,
            "candles": candles,
            "overlays": {"ma7": ma7, "ma25": ma25, "bb_upper": bb_u, "bb_mid": bb_m, "bb_lower": bb_l},
            "summary": summary,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


class BacktestRequest(BaseModel):
    market: str = "crypto"
    symbol: str = "BTCUSDT"
    interval: str = "1h"
    limit: int = 500
    strategy: str = "bb_trend_master"
    initial_capital: float = 2000.0
    fee_rate: float = 0.001
    params: Optional[Dict[str, Any]] = None


@app.post("/api/backtest")
def api_backtest(req: BacktestRequest):
    try:
        lim = max(60, min(10000, int(req.limit or 500)))
        df, norm_sym = fetch_ohlcv(req.market, req.symbol, req.interval, lim)
        res = run_backtest(
            df,
            strategy=req.strategy,
            initial_capital=req.initial_capital,
            fee_rate=req.fee_rate,
            params=req.params,
        )
        res["symbol"] = norm_sym
        res["bars_fetched"] = int(len(df))
        p = req.params or {}
        bb_period = max(10, min(60, int(p.get("bb_period", 20))))
        bb_mult = max(1.2, min(3.5, float(p.get("bb_std", 2.0))))
        ind_df = compute_indicators(df)
        bb_m_s = ind_df["close"].rolling(bb_period).mean().values
        bb_sd_s = ind_df["close"].rolling(bb_period).std().values
        bb_u_s = bb_m_s + bb_mult * bb_sd_s
        bb_l_s = bb_m_s - bb_mult * bb_sd_s

        # Fast vectorized extraction (handles 10,000 bars in ~15ms instead of slow iterrows!)
        t_arr = ind_df["time"].astype("int64").values
        o_arr = ind_df["open"].astype(float).values
        h_arr = ind_df["high"].astype(float).values
        l_arr = ind_df["low"].astype(float).values
        c_arr = ind_df["close"].astype(float).values
        ma7_arr = ind_df["ma7"].values
        ma25_arr = ind_df["ma25"].values

        candles = [
            {
                "time": int(t),
                "open": round(float(o), 10),
                "high": round(float(h), 10),
                "low": round(float(l), 10),
                "close": round(float(c), 10),
            }
            for t, o, h, l, c in zip(t_arr, o_arr, h_arr, l_arr, c_arr)
        ]
        ma7 = [{"time": int(t), "value": round(float(v), 10)} for t, v in zip(t_arr, ma7_arr) if pd.notna(v)]
        ma25 = [{"time": int(t), "value": round(float(v), 10)} for t, v in zip(t_arr, ma25_arr) if pd.notna(v)]
        bb_u = [{"time": int(t), "value": round(float(v), 10)} for t, v in zip(t_arr, bb_u_s) if pd.notna(v)]
        bb_m = [{"time": int(t), "value": round(float(v), 10)} for t, v in zip(t_arr, bb_m_s) if pd.notna(v)]
        bb_l = [{"time": int(t), "value": round(float(v), 10)} for t, v in zip(t_arr, bb_l_s) if pd.notna(v)]
        res["candles"] = candles
        res["overlays"] = {"ma7": ma7, "ma25": ma25, "bb_upper": bb_u, "bb_mid": bb_m, "bb_lower": bb_l}
        return res
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/paper")
def api_paper_get():
    return load_state()


@app.get("/api/live_prices")
def api_live_prices(items: str = Query("")):
    """Fetch latest prices for held stock positions (format: us:AAPL,tw:2330.TW)."""
    out: Dict[str, float] = {}
    if not items.strip():
        return {"prices": out}
    pairs = [p.split(":", 1) for p in items.split(",") if ":" in p]

    def _one(pair):
        mkt, sym = pair[0].strip(), pair[1].strip()
        try:
            df, norm = fetch_ohlcv(mkt, sym, "5m" if mkt == "crypto" else "1d", 5)
            if not df.empty:
                return sym, round(float(df.iloc[-1]["close"]), 6)
        except Exception:
            pass
        return sym, None

    with ThreadPoolExecutor(max_workers=6) as ex:
        for sym, px in ex.map(_one, pairs):
            if px is not None:
                out[sym] = px
    return {"prices": out}


class PaperResetRequest(BaseModel):
    initial_cash: float = 2000.0


@app.post("/api/paper/reset")
def api_paper_reset(req: PaperResetRequest):
    return reset_account(req.initial_cash)


class PaperTradeRequest(BaseModel):
    market: str
    symbol: str
    side: str
    price: float
    amount: float
    fee_rate: float = 0.001
    note: str = ""


@app.post("/api/paper/trade")
def api_paper_trade(req: PaperTradeRequest):
    try:
        return execute_paper_trade(
            market=req.market,
            symbol=req.symbol,
            side=req.side,
            price=req.price,
            amount=req.amount,
            fee_rate=req.fee_rate,
            note=req.note,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


class NoteRequest(BaseModel):
    trade_id: str
    note: str


@app.patch("/api/paper/note")
def api_paper_note(req: NoteRequest):
    return update_trade_note(req.trade_id, req.note)


class AIStepRequest(BaseModel):
    market: str = "crypto"
    symbol: str = "BTCUSDT"
    interval: str = "15m"
    order_amount: float = 500.0
    stop_loss_pct: float = 3.0
    take_profit_pct: float = 5.0
    auto_execute: bool = True
    use_llm: bool = True
    model: str = "free-router"
    provider: str = "freellmapi"  # Safe default: FreeLLMAPI (zero local GPU load)


@app.post("/api/ai/step")
def api_ai_step(req: AIStepRequest):
    try:
        # Pure 4H + 1D Fibonacci multi-timeframe analysis + auto historical learning
        df_4h, norm_sym = fetch_ohlcv(req.market, req.symbol, "4h", 120)
        summary_4h = build_analysis_summary(compute_indicators(df_4h))
        fib_stats_text = learn_fibonacci_stats(df_4h)
        try:
            df_1d, _ = fetch_ohlcv(req.market, req.symbol, "1d", 100)
            summary_1d = build_analysis_summary(compute_indicators(df_1d))
        except Exception:
            summary_1d = summary_4h

        price = float(summary_4h["price"])
        state = load_state()
        pos = state["positions"].get(norm_sym)
        action = "hold"
        reasons = []
        news_summary = ""
        credibility_score = None
        credibility_note = ""
        llm_used = False
        llm_error = ""
        confidence = None

        # Emergency flash-crash circuit breaker only (-15%)
        hard_triggered = False
        pos_side = (pos or {}).get("side", "long")
        if pos and pos["qty"] > 0:
            avg_p = float(pos["avg_price"])
            if pos_side == "short":
                pnl_pct = ((avg_p - price) / avg_p * 100) if avg_p > 0 else 0.0
                if pnl_pct <= -15.0:
                    action = "cover"
                    reasons.append(f"觸發空單極端軋空保護 ({pnl_pct:.2f}% <= -15%)")
                    hard_triggered = True
            else:
                pnl_pct = ((price - avg_p) / avg_p * 100) if avg_p > 0 else 0.0
                if pnl_pct <= -15.0:
                    action = "sell"
                    reasons.append(f"觸發極端閃崩保護 ({pnl_pct:.2f}% <= -15%)")
                    hard_triggered = True

        # Fetch news (reference) + call FreeLLMAPI for 4H/1D Fibonacci decision
        news = fetch_market_news(req.market, norm_sym) if req.use_llm else {}
        ai_sl_price = None
        ai_tp_price = None
        if req.use_llm and not hard_triggered:
            llm_res, llm_error = ask_freellmapi_decision(
                market=req.market,
                symbol=norm_sym,
                summary_4h=summary_4h,
                summary_1d=summary_1d,
                position=pos,
                cash=state["cash"],
                news=news,
                model=req.model,
                trades_history=state.get("trades", []),
                fib_stats_text=fib_stats_text,
                provider=req.provider,
                ollama_model=AUTO_CFG.get("ollama_model") or "qwen3.5:9b",
            )
            if llm_res:
                llm_used = True
                action = llm_res["action"]
                confidence = llm_res["confidence"]
                credibility_score = llm_res.get("credibility_score")
                credibility_note = llm_res.get("credibility_note", "")
                news_summary = llm_res["news_summary"]
                ai_sl_price = llm_res.get("stop_loss_price")
                ai_tp_price = llm_res.get("take_profit_price")
                sl_tp_txt = ""
                if ai_sl_price or ai_tp_price:
                    sl_tp_txt = f"｜AI停損:{ai_sl_price} / 止盈:{ai_tp_price}"
                reasons.append(f"[4H/日線斐波 {llm_res['model']} 信心{confidence}% / 新聞參考{credibility_score}%{sl_tp_txt}] {llm_res['reason']}")

                if action == "buy":
                    fib4_236 = (summary_4h.get("fibonacci") or {}).get("0.236")
                    fib4_786 = (summary_4h.get("fibonacci") or {}).get("0.786")
                    trend_1d = (summary_1d.get("trend") or {}).get("direction")
                    bear_rev, bear_txt = _bearish_reversal(summary_4h)
                    if (confidence or 0) < 70:
                        action = "hold"
                        reasons.append("（信心度低於70%，風控攔截買單）")
                    elif credibility_score is not None and credibility_score < 50:
                        action = "hold"
                        reasons.append("（新聞可信度低於50%，風控攔截買單）")
                    elif fib4_236 and price >= fib4_236:
                        action = "hold"
                        reasons.append("（價格位於4H Fib 0~0.236高檔區，嚴禁追高防閃崩）")
                    elif trend_1d == "down" and not _near_down_target(summary_4h, price):
                        action = "hold"
                        reasons.append("（日線為下降趨勢且未到下跌擴展目標，不抄底）")
                    elif bear_rev:
                        action = "hold"
                        reasons.append(f"（4H出現反轉訊號：{bear_txt}，不開新多單）")
                    else:
                        now_ts = int(time.time())
                        last_sym_trade = next((t for t in state.get("trades", []) if t.get("symbol") == norm_sym), None)
                        if last_sym_trade and (now_ts - int(last_sym_trade.get("time", 0))) < 300:
                            action = "hold"
                            reasons.append("（5分鐘冷卻期內，防止頻繁洗盤）")
                    # Stop-loss must sit BELOW Fib 0.786 (avoid fake-breakdown stop hunts)
                    if action == "buy" and fib4_786:
                        try:
                            sl_val = float(ai_sl_price) if ai_sl_price is not None else None
                        except (TypeError, ValueError):
                            sl_val = None
                        if sl_val is None or sl_val >= fib4_786:
                            ai_sl_price = round(fib4_786 * 0.995, 6)
                            reasons.append(f"（停損校正至4H Fib 0.786下方 {ai_sl_price}）")
                # Anti-conflict guard: don't let single-asset AI prematurely close a freshly opened scanner trade on tiny noise
                if action == "sell" and pos and pos.get("qty", 0) > 0 and pos_side == "long":
                    avg_px = float(pos["avg_price"])
                    cur_pnl_pct = ((price - avg_px) / avg_px * 100) if avg_px > 0 else 0.0
                    age_sec = int(time.time()) - int(pos.get("opened_at") or 0)
                    if age_sec < 900 and -2.5 < cur_pnl_pct < 1.2:
                        action = "hold"
                        reasons.append(f"（持倉剛建立未滿15分且損益{cur_pnl_pct:+.2f}%在緩衝區，避免洗盤虧手續費）")
                # Take profit / exit on reversal evidence while holding (require >= 1.2% net profit above fees)
                if action == "hold" and pos and pos["qty"] > 0 and pos_side == "long":
                    avg_px = float(pos["avg_price"])
                    cur_pnl_pct = ((price - avg_px) / avg_px * 100) if avg_px > 0 else 0.0
                    fib4_500 = (summary_4h.get("fibonacci") or {}).get("0.5")
                    bear_rev, bear_txt = _bearish_reversal(summary_4h)
                    if cur_pnl_pct >= 1.2 and bear_rev and fib4_500 and price >= fib4_500:
                        action = "sell"
                        reasons.append(f"（持倉淨賺{cur_pnl_pct:+.2f}%且4H出現反轉訊號：{bear_txt}，先行落袋）")
                if action == "buy" and (state["cash"] < req.order_amount or (pos and pos.get("qty", 0) > 0 and pos_side == "short")):
                    action = "hold"
                    reasons.append("（現金不足或持有反向空單，改為觀望）")
                elif action == "sell" and (not pos or pos["qty"] <= 0 or pos_side != "long"):
                    action = "hold"
                    reasons.append("（目前無多單持倉，改為觀望）")

        # When LLM is enabled but timed out / failed: SAFE HOLD (never blindly buy on fallback)
        if not hard_triggered and not llm_used:
            credibility_score, credibility_note = evaluate_news_credibility_fallback(news)
            top_heads = (news.get("cnyes", [])[:1] + news.get("jin10", [])[:1] + news.get("crypto", [])[:1])
            news_summary = " ｜ ".join(top_heads) if top_heads else "暫無最新頭條"
            action = "hold"
            reasons.append(f"FreeLLMAPI 暫時無回應，啟動安全觀望保護（{llm_error or '未啟用LLM'}）")

        executed = False
        reason_text = "；".join(reasons)
        if req.auto_execute and action == "buy":
            # Position sizing by 1R (2% max risk): Position = (Equity * 2%) / StopLossDist%
            buy_amt = min(req.order_amount, state["cash"])
            if ai_sl_price and isinstance(ai_sl_price, (int, float)) and 0 < ai_sl_price < price:
                sl_dist = (price - float(ai_sl_price)) / price
                if sl_dist >= 0.005:  # at least 0.5% distance
                    max_risk_1r = float(state.get("initial_cash", 2000.0)) * 0.02
                    sized_amt = max_risk_1r / sl_dist
                    buy_amt = min(sized_amt, req.order_amount, state["cash"])
                    reason_text += f"（以損定倉1R=2%：配置 {buy_amt:.1f}）"
            state = execute_paper_trade(
                market=req.market,
                symbol=norm_sym,
                side="buy",
                price=price,
                amount=buy_amt,
                note=f"[AI自動買入] {reason_text}",
            )
            executed = True
        elif req.auto_execute and action == "sell" and pos and pos_side == "long":
            sell_value = pos["qty"] * price
            state = execute_paper_trade(
                market=req.market,
                symbol=norm_sym,
                side="sell",
                price=price,
                amount=sell_value,
                note=f"[AI自動平多] {reason_text}",
            )
            executed = True
            reflect_and_learn_async(
                state.get("trades", []),
                AUTO_CFG.get("ollama_model") or "qwen3.5:9b",
                LIVE_NEWS_STATE.get("headlines"),
                LIVE_NEWS_STATE.get("fxh", ""),
            )
        elif req.auto_execute and action == "cover" and pos and pos_side == "short":
            cover_value = pos["qty"] * price
            state = execute_paper_trade(
                market=req.market,
                symbol=norm_sym,
                side="cover",
                price=price,
                amount=cover_value,
                note=f"[AI自動平空] {reason_text}",
            )
            executed = True
            reflect_and_learn_async(
                state.get("trades", []),
                AUTO_CFG.get("ollama_model") or "qwen3.5:9b",
                LIVE_NEWS_STATE.get("headlines"),
                LIVE_NEWS_STATE.get("fxh", ""),
            )

        return {
            "symbol": norm_sym,
            "price": price,
            "action": action,
            "executed": executed,
            "llm_used": llm_used,
            "confidence": confidence,
            "credibility_score": credibility_score,
            "credibility_note": credibility_note,
            "news_summary": news_summary,
            "reason": reason_text,
            "state": state,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


def _build_scan_watchlist():
    """Dynamically load Top 90 liquid Binance USDT-M Perpetual Futures (>=$30M 24H volume) + Top 25 US stocks/ETFs.
    Uses /fapi/v1/ticker/24hr so ZERO scanner slots are wasted on illiquid spot-only tokens!
    """
    import httpx
    crypto_list = []
    bad_tokens = (
        "UPUSDT", "DOWNUSDT", "USDCUSDT", "FDUSDUSDT", "TUSDUSDT", "BUSDUSDT",
        "USDPUSDT", "EURUSDT", "BFUSDUSDT", "USDEUSDT", "USD1USDT", "XUSDUSDT",
        "AEURUSDT", "EURIUSDT", "DAI", "RLUSD", "UUSDT", "PAXGUSDT", "WBTCUSDT",
        "BETHUSDT", "WBETHUSDT", "STETHUSDT", "USDSUSDT", "PYUSDUSDT", "GUSDUSDT",
        "NVDABUSDT", "SOXLBUSDT", "EWYBUSDT", "MSTRBUSDT", "AAPLBUSDT", "TSLABUSDT",
        "MSFTBUSDT", "AMZNBUSDT", "GOOGLBUSDT", "METABUSDT", "COINBUSDT", "AMDBUSDT",
        "QQQBUSDT", "SPYBUSDT", "PLTRBUSDT",
    )
    # 1) Prefer Binance USDT-M Perpetual Futures leaderboard (only active TRADING perpetuals with >=$30M 24H vol)
    try:
        active_perps = set(binance_client.get_futures_symbols().keys())
        r = httpx.get("https://fapi.binance.com/fapi/v1/ticker/24hr", timeout=8.0)
        if r.status_code == 200 and isinstance(r.json(), list):
            usdt_pairs = []
            for x in r.json():
                sym = str(x.get("symbol", "")).upper()
                if not sym.endswith("USDT") or any(bad in sym for bad in bad_tokens):
                    continue
                if active_perps and sym not in active_perps:
                    continue
                try:
                    hi = float(x.get("highPrice") or 0)
                    lo = float(x.get("lowPrice") or 0)
                    qv = float(x.get("quoteVolume") or 0)
                except (TypeError, ValueError):
                    continue
                if lo <= 0 or (hi - lo) / lo < 0.012 or qv < binance_client.MIN_FUTURES_24H_VOL_USDT:
                    continue
                usdt_pairs.append(x)
            usdt_pairs.sort(key=lambda x: float(x.get("quoteVolume") or 0), reverse=True)
            for item in usdt_pairs[:130]:
                sym = item["symbol"]
                crypto_list.append(("crypto", sym, sym.replace("USDT", "")))
    except Exception:
        pass
    # 2) Fallback to Spot leaderboard if Futures API unreachable
    if not crypto_list:
        try:
            r = httpx.get("https://data-api.binance.vision/api/v3/ticker/24hr", timeout=6.0)
            if r.status_code != 200:
                r = httpx.get("https://api.binance.com/api/v3/ticker/24hr", timeout=6.0)
            if r.status_code == 200:
                usdt_pairs = [
                    x for x in r.json()
                    if str(x.get("symbol", "")).endswith("USDT")
                    and not any(bad in str(x.get("symbol", "")) for bad in bad_tokens)
                    and float(x.get("quoteVolume") or 0) >= 10_000_000
                ]
                usdt_pairs.sort(key=lambda x: float(x.get("quoteVolume") or 0), reverse=True)
                for item in usdt_pairs[:80]:
                    sym = item["symbol"]
                    crypto_list.append(("crypto", sym, sym.replace("USDT", "")))
        except Exception:
            pass
    if not crypto_list:
        crypto_list = [
            ("crypto", f"{c}USDT", c) for c in [
                "BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "ADA", "AVAX", "LINK", "SUI",
                "TON", "DOT", "NEAR", "APT", "OP", "ARB", "UNI", "LTC", "ATOM", "PEPE",
                "SHIB", "TRX", "BCH", "FIL", "INJ", "RENDER", "FET", "AAVE", "WIF", "BONK",
            ]
        ]

    # Top 78 S&P 100 / Nasdaq 100 / AI / Semi / Financial / Macro ETFs (3Y walk-forward verified 78%~81.4% OOS WR)
    us_list = [
        ("us", "NVDA", "輝達"), ("us", "AAPL", "蘋果"), ("us", "MSFT", "微軟"),
        ("us", "TSLA", "特斯拉"), ("us", "AMZN", "亞馬遜"), ("us", "GOOGL", "谷歌"),
        ("us", "META", "Meta"), ("us", "AMD", "超微"), ("us", "AVGO", "博通"),
        ("us", "TSM", "台積電ADR"), ("us", "PLTR", "Palantir"), ("us", "COIN", "Coinbase"),
        ("us", "MSTR", "微策略"), ("us", "NFLX", "網飛"), ("us", "ORCL", "甲骨文"),
        ("us", "MU", "美光"), ("us", "ARM", "ARM"), ("us", "SMCI", "美超微"),
        ("us", "QCOM", "高通"), ("us", "INTC", "英特爾"), ("us", "TXN", "德儀"),
        ("us", "AMAT", "應材"), ("us", "LRCX", "科林"), ("us", "KLAC", "科磊"),
        ("us", "PANW", "PaloAlto"), ("us", "CRWD", "CrowdStrike"), ("us", "SNOW", "Snowflake"),
        ("us", "NOW", "ServiceNow"), ("us", "CRM", "Salesforce"), ("us", "ADBE", "Adobe"),
        ("us", "INTU", "Intuit"), ("us", "UBER", "Uber"), ("us", "ABNB", "Airbnb"),
        ("us", "SHOP", "Shopify"), ("us", "APP", "AppLovin"), ("us", "HOOD", "Robinhood"),
        ("us", "SOFI", "SoFi"), ("us", "JPM", "摩根大通"), ("us", "BAC", "美銀"),
        ("us", "GS", "高盛"), ("us", "MS", "摩根士丹利"), ("us", "WFC", "富國銀"),
        ("us", "C", "花旗"), ("us", "BLK", "貝萊德"), ("us", "V", "Visa"),
        ("us", "MA", "萬事達"), ("us", "AXP", "美國運通"), ("us", "BRK-B", "波克夏B"),
        ("us", "WMT", "沃爾瑪"), ("us", "COST", "好市多"), ("us", "TGT", "Target"),
        ("us", "HD", "家得寶"), ("us", "LOW", "勞氏"), ("us", "MCD", "麥當勞"),
        ("us", "SBUX", "星巴克"), ("us", "NKE", "Nike"), ("us", "KO", "可口可樂"),
        ("us", "PEP", "百事"), ("us", "PG", "寶僑"), ("us", "LLY", "禮來"),
        ("us", "UNH", "聯合健康"), ("us", "JNJ", "嬌生"), ("us", "ABBV", "艾伯維"),
        ("us", "MRK", "默克"), ("us", "ISRG", "直覺外科"), ("us", "XOM", "艾克森美孚"),
        ("us", "CVX", "雪佛龍"), ("us", "CAT", "開拓重工"), ("us", "DE", "迪爾"),
        ("us", "GE", "奇異航太"), ("us", "LMT", "洛馬"), ("us", "RTX", "雷神"),
        ("us", "SPY", "標普500"), ("us", "QQQ", "納指100"), ("us", "SOXX", "費半ETF"),
        ("us", "IWM", "羅素2000"), ("us", "GLD", "黃金ETF"), ("us", "TLT", "美債ETF"),
    ]
    return crypto_list + us_list


SCAN_WATCHLIST = _build_scan_watchlist()


class ScanAllRequest(BaseModel):
    auto_execute: bool = False
    order_amount: float = 400.0
    stop_loss_pct: float = 3.0
    take_profit_pct: float = 5.0
    ai_gate: bool = False        # local Ollama approves/vetoes BUY proposals (sells are never delayed)
    ollama_model: str = ""


def _bearish_reversal(summary: Dict[str, Any]):
    """Return (flag, text) if the summary shows bearish reversal evidence (candle / volume-price / 123)."""
    hits = []
    candle = summary.get("candle") or {}
    vp = summary.get("volume_price") or {}
    r123 = summary.get("reversal_123") or {}
    if candle.get("bias") == "bearish":
        hits.append(candle.get("text", "反轉K線"))
    if vp.get("bias") == "bearish":
        hits.append(vp.get("text", "量價偏空"))
    if r123.get("bearish"):
        hits.append(r123.get("text", "123空頭反轉"))
    return (len(hits) > 0), "；".join(hits)


def _near_down_target(summary: Dict[str, Any], price: float) -> bool:
    """True when price has fallen to the 1.13~1.414 downside extension zone AND shows stop-falling evidence."""
    down = summary.get("fibonacci_down_ext") or {}
    t113, t1414 = down.get("1.13"), down.get("1.414")
    if not t113 or not t1414:
        return False
    in_zone = t1414 * 0.99 <= price <= t113 * 1.02
    candle_ok = (summary.get("candle") or {}).get("bias") == "bullish"
    vol_ok = (summary.get("volume_price") or {}).get("bias") == "bullish"
    return bool(in_zone and (candle_ok or vol_ok))


_BTC_1H_CACHE: Dict[str, Any] = {"ts": 0.0, "map": {}}
_BTC_1H_LOCK = threading.Lock()


def _get_btc_1h_ret12_map(force: bool = False) -> Dict[int, float]:
    """Cached 60s BTC 1H 12-bar return lookup (epoch-hour -> ret12) for Renaissance 1H StatArb engine."""
    now = time.time()
    with _BTC_1H_LOCK:
        if not force and _BTC_1H_CACHE["map"] and (now - _BTC_1H_CACHE["ts"] < 60.0):
            return _BTC_1H_CACHE["map"]
    try:
        df_b, _ = fetch_ohlcv("crypto", "BTCUSDT", "1h", 260)
        if df_b is not None and len(df_b) >= 40 and "time" in df_b.columns:
            bc = df_b["close"].values.astype(float)
            bt = df_b["time"].values
            out: Dict[int, float] = {}
            for k in range(12, len(bc)):
                if bc[k - 12] > 0:
                    tk = int(bt[k])
                    if tk > 10_000_000_000:
                        tk //= 1000
                    out[(tk // 3600) * 3600] = float((bc[k] - bc[k - 12]) / bc[k - 12])
            if out:
                with _BTC_1H_LOCK:
                    _BTC_1H_CACHE["map"] = out
                    _BTC_1H_CACHE["ts"] = now
                return out
    except Exception:
        pass
    with _BTC_1H_LOCK:
        return _BTC_1H_CACHE["map"]


def _scan_one(item):
    market, symbol, label = item
    iv = "4h" if market == "crypto" else "1d"
    try:
        # Fetch 260 bars so EMA200 / SMA200 are 100% converged (matching walk-forward backtests!)
        df, norm_sym = fetch_ohlcv(market, symbol, iv, 260)
        ind_df = compute_indicators(df)
        s = build_analysis_summary(ind_df)
        # Larger-timeframe trend: daily (crypto needs its own daily fetch)
        trend_dir = (s.get("trend") or {}).get("direction", "range")
        if market == "crypto":
            try:
                df_d, _ = fetch_ohlcv(market, symbol, "1d", 80)
                trend_dir = (detect_trend(df_d) or {}).get("direction", "range")
            except Exception:
                pass
        bear_rev, bear_txt = _bearish_reversal(s)
        candle = s.get("candle") or {}
        vp = s.get("volume_price") or {}
        r123 = s.get("reversal_123") or {}
        chip = s.get("chip") or {}
        alpha = s.get("alpha") or {}
        med = s.get("medallion") or {}
        us_c = s.get("us_connors") or {}
        tv_pro = s.get("tv_pro") or {}
        smc = s.get("smc") or {}

        # Engine 1: Renaissance 1H BTC-Residual StatArb (OOS WR 80.9% / PF 1.74, IS PF 1.47)
        # Only fetch 1H klines when 4H regime is cleanly trending (bull/bear) & 4H Medallion didn't already fire!
        statarb: Dict[str, Any] = {}
        if market == "crypto" and norm_sym != "BTCUSDT" and not med.get("side") and med.get("regime") in ("bull", "bear"):
            try:
                btc_map = _get_btc_1h_ret12_map()
                if btc_map:
                    df_1h, _ = fetch_ohlcv("crypto", symbol, "1h", 260)
                    statarb = detect_statarb_1h(df_1h, btc_map, med.get("regime", "neutral"))
            except Exception:
                statarb = {}

        win60 = df.tail(60)
        lo60 = float(win60["low"].min()) if not win60.empty else 0.0
        hi60 = float(win60["high"].max()) if not win60.empty else 0.0
        range_pct = ((hi60 - lo60) / lo60 * 100.0) if lo60 > 0 else 0.0
        return {
            "market": market,
            "symbol": norm_sym,
            "label": label,
            "price": s["price"],
            "change_pct": s["change_pct"],
            "rsi14": s["rsi14"],
            "bias": s["bias"],
            "fibonacci": s.get("fibonacci", {}),
            "fibonacci_bounce": s.get("fibonacci_bounce", {}),
            "fibonacci_down_ext": s.get("fibonacci_down_ext", {}),
            "trend_dir": trend_dir,
            "bear_rev": bear_rev,
            "bear_txt": bear_txt,
            "candle_bias": candle.get("bias", "neutral"),
            "candle_text": candle.get("text", ""),
            "vol_bias": vp.get("bias", "neutral"),
            "vol_text": vp.get("text", ""),
            "chip_bias": chip.get("bias", "neutral"),
            "chip_text": chip.get("text", ""),
            "chip_poc": chip.get("poc"),
            "chip_val": chip.get("val"),
            "chip_vah": chip.get("vah"),
            "chip_profit_pct": chip.get("profit_ratio_pct"),
            "chip_trapped_pct": chip.get("trapped_ratio_pct"),
            "chip_conc_pct": chip.get("concentration_pct"),
            "alpha_side": alpha.get("side"),
            "alpha_triggers": alpha.get("triggers") or [],
            "alpha_slope_dir": alpha.get("slope_dir", "range"),
            "alpha_text": alpha.get("text", ""),
            "medallion_side": med.get("side"),
            "medallion_regime": med.get("regime", "neutral"),
            "medallion_triggers": med.get("triggers") or [],
            "medallion_text": med.get("text", ""),
            "medallion_sl_pct": med.get("sl_pct"),
            "medallion_tp1_pct": med.get("tp1_pct"),
            "medallion_tp2_pct": med.get("tp2_pct"),
            "medallion_ret12": med.get("ret12", 0.0),
            "medallion_adx": med.get("adx"),
            "statarb_side": statarb.get("side"),
            "statarb_rel_z": statarb.get("rel_z"),
            "statarb_triggers": statarb.get("triggers") or [],
            "statarb_text": statarb.get("text", ""),
            "statarb_sl_pct": statarb.get("sl_pct"),
            "statarb_tp1_pct": statarb.get("tp1_pct"),
            "statarb_tp2_pct": statarb.get("tp2_pct"),
            "us_connors_side": us_c.get("side") if market != "crypto" else None,
            "us_connors_sma5": us_c.get("sma5") if market != "crypto" else None,
            "us_connors_triggers": (us_c.get("triggers") or []) if market != "crypto" else [],
            "us_connors_text": (us_c.get("text") or "") if market != "crypto" else "",
            "us_connors_sl_pct": us_c.get("sl_pct") if market != "crypto" else None,
            "us_connors_tp1_pct": us_c.get("tp1_pct") if market != "crypto" else None,
            "funding_pct": (round(binance_client.get_futures_funding_rates().get(norm_sym, 0.0) * 100.0, 4) if (market == "crypto" and norm_sym in binance_client.get_futures_funding_rates()) else None),
            "tv_st_dir": tv_pro.get("st_dir", 0),
            "tv_adx": tv_pro.get("adx"),
            "tv_sqz_on": tv_pro.get("sqz_on", False),
            "tv_sqz_turn": tv_pro.get("sqz_turn", "neutral"),
            "tv_vwap_bias": tv_pro.get("vwap_bias", "neutral"),
            "tv_atr_pct": tv_pro.get("atr_pct"),
            "tv_text": tv_pro.get("text", ""),
            "smc_bias": smc.get("bias", "neutral"),
            "smc_zone_pct": smc.get("zone_pct"),
            "smc_in_bull_ob": smc.get("in_bull_ob", False),
            "smc_in_bear_ob": smc.get("in_bear_ob", False),
            "smc_in_bull_fvg": smc.get("in_bull_fvg", False),
            "smc_in_bear_fvg": smc.get("in_bear_fvg", False),
            "smc_liq_sweep": smc.get("liq_sweep", "none"),
            "smc_text": smc.get("text", ""),
            "r123_bear": bool(r123.get("bearish")),
            "r123_bull": bool(r123.get("bullish")),
            "range_pct": round(range_pct, 2),
            "is_stable_or_flat": range_pct < 2.0,
            "near_down_target": _near_down_target(s, float(s["price"])),
            "error": None,
        }
    except Exception as e:
        return {
            "market": market, "symbol": symbol, "label": label,
            "price": None, "change_pct": None, "rsi14": None,
            "bias": "讀取失敗", "fibonacci": {}, "error": str(e),
        }


_SCAN_CRYPTO_LOCK = threading.Lock()
_SCAN_STOCK_LOCK = threading.Lock()


def _run_scan(req: ScanAllRequest, watchlist=None):
    wl = watchlist or SCAN_WATCHLIST
    with ThreadPoolExecutor(max_workers=12) as ex:
        rows = list(ex.map(_scan_one, wl))
    # Independent per-market execution locks so US stock AI reviews NEVER block 24/7 Binance Live crypto scans!
    is_stock_only = bool(wl) and all(w[0] != "crypto" for w in wl)
    lock = _SCAN_STOCK_LOCK if is_stock_only else _SCAN_CRYPTO_LOCK
    with lock:
        return _apply_scan(req, rows)


@app.post("/api/ai/scan_all")
def api_ai_scan_all(req: ScanAllRequest, request: Request):
    if not os.getenv("RENDER") and _is_remote_request(request):
        req.auto_execute = False
    return _run_scan(req)


def _compute_trailing_state(pos: Dict[str, Any], price: float, fallback_sl: Optional[float] = None, atr_pct: Optional[float] = None) -> Dict[str, Any]:
    """Wall Street Breathable 4-Stage Profit Harvesting + TP4 Chandelier ATR Runner (Backtested IS PF 1.64 / OOS PF 2.74):
      - Stage 0 (pre-TP1): NEVER chokes winners early at +0.45%! Keeps full structural ATR SL until TP1 is hit.
      - Stage 1 (TP1 45% banked @ ~1.15x ATR): Locks pure breakeven+fee SL (+0.35%) with NO tight callback choke!
      - Stage 2 (TP2 30% banked @ ~2.30x ATR): Locks SL at 0.85 * TP1 (~+1.5% ~ +2.0%).
      - Stage 3 (TP3 15% banked -> TP4 10% Runner): Locks SL at 0.85 * TP2 + Chandelier 2.0x ATR trailing!
    """
    avg_p = float(pos.get("avg_price") or 0)
    pos_side = pos.get("side", "long")
    is_short = (pos_side == "short")
    if avg_p <= 0 or price <= 0:
        return {"pnl_pct": 0.0, "peak_pnl": 0.0, "peak_price": price, "sl_price": fallback_sl, "trailing_active": False, "locked_pnl_pct": None, "hit_trailing": False, "eff_cb": 1.8}

    enabled = bool(AUTO_CFG.get("trailing_enabled", True))
    tp_stage = int(pos.get("tp_stage") or (1 if pos.get("tp1_scaled") else 0))
    a_p = max(0.8, min(3.2, float(atr_pct))) if (atr_pct and float(atr_pct) > 0) else 1.8
    t1_ref = max(1.1, min(2.4, a_p * 0.95))
    t2_ref = max(2.4, min(4.8, a_p * 2.00))

    # Stage-guaranteed minimum locked profit floor (%) — ONLY active once TP1 is actually banked!
    stage_floor_pct = round(t2_ref * 0.85, 2) if tp_stage >= 3 else (round(t1_ref * 0.85, 2) if tp_stage == 2 else 0.35)
    # Chandelier ATR breathing width for TP4 tail runner
    eff_cb = round(max(1.4, min(3.2, a_p * 2.0)), 2)

    cur_sl = pos.get("sl_price")
    base_sl = float(cur_sl) if cur_sl else fallback_sl

    if is_short:
        pnl_pct = (avg_p - price) / avg_p * 100.0
        prev_peak_px = float(pos.get("peak_price") or avg_p)
        peak_price = min(prev_peak_px, price)
        peak_pnl = max(float(pos.get("peak_pnl_pct") or pnl_pct), pnl_pct, (avg_p - peak_price) / avg_p * 100.0)
        # Only engage profit-lock trailing AFTER TP1 has actually been banked (eliminates +0.45% choke bug!)
        trailing_active = bool(enabled and tp_stage >= 1)
        new_sl = base_sl
        locked_pnl = None
        if trailing_active:
            be_px = avg_p * (1.0 - stage_floor_pct / 100.0)
            if tp_stage >= 3:
                trail_px = peak_price * (1.0 + eff_cb / 100.0)
                cand_sl = round(min(be_px, trail_px), 10)
            else:
                cand_sl = round(be_px, 10)
            new_sl = round(min(base_sl, cand_sl), 10) if base_sl else cand_sl
            locked_pnl = round((avg_p - new_sl) / avg_p * 100.0, 2)
        hit_trailing = bool(trailing_active and new_sl and price >= new_sl)
    else:
        pnl_pct = (price - avg_p) / avg_p * 100.0
        prev_peak_px = float(pos.get("peak_price") or avg_p)
        peak_price = max(prev_peak_px, price)
        peak_pnl = max(float(pos.get("peak_pnl_pct") or pnl_pct), pnl_pct, (peak_price - avg_p) / avg_p * 100.0)
        trailing_active = bool(enabled and tp_stage >= 1)
        new_sl = base_sl
        locked_pnl = None
        if trailing_active:
            be_px = avg_p * (1.0 + stage_floor_pct / 100.0)
            if tp_stage >= 3:
                trail_px = peak_price * (1.0 - eff_cb / 100.0)
                cand_sl = round(max(be_px, trail_px), 10)
            else:
                cand_sl = round(be_px, 10)
            new_sl = round(max(base_sl, cand_sl), 10) if base_sl else cand_sl
            locked_pnl = round((new_sl - avg_p) / avg_p * 100.0, 2)
        hit_trailing = bool(trailing_active and new_sl and price <= new_sl)

    return {
        "pnl_pct": round(pnl_pct, 2),
        "peak_pnl": round(peak_pnl, 2),
        "peak_price": round(peak_price, 10),
        "sl_price": round(new_sl, 10) if new_sl else None,
        "trailing_active": trailing_active,
        "locked_pnl_pct": locked_pnl,
        "hit_trailing": hit_trailing,
        "eff_cb": eff_cb,
    }


def _parse_fng_value() -> Optional[int]:
    """Extract current Fear & Greed Index (0-100) from LIVE_NEWS_STATE['fxh'] if available."""
    import re
    fxh = str(LIVE_NEWS_STATE.get("fxh") or "")
    m = re.search(r"(\d{1,3})\s*/\s*100", fxh)
    if m:
        v = int(m.group(1))
        if 0 <= v <= 100:
            return v
    return None


def _daily_realized_pnl_pct(state: Dict[str, Any]) -> float:
    """Compute today's realized PnL as % of initial_cash for institutional daily drawdown circuit breaker."""
    init_cash = float(state.get("initial_cash") or 2000.0)
    if init_cash <= 0:
        return 0.0
    now_local = time.localtime()
    day_start = int(time.mktime((now_local.tm_year, now_local.tm_mon, now_local.tm_mday, 0, 0, 0, 0, 0, -1)))
    day_pnl = 0.0
    for t in state.get("trades") or []:
        if t.get("pnl") is not None and int(t.get("time") or 0) >= day_start:
            day_pnl += float(t["pnl"])
    return round(day_pnl / init_cash * 100.0, 2)


_BTC_SHIELD_CACHE: Dict[str, Any] = {"ts": 0.0, "allow_long": True, "allow_short": True, "text": "BTC護盾初始化中"}
_BTC_SHIELD_LOCK = threading.Lock()


def _get_btc_regime_shield(force: bool = False) -> Dict[str, Any]:
    """Wall Street Cross-Sectional BTC Beta Regime Shield (cached 30s):
    Proven in 18-coin OOS backtests to double Profit Factor (1.21 -> 2.56) & push WR to 87%~93%:
      - Blocks ALL crypto shorts while BTC 4H is ripping (BTC > EMA20 & RSI > 53, OR BTC > EMA50 & EMA20 > EMA50)
      - Blocks ALL crypto longs while BTC 4H is dumping (BTC < EMA20 & RSI < 47, OR BTC < EMA50 & EMA20 < EMA50)
    """
    now = time.time()
    with _BTC_SHIELD_LOCK:
        if not force and (now - _BTC_SHIELD_CACHE["ts"] < 30.0):
            return dict(_BTC_SHIELD_CACHE)
    try:
        df, _ = fetch_ohlcv("crypto", "BTCUSDT", "4h", 90)
        ind = compute_indicators(df)
        c = ind["close"].astype(float)
        e20 = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
        e50 = float(ind["ema50"].iloc[-1])
        px = float(c.iloc[-1])
        rsi = float(ind["rsi14"].iloc[-1]) if pd.notna(ind["rsi14"].iloc[-1]) else 50.0
        btc_ret12 = round((px - float(c.iloc[-13])) / float(c.iloc[-13]), 4) if (len(c) >= 13 and float(c.iloc[-13]) > 0) else 0.0
        allow_short = not ((px > e20 and rsi > 53.0) or (px > e50 and e20 > e50))
        allow_long = not ((px < e20 and rsi < 47.0) or (px < e50 and e20 < e50))
        if not allow_short and allow_long:
            txt = f"🛡️BTC多頭護盾(RSI {rsi:.0f}｜禁空防軋空)"
        elif not allow_long and allow_short:
            txt = f"🛡️BTC空頭護盾(RSI {rsi:.0f}｜禁逆勢抄底)"
        else:
            txt = f"🛡️BTC中性雙向(RSI {rsi:.0f})"
        res = {"ts": now, "allow_long": allow_long, "allow_short": allow_short, "btc_rsi": round(rsi, 1), "btc_ret12": btc_ret12, "text": txt}
        with _BTC_SHIELD_LOCK:
            _BTC_SHIELD_CACHE.update(res)
        return res
    except Exception:
        with _BTC_SHIELD_LOCK:
            return dict(_BTC_SHIELD_CACHE)


def _evaluate_quant_confluence(r: Dict[str, Any], side: str) -> Dict[str, Any]:
    """Institutional 5-Factor Quantitative Confluence Engine (0-100 score):
      1. Natural Trading Trend (25 pts)
      2. Fibonacci Golden Pocket & R:R >= 1.5 Geometry (25 pts)
      3. Chip Distribution / Volume Profile POC & Trapped Ratio (20 pts)
      4. 123 Reversal + Candle + Volume-Price Confirmation (20 pts)
      5. Macro Sentiment / Fear & Greed Cycle Filter (10 pts)
    Returns {"score", "grade", "rr", "sl", "tp", "risk_pct", "veto", "summary"}.
    """
    price = float(r["price"])
    trend_dir = r.get("trend_dir", "range")
    fib = r.get("fibonacci") or {}
    fb = r.get("fibonacci_bounce") or {}
    poc = r.get("chip_poc")
    profit_pct = r.get("chip_profit_pct")
    trapped_pct = r.get("chip_trapped_pct")
    conc_pct = r.get("chip_conc_pct")
    chip_bias = r.get("chip_bias", "neutral")
    fng = _parse_fng_value()

    score = 0
    notes = []
    veto = ""
    sl_px, tp_px = None, None
    has_medallion = (r.get("medallion_side") == ("long" if side == "buy" else "short"))
    has_statarb = (r.get("statarb_side") == ("long" if side == "buy" else "short"))
    has_us_connors = (r.get("market") != "crypto" and side == "buy" and r.get("us_connors_side") == "long")
    is_verified_mr = bool(has_medallion or has_statarb or has_us_connors)

    # Cross-Sectional BTC Beta Direction Shield (proven IS PF 1.09~1.47 / OOS WR 78.5%~90.3%!)
    # Note: Do NOT apply 48H sym_ret12 veto to verified mean-reversion pullback engines (StatArb / Connors / BB ±2σ),
    # since a temporary short-term pullback relative to BTC IS the exact mean-reversion entry edge!
    if r.get("market") == "crypto" and not r.get("_skip_btc_shield"):
        btc_sh = _get_btc_regime_shield()
        btc_ret12 = float(btc_sh.get("btc_ret12") or 0.0)
        sym_ret12 = float(r.get("medallion_ret12") or 0.0)
        if side == "short" and not btc_sh.get("allow_short", True):
            veto = f"{btc_sh.get('text')}：BTC 4H強勢上攻，嚴禁做空山寨幣防軋空"
        elif side == "buy" and not btc_sh.get("allow_long", True):
            veto = f"{btc_sh.get('text')}：BTC 4H弱勢下殺，嚴禁逆勢抄底接飛刀"
        elif not is_verified_mr and side == "short" and r.get("symbol") != "BTCUSDT" and sym_ret12 > btc_ret12 + 0.01:
            veto = f"相對強弱濾網攔截：{r.get('symbol')} 近48H強於BTC ({sym_ret12*100:+.1f}% vs {btc_ret12*100:+.1f}%)，禁空強勢幣防軋空"
        elif not is_verified_mr and side == "buy" and r.get("symbol") != "BTCUSDT" and sym_ret12 < btc_ret12 - 0.01:
            veto = f"相對強弱濾網攔截：{r.get('symbol')} 近48H弱於BTC ({sym_ret12*100:+.1f}% vs {btc_ret12*100:+.1f}%)，禁買弱勢跟跌幣"

    # Institutional Perpetual Derivatives Filter: Funding Rate + 4H/12H Open Interest (OI) Crowd-Trap Shield!
    if r.get("market") == "crypto":
        deriv = binance_client.get_symbol_derivatives_context(str(r.get("symbol") or ""))
        fr_pct = deriv.get("funding_pct")
        oi_4h = deriv.get("oi_chg_4h_pct")
        r["funding_pct"] = fr_pct
        r["oi_chg_4h_pct"] = oi_4h
        r["oi_chg_12h_pct"] = deriv.get("oi_chg_12h_pct")
        r["deriv_text"] = deriv.get("deriv_text") or ""
        if fr_pct is not None:
            if side == "short":
                if fr_pct <= -0.05:
                    veto = veto or f"資金費率極度負值({fr_pct:+.4f}%)，全網空頭過度擁擠，嚴禁追空防暴力軋空"
                elif fr_pct <= -0.03 and oi_4h is not None and oi_4h >= 3.0:
                    veto = veto or f"負費率({fr_pct:+.4f}%)＋4H OI暴增({oi_4h:+.1f}%)，偵測主力誘空軋空陷阱"
                else:
                    if oi_4h is not None and oi_4h >= 1.5 and fr_pct >= -0.015:
                        score += 5
                        notes.append(f"主力增倉壓盤(OI{oi_4h:+.1f}%)")
                    if fr_pct >= 0.03:
                        score += 4
                        notes.append(f"多頭擁擠燃料(費率{fr_pct:+.3f}%)")
            else:  # buy
                if fr_pct >= 0.06:
                    veto = veto or f"資金費率極度過熱({fr_pct:+.4f}%)，全網多頭槓桿擁擠，嚴禁追多防插針清算"
                elif fr_pct >= 0.04 and oi_4h is not None and oi_4h >= 4.0 and (r.get("rsi14") or 50) >= 60:
                    veto = veto or f"高費率({fr_pct:+.4f}%)＋4H OI暴衝({oi_4h:+.1f}%)，防多頭清算瀑布"
                else:
                    if oi_4h is not None and oi_4h >= 1.5 and fr_pct <= 0.02:
                        score += 5
                        notes.append(f"低費率主力增倉(OI{oi_4h:+.1f}%)")
                    if fr_pct <= -0.02:
                        score += 4
                        notes.append(f"空頭擁擠燃料(費率{fr_pct:+.3f}%)")

    if side == "buy":
        fib_0, fib_236, fib_500, fib_618, fib_786, fib_1 = (
            fib.get("0"), fib.get("0.236"), fib.get("0.5"), fib.get("0.618"), fib.get("0.786"), fib.get("1")
        )
        has_alpha_long = (r.get("alpha_side") == "long") or is_verified_mr
        # Pillar 1: Natural Trading Trend + EMA50 Slope + 4H Confirmed Reversal (25 pts)
        confirmed_4h_bull = bool(
            r.get("tv_st_dir") == 1
            and (r.get("smc_bias") == "bullish" or r.get("smc_liq_sweep") == "bullish_sweep" or r.get("r123_bull"))
            and (r.get("candle_bias") == "bullish" or r.get("tv_vwap_bias") == "bullish")
        )
        if trend_dir == "up" or has_alpha_long:
            score += 25
            notes.append("華爾街多頭大架構" if is_verified_mr else ("EMA50多頭斜率" if has_alpha_long else "日線多頭"))
        elif confirmed_4h_bull:
            score += 24
            notes.append("4H趨勢翻多(Supertrend+SMC)")
        elif r.get("r123_bull"):
            score += 20
            notes.append("123多頭反轉")
        else:
            veto = "日線非多頭且無4H確認翻多結構"

        # Pillar 2: Verified 80% WR Institutional Engines OR Fibonacci Golden Pocket (25~35 pts)
        sl_px = round(price * 0.965, 10)
        tp_px = round(fib_236, 10) if (fib_236 and fib_236 >= price * 1.0525) else round(price * 1.06, 10)
        if has_statarb:
            score += 34
            notes.append("⚡Renaissance 1H統計套利多(" + "＋".join((r.get("statarb_triggers") or [])[:2]) + ")")
        elif has_medallion:
            score += 34
            notes.append("💎Medallion+Bollinger 4H多(" + "＋".join((r.get("medallion_triggers") or [])[:2]) + ")")
        elif has_us_connors:
            score += 35
            notes.append("🏛️美股Connors80%WR(" + "＋".join((r.get("us_connors_triggers") or [])[:2]) + ")")
        elif has_alpha_long:
            score += 25
            notes.append("高勝率Alpha(" + "＋".join((r.get("alpha_triggers") or [])[:2]) + ")")
        elif confirmed_4h_bull:
            score += 22
            notes.append("4H破底翻/結構翻多")
        elif fib_500 and fib_786 and fib_786 <= price <= fib_500:
            if fib_0 and fib_1 and fib_0 > fib_1:
                retr = (fib_0 - price) / (fib_0 - fib_1)
                if 0.56 <= retr <= 0.68:
                    score += 25
                    notes.append(f"黃金口袋({retr:.2f})")
                else:
                    score += 18
                    notes.append(f"Fib回撤({retr:.2f})")
            else:
                score += 18
        else:
            veto = veto or "未觸發高勝率Alpha或Fib回撤區"

        # Pillar 3: Chip Distribution POC & Trapped Ratio (20 pts)
        if poc:
            near_poc_sup = (price >= poc * 0.985)
            trap_cap = 95 if is_verified_mr else (88 if confirmed_4h_bull else 75)
            if trapped_pct is not None and trapped_pct >= trap_cap and not is_verified_mr:
                veto = veto or f"上方籌碼套牢盤高達{trapped_pct}%，解套賣壓過重禁做多"
            elif chip_bias == "bullish" or (near_poc_sup and (trapped_pct or 50) <= 55):
                score += 18
                notes.append(f"POC支撐(獲利盤{profit_pct}%)")
            elif near_poc_sup or confirmed_4h_bull or is_verified_mr:
                score += 12
                notes.append("貼近POC成本線" if near_poc_sup else "超賣回撤吸籌區")
            else:
                score += 5
            if conc_pct is not None and conc_pct <= 15:
                score += 2
                notes.append("籌碼高集中")
        else:
            score += 10  # neutral when volume profile unavailable

        # Pillar 4: 123 + Candle + Volume-Price (20 pts)
        # Note: US Connors 80% WR (IBS<=0.18 / CumRSI2<=15) intentionally buys INTO red capitulation bars above SMA200!
        if r.get("bear_rev") and not has_us_connors and not has_statarb:
            veto = veto or f"出現看跌反轉({r.get('bear_txt')})"
        if r.get("candle_bias") == "bullish":
            score += 10
            notes.append("止跌K")
        elif is_verified_mr:
            score += 6
        if r.get("vol_bias") == "bullish":
            score += 10
            notes.append("量價止穩")
        elif r.get("candle_bias") != "bearish" and r.get("vol_bias") != "bearish" and trend_dir == "up":
            score += 6
        elif has_us_connors:
            score += 6

        # Pillar 5: Macro Sentiment / Cycle Filter (10 pts)
        if fng is not None:
            if fng <= 15 and not r.get("r123_bull"):
                score += 2  # Extreme fear knife protection
                notes.append(f"極度恐慌(F&G={fng})減權")
            elif fng >= 82:
                score += 3
                notes.append(f"極度貪婪(F&G={fng})防見頂")
            else:
                score += 9
        else:
            score += 7

    else:  # side == "short"
        fb_236, fb_500, fb_618, fb_786 = fb.get("0.236"), fb.get("0.5"), fb.get("0.618"), fb.get("0.786")
        fib_0, fib_1 = fib.get("0"), fib.get("1")
        has_alpha_short = (r.get("alpha_side") == "short") or has_medallion or has_statarb
        # Pillar 1: Natural Trading Trend + EMA50 Slope (25 pts)
        if (trend_dir == "down" or has_alpha_short) and not r.get("r123_bull"):
            score += 25
            notes.append("華爾街空頭大架構" if (has_medallion or has_statarb) else ("EMA50空頭斜率" if has_alpha_short else "日線空頭"))
        else:
            veto = "日線非下降趨勢或出現123多頭反轉"

        # Pillar 2: Verified 80% WR Institutional Engines OR Fibonacci Bounce Golden Pocket (25~34 pts)
        sl_px = round(price * 1.035, 10)
        tp_px = round(fb_236, 10) if (fb_236 and fb_236 <= price * 0.9475) else round(price * 0.94, 10)
        if has_statarb:
            score += 34
            notes.append("⚡Renaissance 1H統計套利空(" + "＋".join((r.get("statarb_triggers") or [])[:2]) + ")")
        elif has_medallion:
            score += 34
            notes.append("💎Medallion+Bollinger 4H空(" + "＋".join((r.get("medallion_triggers") or [])[:2]) + ")")
        elif has_alpha_short:
            score += 25
            notes.append("高勝率Alpha(" + "＋".join((r.get("alpha_triggers") or [])[:2]) + ")")
        elif fb_500 and fb_786 and fb_500 <= price <= fb_786:
            if fib_0 and fib_1 and fib_0 > fib_1:
                b_ratio = (price - fib_1) / (fib_0 - fib_1)
                if 0.56 <= b_ratio <= 0.68:
                    score += 25
                    notes.append(f"空頭黃金壓力({b_ratio:.2f})")
                else:
                    score += 18
                    notes.append(f"反彈壓力({b_ratio:.2f})")
            else:
                score += 18
        else:
            veto = veto or "未觸發高勝率Alpha或Fib反彈壓力區"

        # Pillar 3: Chip Distribution POC & Trapped Overhead Supply (20 pts)
        if poc:
            below_or_at_poc = (price <= poc * 1.02)
            if profit_pct is not None and profit_pct >= 80 and price > poc * 1.03 and not is_verified_mr:
                veto = veto or f"獲利盤高達{profit_pct}%且突破POC上方，防軋空禁做空"
            elif chip_bias == "bearish" or (below_or_at_poc and (trapped_pct or 50) >= 55):
                score += 18
                notes.append(f"POC下方套牢{trapped_pct}%")
            elif below_or_at_poc or is_verified_mr:
                score += 12
                notes.append("觸及POC解套壓" if below_or_at_poc else "空頭反抽回歸壓")
            else:
                score += 5
            if conc_pct is not None and conc_pct <= 15:
                score += 2
                notes.append("籌碼集中破位")
        else:
            score += 10

        # Pillar 4: 123 + Candle + Volume-Price + Anti-Squeeze Guard (20 pts)
        if not is_verified_mr and r.get("candle_bias") == "bullish":
            veto = veto or "4H出現強勢陽線，暫不逆勢硬空"
        elif not is_verified_mr and r.get("tv_st_dir") == 1:
            veto = veto or "4H Supertrend已翻多，禁止逆勢摸頭做空防軋空"
        elif not has_alpha_short and not (r.get("bear_rev") or r.get("candle_bias") == "bearish"):
            veto = veto or "反彈區尚未出現明確受阻陰線／見頂反轉K，拒絕盲空接火車"
        if r.get("bear_rev") or r.get("candle_bias") == "bearish":
            score += 10
            notes.append("見頂/受阻K")
        elif is_verified_mr:
            score += 6
        if r.get("vol_bias") == "bearish":
            score += 10
            notes.append("量價偏空")
        elif (r.get("rsi14") or 50) >= 52 and r.get("candle_bias") != "bullish":
            score += 6
            notes.append(f"RSI反彈({r.get('rsi14')})")
        if r.get("r123_bear"):
            score = min(100, score + 4)
            notes.append("123空頭")

        # Pillar 5: Macro Sentiment / Cycle Filter (10 pts)
        if fng is not None:
            if fng <= 25:
                score += 10
                notes.append(f"恐慌順勢(F&G={fng})")
            elif fng >= 78 and r.get("bear_rev"):
                score += 10
                notes.append(f"貪婪見頂(F&G={fng})")
            else:
                score += 7
        else:
            score += 7

    # Anti-Chase RSI Exhaustion Guard (prevents shorting oversold bottoms / chasing overbought tops)
    rsi_val = r.get("rsi14")
    if rsi_val is not None:
        if side == "short" and float(rsi_val) < 30.0:
            veto = veto or f"4H RSI過低({float(rsi_val):.1f} < 30 已超賣)，嚴禁地板追空防軋空反彈"
        elif side == "buy" and float(rsi_val) > 72.0:
            veto = veto or f"4H RSI過熱({float(rsi_val):.1f} > 72 已超買)，嚴禁追高防回吐套牢"

    # TradingView Pro Suite Confluence & Market-Adaptive ATR Volatility Guard
    # 4H Crypto: cap at 4.2% (matches backtested Model B); 1D US/TW Stocks: cap at 8.0% (daily bars are 6x wider than 4H!)
    atr_pct = r.get("tv_atr_pct")
    max_atr_cap = 4.2 if r.get("market") == "crypto" else 8.0
    if atr_pct is not None and atr_pct > max_atr_cap:
        veto = veto or f"{'4H' if r.get('market')=='crypto' else '日線'} ATR波動率過高({atr_pct}% > {max_atr_cap}%)，防劇烈插針掃損"
    tv_hits = 0
    if (side == "buy" and r.get("tv_st_dir") == 1) or (side == "short" and r.get("tv_st_dir") == -1):
        tv_hits += 1
    if (side == "buy" and r.get("tv_sqz_turn") == "bullish") or (side == "short" and r.get("tv_sqz_turn") == "bearish"):
        tv_hits += 1
    if r.get("tv_adx") is not None and float(r["tv_adx"]) >= 18.0:
        tv_hits += 1
    if (side == "buy" and r.get("tv_vwap_bias") == "bullish") or (side == "short" and r.get("tv_vwap_bias") == "bearish"):
        tv_hits += 1
    if r.get("tv_text"):
        if tv_hits == 0 and not is_verified_mr:
            veto = veto or "TradingView四大專業指標(Supertrend/ADX/Squeeze/VWAP)全數背離，審慎放棄"
        elif tv_hits >= 3:
            score += 10
            notes.append(f"TV專業{tv_hits}/4強共振")
        elif tv_hits == 2:
            score += 5
            notes.append("TV專業2/4確認")

    # ATR-adaptive structural SL tailored per verified institutional engine
    if has_statarb and r.get("statarb_sl_pct"):
        sl_dist_pct = min(0.038, max(0.012, float(r["statarb_sl_pct"]) / 100.0))
        sl_px = round(price * (1.0 + sl_dist_pct if side == "short" else 1.0 - sl_dist_pct), 10)
        tp_dist = max(sl_dist_pct * 1.55, float(r.get("statarb_tp2_pct") or 2.4) / 100.0)
        tp_px = round(price * (1.0 - tp_dist if side == "short" else 1.0 + tp_dist), 10)
    elif has_us_connors and r.get("us_connors_sl_pct"):
        sl_dist_pct = min(0.085, max(0.030, float(r["us_connors_sl_pct"]) / 100.0))
        sl_px = round(price * (1.0 - sl_dist_pct), 10)
        tp_dist = max(sl_dist_pct * 1.55, float(r.get("us_connors_tp1_pct") or 2.0) * 2.0 / 100.0)
        tp_px = round(price * (1.0 + tp_dist), 10)
    elif atr_pct is not None and atr_pct > 0:
        sl_dist_pct = min(0.042, max(0.020, round(atr_pct * 2.5 / 100.0, 4)))
        sl_px = round(price * (1.0 + sl_dist_pct if side == "short" else 1.0 - sl_dist_pct), 10)
        min_tp_dist = sl_dist_pct * 1.60
        if side == "short" and (not tp_px or (price - tp_px) / price < min_tp_dist):
            tp_px = round(price * (1.0 - min_tp_dist), 10)
        elif side == "buy" and (not tp_px or (tp_px - price) / price < min_tp_dist):
            tp_px = round(price * (1.0 + min_tp_dist), 10)

    # Smart Money Concepts (SMC) Institutional Footprint Filter & Confluence
    smc_sweep = r.get("smc_liq_sweep", "none")
    smc_zone_pct = r.get("smc_zone_pct")
    if side == "buy":
        if smc_sweep == "bearish_sweep":
            veto = veto or "聰明錢SMC偵測上方流動性獵殺掃損(派發空訊)，禁逆勢做多"
        elif r.get("smc_in_bear_ob") and smc_zone_pct is not None and smc_zone_pct >= 78:
            veto = veto or f"位於深溢價區({smc_zone_pct}%)且撞擊機構空頭訂單塊OB，禁追高做多"
        if smc_sweep == "bullish_sweep":
            score += 10
            notes.append("⚡SMC下方掃損吸籌")
        if r.get("smc_in_bull_ob") or r.get("smc_in_bull_fvg"):
            score += 8
            notes.append("機構多頭OB/FVG支撐")
        if smc_zone_pct is not None and smc_zone_pct <= 48:
            score += 4
            notes.append("SMC折價區")
    else:  # short
        if smc_sweep == "bullish_sweep":
            veto = veto or "聰明錢SMC偵測下方流動性獵殺掃損(吸籌多訊)，禁地板追空"
        elif r.get("smc_in_bull_ob") and smc_zone_pct is not None and smc_zone_pct <= 22:
            veto = veto or f"位於深折價區({smc_zone_pct}%)且撞擊機構多頭訂單塊OB，禁地板追空"
        if smc_sweep == "bearish_sweep":
            score += 10
            notes.append("⚡SMC上方掃損派發")
        if r.get("smc_in_bear_ob") or r.get("smc_in_bear_fvg"):
            score += 8
            notes.append("機構空頭OB/FVG阻力")
        if smc_zone_pct is not None and smc_zone_pct >= 52:
            score += 4
            notes.append("SMC溢價區")

    # Natural Risk-Reward Geometry Check (must have R:R >= 1.5!)
    rr = 0.0
    if sl_px and tp_px:
        risk = abs(price - sl_px)
        reward = abs(tp_px - price)
        if risk > 0:
            rr = round(reward / risk, 2)
            if rr < 1.5:
                veto = veto or f"天然盈虧比 R:R={rr:.2f} < 1.5，數學期望值不足放棄進場"

    score = max(0, min(100, int(score)))
    if score >= 90:
        grade, risk_pct = "SS級", 0.025
    elif score >= 80:
        grade, risk_pct = "S級", 0.020
    elif score >= 70:
        grade, risk_pct = "A級", 0.015
    else:
        grade, risk_pct = "觀察", 0.0

    summary = f"[量化{score}分/{grade}｜R:R={rr:.2f}｜{'＋'.join(notes[:5])}]"
    return {
        "score": score,
        "grade": grade,
        "rr": rr,
        "sl": sl_px,
        "tp": tp_px,
        "risk_pct": risk_pct,
        "veto": veto,
        "summary": summary,
    }


def _apply_scan(req: ScanAllRequest, rows):
    state = load_state()
    actions_taken = []
    ai_gate_calls = 0

    for r in rows:
        if r.get("error") or r["price"] is None:
            r["ai_action"] = "觀望"
            continue
        sym = r["symbol"]
        price = float(r["price"])
        fib = r.get("fibonacci") or {}
        fib_236 = fib.get("0.236")
        fib_500 = fib.get("0.5")
        fib_786 = fib.get("0.786")
        fb = r.get("fibonacci_bounce") or {}
        fb_236 = fb.get("0.236")
        fb_500 = fb.get("0.5")
        fb_786 = fb.get("0.786")
        trend_dir = r.get("trend_dir", "range")

        pos = state["positions"].get(sym)
        pos_side = (pos or {}).get("side", "long")
        action = "hold"
        reason = "斐波區間觀望"
        stop_px = None

        if pos and pos["qty"] > 0 and pos_side == "long":
            avg_p = float(pos["avg_price"])
            fallback_sl = round(min(fib_786 * 0.995, avg_p * 0.96), 10) if fib_786 else round(avg_p * 0.96, 10)
            tr = _compute_trailing_state(pos, price, fallback_sl, atr_pct=r.get("tv_atr_pct"))
            pnl_pct, peak_pnl, new_sl = tr["pnl_pct"], tr["peak_pnl"], tr["sl_price"]
            dyn_tp = pos.get("tp_price")
            new_tp = dyn_tp or (round(fib_236, 10) if (fib_236 and fib_236 > avg_p * 1.015) else round(avg_p * 1.06, 10))
            if (
                peak_pnl != pos.get("peak_pnl_pct")
                or tr["peak_price"] != pos.get("peak_price")
                or new_sl != pos.get("sl_price")
                or new_tp != dyn_tp
                or tr["trailing_active"] != pos.get("trailing_active")
            ):
                state = update_position_meta(
                    sym,
                    peak_pnl_pct=peak_pnl,
                    peak_price=tr["peak_price"],
                    sl_price=new_sl,
                    tp_price=new_tp,
                    trailing_active=tr["trailing_active"],
                    locked_pnl_pct=tr["locked_pnl_pct"],
                )
            tp_stage_l = int(pos.get("tp_stage") or (1 if pos.get("tp1_scaled") else 0))
            age_hr_l = (time.time() - int(pos.get("opened_at") or time.time())) / 3600.0
            if tr["hit_trailing"]:
                action, reason = "sell", f"多單觸發4階保護停利線(最高{peak_pnl:+.2f}%→於{new_sl}鎖利{pnl_pct:+.2f}%)"
            elif (new_sl and price <= new_sl) or pnl_pct <= -4.5:
                action, reason = "sell", f"多單觸發結構ATR停損保護({pnl_pct:+.1f}%)"
            elif r.get("market") != "crypto" and pnl_pct >= 0.8 and r.get("us_connors_sma5") and price > float(r["us_connors_sma5"]):
                action, reason = "sell", f"🏛️美股Connors站回5日線獲利落袋({pnl_pct:+.2f}%｜SMA5={r['us_connors_sma5']})"
            elif tp_stage_l == 0 and age_hr_l >= 144.0:
                action, reason = "sell", f"多單逾6日未達TP1時間止損({pnl_pct:+.1f}%)"
            else:
                tr_tag = f"｜💎階梯鎖利{tr['locked_pnl_pct']:+.2f}%" if tr["trailing_active"] and tr["locked_pnl_pct"] is not None else ""
                reason = f"多單持倉中({pnl_pct:+.1f}%｜SL:{new_sl}{tr_tag})"
        elif pos and pos["qty"] > 0 and pos_side == "short":
            avg_p = float(pos["avg_price"])
            fallback_sl = round(min(fb_786 * 1.005, avg_p * 1.035), 10) if fb_786 else round(avg_p * 1.035, 10)
            tr = _compute_trailing_state(pos, price, fallback_sl, atr_pct=r.get("tv_atr_pct"))
            pnl_pct, peak_pnl, new_sl = tr["pnl_pct"], tr["peak_pnl"], tr["sl_price"]
            dyn_tp = pos.get("tp_price")
            new_tp = dyn_tp or (round(fb_236, 10) if (fb_236 and fb_236 < avg_p * 0.982) else round(avg_p * 0.94, 10))
            if (
                peak_pnl != pos.get("peak_pnl_pct")
                or tr["peak_price"] != pos.get("peak_price")
                or new_sl != pos.get("sl_price")
                or new_tp != dyn_tp
                or tr["trailing_active"] != pos.get("trailing_active")
            ):
                state = update_position_meta(
                    sym,
                    peak_pnl_pct=peak_pnl,
                    peak_price=tr["peak_price"],
                    sl_price=new_sl,
                    tp_price=new_tp,
                    trailing_active=tr["trailing_active"],
                    locked_pnl_pct=tr["locked_pnl_pct"],
                )
            tp_stage_s = int(pos.get("tp_stage") or (1 if pos.get("tp1_scaled") else 0))
            age_hr_s = (time.time() - int(pos.get("opened_at") or time.time())) / 3600.0
            if tr["hit_trailing"]:
                action, reason = "cover", f"空單觸發4階保護停利線(最高{peak_pnl:+.2f}%→於{new_sl}鎖利{pnl_pct:+.2f}%)"
            elif (new_sl and price >= new_sl) or pnl_pct <= -4.5:
                action, reason = "cover", f"空單觸發結構ATR停損保護({pnl_pct:+.1f}%)"
            elif tp_stage_s == 0 and age_hr_s >= 144.0:
                action, reason = "cover", f"空單逾6日未達TP1時間止損({pnl_pct:+.1f}%)"
            else:
                tr_tag = f"｜💎階梯鎖利{tr['locked_pnl_pct']:+.2f}%" if tr["trailing_active"] and tr["locked_pnl_pct"] is not None else ""
                reason = f"空單持倉中({pnl_pct:+.1f}%｜SL:{new_sl}{tr_tag})"
        else:
            if r.get("is_stable_or_flat"):
                reason = f"振幅過低({r.get('range_pct', 0)}%)，自動排除穩定幣/無波動標的"
            else:
                max_pos = int(AUTO_CFG.get("max_positions", 12))
                per_mkt_cap = max(4, max_pos // 2)
                daily_limit = float(AUTO_CFG.get("daily_loss_limit_pct", -10.0))
                min_qscore = int(AUTO_CFG.get("min_quant_score", 76))
                cur_daily_pnl = _daily_realized_pnl_pct(state)
                all_pos_map = state.get("positions") or {}
                open_cnt = len(all_pos_map)
                cur_is_crypto = (r.get("market") == "crypto")
                mkt_open_cnt = sum(
                    1 for psym, pv in all_pos_map.items()
                    if ((pv.get("market") or ("crypto" if psym.endswith("USDT") else "us")) == "crypto") == cur_is_crypto
                )

                last_t = next((t for t in state.get("trades", []) if t.get("symbol") == sym), None)
                # Institutional Asymmetric Cooldown: 24H (86400s) after a loss (prevents revenge trading!), 1H (3600s) after a win
                last_was_loss = bool(last_t and last_t.get("pnl") is not None and float(last_t["pnl"]) <= 0)
                cool_sec = 86400 if last_was_loss else 3600
                recently_traded = bool(last_t and (int(time.time()) - int(last_t.get("time", 0))) < cool_sec)
                in_long_zone = bool(fib_500 and fib_786 and fib_786 <= price <= fib_500)
                in_short_zone = bool(fb_500 and fb_786 and fb_500 <= price <= fb_786)
                alpha_side = r.get("alpha_side")
                q_risk_pct = 0.02
                q_tp_px = None

                # Liquidity filter for crypto: block thin illiquid altcoins (< $15M 24H volume)
                low_liq_crypto = False
                if r.get("market") == "crypto":
                    vols24 = binance_client.get_futures_24h_volumes()
                    if vols24 and float(vols24.get(sym, 0.0)) < binance_client.MIN_FUTURES_24H_VOL_USDT:
                        low_liq_crypto = True

                if cur_daily_pnl <= daily_limit:
                    reason = f"🛡️ 觸發單日風控熔斷(今日已實現{cur_daily_pnl:+.2f}% <= {daily_limit}%)，今日暫停開新倉"
                elif mkt_open_cnt >= per_mkt_cap or open_cnt >= max_pos:
                    mkt_lbl = "幣圈" if cur_is_crypto else "美股"
                    reason = f"🛡️ 已達{mkt_lbl}獨立持倉上限({mkt_open_cnt}/{per_mkt_cap}檔｜總{open_cnt}/{max_pos})，控管組合曝險"
                elif low_liq_crypto:
                    reason = "🛡️ 低流動性山寨幣濾網（24H合約成交額 < 1,500萬 USDT，拒做插針垃圾幣）"
                elif recently_traded and (r.get("medallion_side") or r.get("statarb_side") or r.get("us_connors_side") or alpha_side or in_long_zone or in_short_zone):
                    reason = f"剛{'停損過，24小時' if last_was_loss else '獲利平倉，1小時'}冷卻保護中（杜絕同幣反覆被洗）"
                elif state["cash"] >= min(req.order_amount, 200.0):
                    cand_side = None
                    med_side = r.get("medallion_side")
                    sa_side = r.get("statarb_side")
                    usc_side = r.get("us_connors_side")
                    if r.get("market") == "crypto":
                        # CRYPTO VERIFIED 80% WR MULTI-ENGINE GATE:
                        # 1) 4H Medallion RS-Connors + John Bollinger ±2σ (OOS WR 79.1%~90.3% / PF 2.02~4.70)
                        # 2) 1H Renaissance BTC-Residual StatArb + 4H Trend Gate (IS PF 1.47 / OOS WR 80.9% / PF 1.74)
                        if med_side == "long" or sa_side == "long":
                            cand_side = "buy"
                        elif med_side == "short" or sa_side == "short":
                            cand_side = "short"
                        else:
                            reason = "等待華爾街80%勝率三核心訊號（1H統計套利 / 4H Medallion / 4H布林±2σ收回）"
                    else:
                        # US/TW Stocks: Verified 80% WR Connors Triple-Core (CumRSI2<=15 / IBS<=0.18 / Double-7) + Trend Pullback
                        confirmed_4h_bull = bool(
                            r.get("tv_st_dir") == 1
                            and (r.get("smc_bias") == "bullish" or r.get("smc_liq_sweep") == "bullish_sweep" or r.get("r123_bull"))
                            and (r.get("candle_bias") == "bullish" or r.get("tv_vwap_bias") == "bullish")
                            and not r.get("bear_rev")
                        )
                        if usc_side == "long":
                            cand_side = "buy"
                        elif med_side == "long":
                            cand_side = "buy"
                        elif med_side == "short":
                            cand_side = "short"
                        elif alpha_side == "long":
                            cand_side = "buy"
                        elif alpha_side == "short" and trend_dir != "up" and r.get("tv_st_dir") != 1:
                            cand_side = "short"
                        elif confirmed_4h_bull and (r.get("rsi14") is None or 35.0 <= float(r["rsi14"]) <= 66.0):
                            cand_side = "buy"
                        elif (trend_dir == "up" or r.get("r123_bull")) and r.get("alpha_slope_dir") == "up" and in_long_zone and (r.get("candle_bias") == "bullish" or r.get("vol_bias") == "bullish"):
                            cand_side = "buy"

                    if cand_side:
                        q = _evaluate_quant_confluence(r, cand_side)
                        r["quant_score"] = q["score"]
                        r["quant_rr"] = q["rr"]
                        if q["veto"]:
                            reason = f"量化風控攔截({q['score']}分)：{q['veto']}"
                        elif q["score"] < min_qscore:
                            reason = f"多因子共振分數不足({q['score']}/{min_qscore}分)｜{q['summary']}"
                        else:
                            action = cand_side
                            # Use ATR-adaptive structural SL (3.2%~5.0%) from quant confluence engine!
                            stop_px = q["sl"] or round(price * (1.035 if cand_side == "short" else 0.965), 10)
                            q_tp_px = q["tp"] or round(price * (0.94 if cand_side == "short" else 1.06), 10)
                            q_risk_pct = q["risk_pct"]
                            side_cn = "順勢做多" if cand_side == "buy" else "順勢做空"
                            alpha_tag = f"｜{r.get('alpha_text')}" if r.get("alpha_text") else ""
                            reason = f"{side_cn} {q['summary']}{alpha_tag}"

        # AI risk gate: BUY & SHORT entries wait for AI approval; exits (sell/cover) are never delayed.
        ai_gate_conf: Optional[int] = None
        ai_gate_lev: Optional[int] = None
        if action in ("buy", "short") and req.ai_gate and req.auto_execute:
            if ai_gate_calls >= 6:
                action = "hold"
                reason = "本輪AI審核配額已滿(6檔)，下輪60秒自動接續審核"
                gate, gate_err = None, "quota"
            else:
                ai_gate_calls += 1
                gate, gate_err = ask_ollama_gate(r, req.ollama_model, state.get("trades", []), proposal_side=action)
            side_cn = "做空" if action == "short" else "做多"
            if gate is None and gate_err == "quota":
                pass
            elif gate is None:
                # Resilience: if institutional quant confluence is SS-Grade (>=90/100), allow safe quant fallback during cloud AI outage
                if (r.get("quant_score") or 0) >= 90:
                    ai_gate_conf = int(r.get("quant_score") or 90)
                    reason += f"｜AI暫時無回應，啟動量化SS級({r.get('quant_score')}分)自動備援核准"
                else:
                    action = "hold"
                    reason = f"AI審核無回應，安全觀望（{gate_err[:60]}）"
            elif not gate["approve"]:
                action = "hold"
                reason = f"AI({gate['model']})否決{side_cn}：{gate['reason']}"
            else:
                ai_gate_conf = gate.get("confidence")
                ai_gate_lev = gate.get("recommended_leverage")
                reason += f"｜AI({gate['model']})核准{side_cn}(信心{ai_gate_conf}%/建議{ai_gate_lev}x)：{gate['reason']}"

        r["ai_action"] = (
            "🟢 做多" if action == "buy"
            else "🔴 平多" if action == "sell"
            else "🟣 做空" if action == "short"
            else "🔵 平空" if action == "cover"
            else reason
        )

        def _calc_dynamic_order_amt(cur_state: Dict[str, Any], stop_p: Optional[float], px: float, risk_pct: float, is_short_side: bool, atr_val: Optional[float] = None) -> float:
            pos_val = sum(
                float(pv.get("margin") or (float(pv.get("qty") or 0) * float(pv.get("avg_price") or 0)))
                for pv in (cur_state.get("positions") or {}).values()
            )
            total_eq = max(float(cur_state.get("cash") or 0.0) + pos_val, float(cur_state.get("initial_cash") or 2000.0))
            pct = float(AUTO_CFG.get("position_pct", 8.0)) / 100.0
            # Scale smoothly by quant conviction (1.5% -> 0.85x, 2.0% -> 1.0x, 2.5% -> 1.15x)
            conv_mult = max(0.75, min(1.20, risk_pct / 0.02)) if risk_pct > 0 else 1.0
            # Wall Street Volatility-Parity Scaling: cap noisy high-ATR altcoins automatically!
            vol_mult = 1.0
            if atr_val is not None and atr_val > 0:
                if atr_val > 4.0:
                    vol_mult = 0.55
                elif atr_val > 2.4:
                    vol_mult = 0.80
            target = round(total_eq * pct * conv_mult * vol_mult, 2)
            # Also honor ATR / Fractional Kelly cap if tighter
            if stop_p and px > 0:
                sl_d = ((stop_p - px) / px) if is_short_side else ((px - stop_p) / px)
                if sl_d >= 0.005:
                    target = min(target, round((total_eq * risk_pct) / sl_d, 2))
            # Never exceed 10% of equity per single base entry or available cash
            max_single = round(total_eq * 0.10, 2)
            avail = float(cur_state.get("cash") or 0.0)
            return round(max(0.0, min(target, max_single, avail)), 2)

        row_atr_pct = r.get("tv_atr_pct")
        # Recent closed-trade win rate (only activates throttle when >= 6 closed trades exist)
        _rec_closed = [t for t in (state.get("trades") or []) if t.get("pnl") is not None][:15]
        _recent_wr = (
            round(sum(1 for t in _rec_closed if float(t["pnl"]) > 0) / len(_rec_closed) * 100.0, 1)
            if len(_rec_closed) >= 6 else None
        )
        if req.auto_execute and action == "buy" and state["cash"] >= 200.0:
            buy_amt = _calc_dynamic_order_amt(state, stop_px, price, q_risk_pct, False, row_atr_pct)
            if buy_amt >= 200.0:
                reason += f"（動態波動平價倉位｜風險{q_risk_pct*100:.1f}%，停損{stop_px or price*0.96:.4f}，投入{buy_amt:.1f}）"
                state = execute_paper_trade(
                    market=r["market"], symbol=sym, side="buy", price=price,
                    amount=buy_amt,
                    note=f"[AI機構多因子做多] {reason}",
                )
                init_sl = round(max(stop_px or (price * 0.96), price * 0.95), 10)
                init_tp = round(q_tp_px or fib_236 or (price * 1.05), 10)
                state = update_position_meta(sym, sl_price=init_sl, tp_price=init_tp, peak_pnl_pct=0.0, peak_price=price)
                actions_taken.append(f"做多 {sym} @ {price} (${buy_amt:.0f})")
                if r["market"] != "crypto" and r.get("us_connors_side") == "long":
                    line_notifier.notify_async(
                        "US_SIGNAL",
                        f"🏛️ 美股 80% 勝率買點觸發：{sym} ({r.get('label', sym)})\n📍 價格：${price}｜量化 {r.get('quant_score')} 分\n🧠 {'＋'.join((r.get('us_connors_triggers') or [])[:2])}\n🛡️ 建議停損：${init_sl}｜目標：站回5日線(${r.get('us_connors_sma5')})或TP1",
                    )
                if r["market"] == "crypto" and binance_client.BINANCE_CFG.get("live_enabled"):
                    try:
                        ok_bn, msg_bn = binance_client.mirror_trade_to_binance(
                            sym, "buy", price, sl_price=init_sl,
                            quant_score=r.get("quant_score"), atr_pct=row_atr_pct,
                            ai_confidence=ai_gate_conf, ai_leverage=ai_gate_lev, recent_win_rate=_recent_wr,
                        )
                        if ok_bn:
                            actions_taken.append(msg_bn)
                    except Exception:
                        pass
                if r["market"] == "crypto" and pionex_client.PIONEX_CFG.get("live_enabled"):
                    try:
                        ok_px, msg_px = pionex_client.mirror_trade_to_pionex(
                            sym, "buy", price, sl_price=init_sl,
                            quant_score=r.get("quant_score"), atr_pct=row_atr_pct,
                        )
                        if ok_px:
                            actions_taken.append(msg_px)
                    except Exception:
                        pass
        elif req.auto_execute and action == "short" and state["cash"] >= 200.0:
            short_amt = _calc_dynamic_order_amt(state, stop_px, price, q_risk_pct, True, row_atr_pct)
            if short_amt >= 200.0:
                reason += f"（動態波動平價倉位｜風險{q_risk_pct*100:.1f}%，空單停損{stop_px or price*1.035:.4f}，保證金{short_amt:.1f}）"
                state = execute_paper_trade(
                    market=r["market"], symbol=sym, side="short", price=price,
                    amount=short_amt,
                    note=f"[AI機構多因子做空] {reason}",
                )
                init_sl = round(min(stop_px or (price * 1.035), price * 1.045), 10)
                init_tp = round(q_tp_px or fb_236 or (price * 0.95), 10)
                state = update_position_meta(sym, sl_price=init_sl, tp_price=init_tp, peak_pnl_pct=0.0, peak_price=price)
                actions_taken.append(f"做空 {sym} @ {price} (${short_amt:.0f})")
                if r["market"] == "crypto" and binance_client.BINANCE_CFG.get("live_enabled"):
                    try:
                        ok_bn, msg_bn = binance_client.mirror_trade_to_binance(
                            sym, "short", price, sl_price=init_sl,
                            quant_score=r.get("quant_score"), atr_pct=row_atr_pct,
                            ai_confidence=ai_gate_conf, ai_leverage=ai_gate_lev, recent_win_rate=_recent_wr,
                        )
                        if ok_bn:
                            actions_taken.append(msg_bn)
                    except Exception:
                        pass
                if r["market"] == "crypto" and pionex_client.PIONEX_CFG.get("live_enabled"):
                    try:
                        ok_px, msg_px = pionex_client.mirror_trade_to_pionex(
                            sym, "short", price, sl_price=init_sl,
                            quant_score=r.get("quant_score"), atr_pct=row_atr_pct,
                        )
                        if ok_px:
                            actions_taken.append(msg_px)
                    except Exception:
                        pass
        elif req.auto_execute and action == "sell" and pos and pos_side == "long":
            state = execute_paper_trade(
                market=r["market"], symbol=sym, side="sell", price=price,
                amount=pos["qty"] * price,
                note=f"[AI斐波平多] {reason}",
            )
            actions_taken.append(f"平多 {sym} @ {price}")
            if r["market"] == "crypto" and binance_client.BINANCE_CFG.get("live_enabled"):
                try:
                    ok_bn, msg_bn = binance_client.mirror_trade_to_binance(sym, "sell", price)
                    if ok_bn:
                        actions_taken.append(msg_bn)
                except Exception:
                    pass
            if r["market"] == "crypto" and pionex_client.PIONEX_CFG.get("live_enabled"):
                try:
                    ok_px, msg_px = pionex_client.mirror_trade_to_pionex(sym, "sell", price)
                    if ok_px:
                        actions_taken.append(msg_px)
                except Exception:
                    pass
            reflect_and_learn_async(
                state.get("trades", []),
                AUTO_CFG.get("ollama_model") or "qwen3.5:9b",
                LIVE_NEWS_STATE.get("headlines"),
                LIVE_NEWS_STATE.get("fxh", ""),
            )
        elif req.auto_execute and action == "cover" and pos and pos_side == "short":
            state = execute_paper_trade(
                market=r["market"], symbol=sym, side="cover", price=price,
                amount=pos["qty"] * price,
                note=f"[AI斐波平空] {reason}",
            )
            actions_taken.append(f"平空 {sym} @ {price}")
            if r["market"] == "crypto" and binance_client.BINANCE_CFG.get("live_enabled"):
                try:
                    ok_bn, msg_bn = binance_client.mirror_trade_to_binance(sym, "cover", price)
                    if ok_bn:
                        actions_taken.append(msg_bn)
                except Exception:
                    pass
            if r["market"] == "crypto" and pionex_client.PIONEX_CFG.get("live_enabled"):
                try:
                    ok_px, msg_px = pionex_client.mirror_trade_to_pionex(sym, "cover", price)
                    if ok_px:
                        actions_taken.append(msg_px)
                except Exception:
                    pass
            reflect_and_learn_async(
                state.get("trades", []),
                AUTO_CFG.get("ollama_model") or "qwen3.5:9b",
                LIVE_NEWS_STATE.get("headlines"),
                LIVE_NEWS_STATE.get("fxh", ""),
            )

    return {"rows": rows, "actions_taken": actions_taken, "state": state}


# ---------------- Real-time background auto-trader ----------------
# Signals are acted on as soon as they appear (no fixed 30-minute wait).
# Crypto: checked every 15s (Binance has generous limits). Stocks: every 120s (free quote source limits).
AUTO_CFG: Dict[str, Any] = {
    "enabled": True, "order_amount": 400.0, "position_pct": 4.0, "crypto_sec": 60, "stock_sec": 120,
    "ai_gate": True, "ollama_model": "crypto-trader-ai:latest",
    "trailing_enabled": True, "trailing_activate_pct": 2.0, "trailing_callback_pct": 1.8,
    "pyramid_enabled": False, "min_quant_score": 76, "max_positions": 12, "daily_loss_limit_pct": -4.0,
}
AUTO_STATUS: Dict[str, Any] = {
    "crypto": {"last_run": None, "error": ""},
    "stock": {"last_run": None, "error": ""},
    "ws": {"connected": False, "ticks": 0, "last_tick": None, "error": ""},
    "ms_patrol": {"connected": False, "ticks": 0, "last_ms": 0, "latency_ms": 0.0, "watched": [], "error": ""},
    "recent_actions": [],
}
_CRYPTO_SNAPSHOT: Dict[str, Dict[str, Any]] = {}
_SNAP_LOCK = threading.Lock()
_TICK_HISTORY: Dict[str, list] = {}  # sym -> list of (ts, price) over last 20s for millisecond flash-move detection
_MS_PRICES: Dict[str, float] = {}  # sym -> latest millisecond mid-price from @bookTicker
_MS_CLOSE_INFLIGHT: set = set()
_MS_CLOSE_LOCK = threading.Lock()
_ORPHAN_POS_LOCK = threading.Lock()
_ORPHAN_BINANCE_POSITIONS: Dict[str, Dict[str, Any]] = {}  # Live Binance positions NOT in paper_journal.json -> auto-adopted!


def _reconcile_binance_orphans() -> list:
    """Detect any live Binance Futures positions missing from paper_journal.json (e.g. after paper reset
    or manual Binance App entry), automatically ensure native Algo SL, and enroll them in millisecond TP1-TP4 patrol!
    """
    if not binance_client.BINANCE_CFG.get("live_enabled"):
        with _ORPHAN_POS_LOCK:
            _ORPHAN_BINANCE_POSITIONS.clear()
        return []
    snap = binance_client.get_live_snapshot()
    if not snap.get("ok"):
        return []
    bn_pos_list = snap.get("futures_positions") or []
    paper_syms = {
        k.upper()
        for k, v in (load_state().get("positions") or {}).items()
        if float(v.get("qty") or 0) > 0
    }
    active_bn_syms = {str(p.get("symbol") or "").upper() for p in bn_pos_list if float(p.get("size") or 0) > 0}

    with _ORPHAN_POS_LOCK:
        for stale in list(_ORPHAN_BINANCE_POSITIONS.keys()):
            if stale not in active_bn_syms or stale in paper_syms:
                _ORPHAN_BINANCE_POSITIONS.pop(stale, None)

    adopted_now = []
    for bp in bn_pos_list:
        sym = str(bp.get("symbol") or "").upper()
        if not sym or sym in paper_syms or float(bp.get("size") or 0) <= 0:
            continue
        with _ORPHAN_POS_LOCK:
            already = _ORPHAN_BINANCE_POSITIONS.get(sym)
        if already:
            # Refresh live mark/size metadata
            with _ORPHAN_POS_LOCK:
                if sym in _ORPHAN_BINANCE_POSITIONS:
                    _ORPHAN_BINANCE_POSITIONS[sym]["size"] = float(bp.get("size") or 0)
                    _ORPHAN_BINANCE_POSITIONS[sym]["upnl"] = float(bp.get("unRealizedProfit") or 0)
            continue

        with _SNAP_LOCK:
            atr_v = (_CRYPTO_SNAPSHOT.get(sym) or {}).get("tv_atr_pct")
        ok_sl, sl_px, sl_tag = binance_client.ensure_native_sl_for_position(bp, atr_pct=atr_v)
        entry_p = float(bp.get("entryPrice") or 0.0)
        mark_p = float(bp.get("markPrice") or entry_p)
        side_l = "short" if str(bp.get("side") or "").upper() == "SHORT" else "long"
        rec = {
            "symbol": sym,
            "side": side_l,
            "avg_price": entry_p,
            "size": float(bp.get("size") or 0),
            "leverage": int(bp.get("leverage") or 1),
            "sl_price": sl_px if sl_px > 0 else None,
            "sl_status": sl_tag,
            "peak_pnl_pct": 0.0,
            "peak_price": mark_p,
            "tp_stage": 0,
            "trailing_active": False,
            "locked_pnl_pct": None,
            "upnl": float(bp.get("unRealizedProfit") or 0.0),
            "adopted_at": int(time.time()),
        }
        with _ORPHAN_POS_LOCK:
            _ORPHAN_BINANCE_POSITIONS[sym] = rec
        adopted_now.append(rec)
        sl_note = f"沿用既有原生止損 {sl_px}" if sl_tag == "existing" else (f"已自動補掛原生止損 {sl_px}" if sl_tag == "attached_new" else f"止損檢查({sl_tag})")
        _record_actions([f"🛡️ 自動接管幣安孤兒倉位：{sym} {side_l.upper()} ({rec['leverage']}x｜{sl_note})"])
        line_notifier.notify_async(
            "ORPHAN_ADOPT",
            f"🛡️ 偵測到幣安孤兒倉位，已自動接管毫秒巡檢與4階止盈保護！\n📌 標的：{sym} {side_l.upper()} ({rec['leverage']}x)\n📍 均價：{entry_p}｜目前浮盈：{rec['upnl']:+.2f} USDT\n🔒 {sl_note}",
            dedup_key=f"orphan_{sym}",
            cooldown_sec=1800,
        )

    with _ORPHAN_POS_LOCK:
        return list(_ORPHAN_BINANCE_POSITIONS.values())


def _ms_eval_orphan_binance_pos(sym: str, price: float) -> None:
    """Millisecond breathable 4-stage TP1-TP4 + SL protection for adopted Binance-only orphan positions."""
    if not binance_client.BINANCE_CFG.get("live_enabled") or price <= 0:
        return
    with _ORPHAN_POS_LOCK:
        pos = dict(_ORPHAN_BINANCE_POSITIONS.get(sym) or {})
    if not pos:
        return
    pos_side = pos.get("side", "long")
    avg_p = float(pos.get("avg_price") or 0)
    if avg_p <= 0:
        return
    with _SNAP_LOCK:
        atr_v = (_CRYPTO_SNAPSHOT.get(sym) or {}).get("tv_atr_pct")
    tr = _compute_trailing_state(pos, price, atr_pct=atr_v)
    pnl_pct, new_sl = tr["pnl_pct"], tr["sl_price"]

    # Update orphan tracking state in RAM
    with _ORPHAN_POS_LOCK:
        cur = _ORPHAN_BINANCE_POSITIONS.get(sym)
        if not cur:
            return
        old_peak = float(cur.get("peak_pnl_pct") or 0.0)
        if tr["peak_pnl"] >= old_peak + 0.10 or (tr["trailing_active"] and not cur.get("trailing_active")):
            cur["peak_pnl_pct"] = tr["peak_pnl"]
            cur["peak_price"] = tr["peak_price"]
            cur["sl_price"] = new_sl
            cur["trailing_active"] = tr["trailing_active"]
            cur["locked_pnl_pct"] = tr["locked_pnl_pct"]
            if tr["trailing_active"] and new_sl:
                threading.Thread(target=binance_client.sync_binance_trailing_sl, args=(sym, new_sl), daemon=True).start()

    # 4-Stage TP1-TP3 partial harvest directly on Binance
    tp_stage = int(pos.get("tp_stage") or 0)
    if tp_stage < 3:
        a_p = max(0.8, min(3.2, float(atr_v))) if (atr_v and float(atr_v) > 0) else 1.8
        t1_pct = round(max(1.1, min(2.4, a_p * 0.95)), 2)
        t2_pct = round(max(2.4, min(4.8, a_p * 2.00)), 2)
        t3_pct = round(max(4.8, min(8.0, a_p * 3.50)), 2)
        next_s = None
        if tp_stage == 0 and pnl_pct >= t1_pct:
            next_s = (1, 0.45, 0.35, f"TP1(+{t1_pct}%)落袋45%→保本+0.35%")
        elif tp_stage == 1 and pnl_pct >= t2_pct:
            next_s = (2, 0.5455, round(t1_pct * 0.85, 2), f"TP2(+{t2_pct}%)落袋30%")
        elif tp_stage == 2 and pnl_pct >= t3_pct:
            next_s = (3, 0.60, round(t2_pct * 0.85, 2), f"TP3(+{t3_pct}%)落袋15%→TP4吊燈")
        if next_s is not None:
            sn, cf, lp, dtxt = next_s
            lk = f"orphan_tp{sn}:{sym}"
            with _MS_CLOSE_LOCK:
                if lk not in _MS_CLOSE_INFLIGHT:
                    _MS_CLOSE_INFLIGHT.add(lk)
                    def _run_orphan_tp(s=sym, sp=pos_side, px=price, ap=avg_p, stage_n=sn, frac=cf, lock_p=lp, desc=dtxt, key=lk):
                        try:
                            c_side = "cover" if sp == "short" else "sell"
                            new_lsl = round(ap * (1.0 - lock_p / 100.0 if sp == "short" else 1.0 + lock_p / 100.0), 10)
                            ok_bn, msg_bn = binance_client.mirror_trade_to_binance(s, c_side, px, partial_ratio=frac)
                            binance_client.sync_binance_trailing_sl(s, new_lsl)
                            with _ORPHAN_POS_LOCK:
                                if s in _ORPHAN_BINANCE_POSITIONS:
                                    _ORPHAN_BINANCE_POSITIONS[s]["tp_stage"] = stage_n
                                    _ORPHAN_BINANCE_POSITIONS[s]["sl_price"] = new_lsl
                                    _ORPHAN_BINANCE_POSITIONS[s]["trailing_active"] = True
                                    _ORPHAN_BINANCE_POSITIONS[s]["locked_pnl_pct"] = lock_p
                            _record_actions([f"🛡️💎 孤兒倉位 {s} {desc} ({msg_bn})"])
                        finally:
                            with _MS_CLOSE_LOCK:
                                _MS_CLOSE_INFLIGHT.discard(key)
                    threading.Thread(target=_run_orphan_tp, daemon=True, name=f"orphan-tp{sn}-{sym}").start()
                    return

    # Trailing lock or hard SL close directly on Binance
    hit_close = False
    c_reason = ""
    if tr["hit_trailing"]:
        hit_close, c_reason = True, f"孤兒倉位觸發4階保護停利 {new_sl:.6g} ({pnl_pct:+.2f}%)"
    elif pos_side == "short" and ((new_sl and price >= new_sl) or pnl_pct <= -4.5):
        hit_close, c_reason = True, f"孤兒空單觸發硬停損 ({pnl_pct:+.2f}%)"
    elif pos_side == "long" and ((new_sl and price <= new_sl) or pnl_pct <= -4.5):
        hit_close, c_reason = True, f"孤兒多單觸發硬停損 ({pnl_pct:+.2f}%)"
    if hit_close:
        lk = f"orphan_close:{sym}"
        with _MS_CLOSE_LOCK:
            if lk in _MS_CLOSE_INFLIGHT:
                return
            _MS_CLOSE_INFLIGHT.add(lk)
        def _run_orphan_close(s=sym, sp=pos_side, px=price, rsn=c_reason, key=lk):
            try:
                c_side = "cover" if sp == "short" else "sell"
                ok_bn, msg_bn = binance_client.mirror_trade_to_binance(s, c_side, px)
                with _ORPHAN_POS_LOCK:
                    _ORPHAN_BINANCE_POSITIONS.pop(s, None)
                _record_actions([f"🛡️⚡ {rsn}｜{msg_bn}"])
            finally:
                with _MS_CLOSE_LOCK:
                    _MS_CLOSE_INFLIGHT.discard(key)
        threading.Thread(target=_run_orphan_close, daemon=True, name=f"orphan-close-{sym}").start()


def _binance_orphan_guard_loop():
    """Every 60s, reconcile live Binance positions against paper_journal so ZERO live positions ever go unguarded."""
    _AUTO_STOP.wait(12)
    while not _AUTO_STOP.is_set():
        try:
            _reconcile_binance_orphans()
        except Exception:
            pass
        _AUTO_STOP.wait(60)


def _try_pyramid_scale_in(sym: str, pos: Dict[str, Any], price: float, snap: Dict[str, Any] | None = None) -> Optional[str]:
    """Professional Institutional Pyramiding (滾倉加碼 — Jesse Livermore / Turtle Trading):
    - NEVER adds to a losing position.
    - Layer 1 (+2.0% profit): adds 60% of base order_amount, immediately locks whole-position SL at >= +0.45% above NEW avg_price.
    - Layer 2 (+4.2% profit): adds 40% of base order_amount, immediately locks whole-position SL at >= +1.50% above NEW avg_price.
    - Positive pyramid ratio (1.0 : 0.6 : 0.4) guarantees zero principal risk after scaling in!
    """
    if not AUTO_CFG.get("pyramid_enabled", True) or not AUTO_CFG.get("enabled", True):
        return None
    p_cnt = int(pos.get("pyramid_count") or 0)
    if p_cnt >= 2:
        return None
    avg_p = float(pos.get("avg_price") or 0)
    if avg_p <= 0 or price <= 0:
        return None
    pos_side = pos.get("side", "long")
    is_short = (pos_side == "short")
    pnl_pct = ((avg_p - price) / avg_p * 100.0) if is_short else ((price - avg_p) / avg_p * 100.0)

    # Layer milestones & scaling ratios (1.0 -> +0.6 -> +0.4)
    if p_cnt == 0 and pnl_pct >= 2.0:
        scale_ratio, lock_floor_pct, next_layer = 0.60, 0.45, 1
    elif p_cnt == 1 and pnl_pct >= 4.2:
        scale_ratio, lock_floor_pct, next_layer = 0.40, 1.50, 2
    else:
        return None

    # Do not pyramid if immediate reversal signal is active on snapshot
    if snap:
        if is_short and snap.get("candle_bias") == "bullish":
            return None
        if (not is_short) and snap.get("bear_rev"):
            return None

    cur_notional = float(pos.get("margin") or (float(pos.get("qty") or 0) * avg_p))
    orig_base = (cur_notional / 1.60) if p_cnt == 1 else cur_notional
    add_amt = round(max(orig_base, float(AUTO_CFG.get("order_amount", 400.0))) * scale_ratio, 2)
    if add_amt < 50.0:
        return None

    with TRADE_LOCK:
        st = load_state()
        cur_pos = (st.get("positions") or {}).get(sym)
        if not cur_pos or int(cur_pos.get("pyramid_count") or 0) != p_cnt:
            return None
        if float(st.get("cash") or 0) < add_amt:
            return None
        mkt = cur_pos.get("market") or ("crypto" if sym.endswith("USDT") else "us")
        add_side = "short" if is_short else "buy"
        lbl = "空單滾倉" if is_short else "多單滾倉"
        st = execute_paper_trade(
            market=mkt,
            symbol=sym,
            side=add_side,
            price=price,
            amount=add_amt,
            note=f"[🔥專業滾倉第{next_layer}層] 浮盈{pnl_pct:+.2f}%金字塔加碼{int(scale_ratio*100)}%({add_amt:.0f})，整倉保本鎖利>={lock_floor_pct}%",
        )
        new_pos = (st.get("positions") or {}).get(sym)
        if new_pos:
            new_avg = float(new_pos.get("avg_price") or price)
            cur_sl = new_pos.get("sl_price")
            if is_short:
                floor_sl = round(new_avg * (1.0 - lock_floor_pct / 100.0), 10)
                safe_sl = round(min(cur_sl, floor_sl), 10) if cur_sl else floor_sl
                # Ensure SL stays at least 0.65% above live price so pyramid isn't immediately stopped by noise
                safe_sl = round(max(safe_sl, price * 1.0065), 10) if safe_sl <= price * 1.0065 else safe_sl
                new_locked = round((new_avg - safe_sl) / new_avg * 100.0, 2)
            else:
                floor_sl = round(new_avg * (1.0 + lock_floor_pct / 100.0), 10)
                safe_sl = round(max(cur_sl, floor_sl), 10) if cur_sl else floor_sl
                safe_sl = round(min(safe_sl, price * 0.9935), 10) if safe_sl >= price * 0.9935 else safe_sl
                new_locked = round((safe_sl - new_avg) / new_avg * 100.0, 2)
            update_position_meta(
                sym,
                pyramid_count=next_layer,
                sl_price=safe_sl,
                trailing_active=True,
                locked_pnl_pct=new_locked,
                peak_price=price,
                peak_pnl_pct=round(((new_avg - price) / new_avg * 100.0) if is_short else ((price - new_avg) / new_avg * 100.0), 2),
            )
        return f"🔥 {lbl}第{next_layer}層 {sym} @ {price} (+{add_amt:.0f}，浮盈{pnl_pct:+.2f}%)"


def _record_actions(actions):
    for a in actions:
        AUTO_STATUS["recent_actions"].insert(0, {"time": int(time.time()), "text": a})
    del AUTO_STATUS["recent_actions"][30:]


_WS_LAST_PROC: Dict[str, float] = {}
_WS_INFLIGHT: set = set()
_WS_INFLIGHT_LOCK = threading.Lock()


def _ms_instant_close_position(sym: str, pos_side: str, price: float, reason: str) -> None:
    """Zero-wait millisecond execution close for held positions (bypasses slow full-scan lock)."""
    with _MS_CLOSE_LOCK:
        if sym in _MS_CLOSE_INFLIGHT:
            return
        _MS_CLOSE_INFLIGHT.add(sym)

    def _exec():
        try:
            close_side = "cover" if pos_side == "short" else "sell"
            lbl = "平空" if pos_side == "short" else "平多"
            with TRADE_LOCK:
                cur_st = load_state()
                cur_pos = (cur_st.get("positions") or {}).get(sym)
                if not cur_pos or float(cur_pos.get("qty") or 0) <= 0:
                    return
                mkt = cur_pos.get("market") or ("crypto" if sym.endswith("USDT") else "us")
                cur_st = execute_paper_trade(
                    market=mkt,
                    symbol=sym,
                    side=close_side,
                    price=price,
                    amount=float(cur_pos["qty"]) * price,
                    note=f"[⚡毫秒自主巡檢{lbl}] {reason}",
                )
            acts = [f"⚡毫秒{lbl} {sym} @ {price}（{reason}）"]
            if mkt == "crypto" and binance_client.BINANCE_CFG.get("live_enabled"):
                try:
                    ok_bn, msg_bn = binance_client.mirror_trade_to_binance(sym, close_side, price)
                    if ok_bn:
                        acts.append(msg_bn)
                except Exception:
                    pass
            _record_actions(acts)
            reflect_and_learn_async(
                cur_st.get("trades", []),
                AUTO_CFG.get("ollama_model") or "crypto-trader-ai:latest",
                LIVE_NEWS_STATE.get("headlines"),
                LIVE_NEWS_STATE.get("fxh", ""),
            )
        except Exception as e:
            print(f"[ms-close] {sym} error: {e}")
        finally:
            with _MS_CLOSE_LOCK:
                _MS_CLOSE_INFLIGHT.discard(sym)

    threading.Thread(target=_exec, daemon=True, name=f"ms-close-{sym}").start()


def _ms_patrol_tick(sym: str, price: float, event_ms: int = 0) -> None:
    """Layer-1 Deterministic Millisecond Autonomous Position Patrol (< 1ms per tick, zero LLM delay).
    Runs on EVERY Binance Futures @bookTicker tick (~10-50ms) for all held crypto positions.
    """
    if not AUTO_CFG["enabled"] or price <= 0:
        return
    t0 = time.perf_counter()
    _MS_PRICES[sym] = price
    state = load_state()
    pos = (state.get("positions") or {}).get(sym)
    if not pos or float(pos.get("qty") or 0) <= 0:
        # Check if this symbol is an auto-adopted Binance-only orphan position!
        _ms_eval_orphan_binance_pos(sym, price)
        AUTO_STATUS["ms_patrol"]["ticks"] += 1
        AUTO_STATUS["ms_patrol"]["last_ms"] = event_ms or int(time.time() * 1000)
        AUTO_STATUS["ms_patrol"]["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return

    pos_side = pos.get("side", "long")
    avg_p = float(pos.get("avg_price") or 0)
    dyn_tp = pos.get("tp_price")
    with _SNAP_LOCK:
        snap = _CRYPTO_SNAPSHOT.get(sym) or {}
    atr_v = snap.get("tv_atr_pct")
    tr = _compute_trailing_state(pos, price, atr_pct=atr_v)
    pnl_pct, new_sl = tr["pnl_pct"], tr["sl_price"]
    fib = snap.get("fibonacci") or {}
    fib_236, fib_786 = fib.get("0.236"), fib.get("0.786")
    fb = snap.get("fibonacci_bounce") or {}
    fb_236, fb_786 = fb.get("0.236"), fb.get("0.786")

    # 1. Millisecond 15s Flash-Move Velocity Reflex (catches sudden spikes/dumps in < 50ms!)
    now_f = time.time()
    hist = _TICK_HISTORY.setdefault(sym, [])
    hist.append((now_f, price))
    cutoff = now_f - 15.0
    while hist and hist[0][0] < cutoff:
        hist.pop(0)
    if len(hist) >= 2 and hist[0][1] > 0:
        vel_pct = (price - hist[0][1]) / hist[0][1] * 100.0
        adverse_spike = (vel_pct >= 1.8 if pos_side == "short" else vel_pct <= -1.8)
        if adverse_spike:
            if pnl_pct >= 3.5:
                _ms_instant_close_position(sym, pos_side, price, f"劇烈反向急衝({vel_pct:+.2f}%/15s)，毫秒瞬間鎖利 {pnl_pct:+.2f}%")
                return
            _trigger_event_patrol_async(sym)

    # 2. Millisecond Ratcheting Trailing Breakeven + Live Binance STOP_MARKET Sync
    old_peak = float(pos.get("peak_pnl_pct") or 0.0)
    if (tr["peak_pnl"] >= old_peak + 0.10) or (tr["trailing_active"] and not pos.get("trailing_active")):
        update_position_meta(
            sym,
            peak_pnl_pct=tr["peak_pnl"],
            peak_price=tr["peak_price"],
            sl_price=new_sl,
            trailing_active=tr["trailing_active"],
            locked_pnl_pct=tr["locked_pnl_pct"],
        )
        if tr["trailing_active"] and new_sl and binance_client.BINANCE_CFG.get("live_enabled"):
            threading.Thread(target=binance_client.sync_binance_trailing_sl, args=(sym, new_sl), daemon=True).start()

    # 2b. Wall Street Breathable 4-Stage Profit Harvesting (Backtested IS PF 1.64 / OOS PF 2.74!)
    # TP1 45% @ 1.15x ATR [1.6%~2.6%] -> SL to +0.35% BE (no choke!)
    # TP2 30% (54.5% of rem) @ 2.30x ATR [3.2%~5.2%] -> SL to 0.85*TP1
    # TP3 15% (60.0% of rem) @ 3.80x ATR [5.5%~8.5%] -> SL to 0.85*TP2 & TP4 10% Chandelier ATR Runner!
    tp_stage = int(pos.get("tp_stage") or (1 if pos.get("tp1_scaled") else 0))
    if avg_p > 0 and tp_stage < 3:
        a_p = max(0.8, min(3.2, float(atr_v))) if (atr_v and float(atr_v) > 0) else 1.8
        t1_pct = round(max(1.1, min(2.4, a_p * 0.95)), 2)
        t2_pct = round(max(2.4, min(4.8, a_p * 2.00)), 2)
        t3_pct = round(max(4.8, min(8.0, a_p * 3.50)), 2)
        lock1_pct = round(t1_pct * 0.85, 2)
        lock2_pct = round(t2_pct * 0.85, 2)

        next_stage = None
        if tp_stage == 0 and pnl_pct >= t1_pct:
            next_stage = (1, 0.45, 0.35, f"TP1 (+{t1_pct}%) 落袋 45% → 止損移至 +0.35% 淨利保本（留空間跑TP2）")
        elif tp_stage == 1 and pnl_pct >= t2_pct:
            next_stage = (2, 0.5455, lock1_pct, f"TP2 (+{t2_pct}%) 再落袋 30% → 止損階梯鎖在 +{lock1_pct}%")
        elif tp_stage == 2 and pnl_pct >= t3_pct:
            next_stage = (3, 0.60, lock2_pct, f"TP3 (+{t3_pct}%) 再落袋 15% → 止損鎖 +{lock2_pct}%，啟動 TP4 10% 吊燈追蹤肥尾")

        if next_stage is not None:
            st_num, close_frac, lock_pct, desc_txt = next_stage
            lock_key = f"tp{st_num}:{sym}"
            with _MS_CLOSE_LOCK:
                if lock_key not in _MS_CLOSE_INFLIGHT:
                    _MS_CLOSE_INFLIGHT.add(lock_key)

                    def _exec_stage_tp(s=sym, side_p=pos_side, px=price, ap=avg_p, sn=st_num, cf=close_frac, lp=lock_pct, dtxt=desc_txt, lk=lock_key):
                        try:
                            close_side = "cover" if side_p == "short" else "sell"
                            lbl = "空單" if side_p == "short" else "多單"
                            with TRADE_LOCK:
                                cur_st = load_state()
                                cur_pos = (cur_st.get("positions") or {}).get(s)
                                cur_stage = int((cur_pos or {}).get("tp_stage") or (1 if (cur_pos or {}).get("tp1_scaled") else 0))
                                if not cur_pos or cur_stage >= sn or float(cur_pos.get("qty") or 0) <= 0:
                                    return
                                mkt = cur_pos.get("market") or ("crypto" if s.endswith("USDT") else "us")
                                part_amt = float(cur_pos["qty"]) * cf * px
                                cur_st = execute_paper_trade(
                                    market=mkt, symbol=s, side=close_side, price=px, amount=part_amt,
                                    note=f"[💎華爾街4階 {dtxt}]",
                                )
                                new_lock_sl = round(ap * (1.0 - lp / 100.0 if side_p == "short" else 1.0 + lp / 100.0), 10)
                                prev_sl = cur_pos.get("sl_price")
                                if prev_sl:
                                    new_lock_sl = min(float(prev_sl), new_lock_sl) if side_p == "short" else max(float(prev_sl), new_lock_sl)
                                update_position_meta(
                                    s,
                                    tp1_scaled=True,
                                    tp_stage=sn,
                                    sl_price=round(new_lock_sl, 10),
                                    trailing_active=True,
                                    locked_pnl_pct=lp,
                                )
                            acts = [f"💎 {lbl} {s} @ {px}｜{dtxt}"]
                            if mkt == "crypto" and binance_client.BINANCE_CFG.get("live_enabled"):
                                try:
                                    ok_bn, msg_bn = binance_client.mirror_trade_to_binance(s, close_side, px, partial_ratio=cf)
                                    if ok_bn:
                                        acts.append(msg_bn)
                                    binance_client.sync_binance_trailing_sl(s, new_lock_sl)
                                except Exception:
                                    pass
                            _record_actions(acts)
                        except Exception as e:
                            print(f"[ms-tp{sn}] {s} error: {e}")
                        finally:
                            with _MS_CLOSE_LOCK:
                                _MS_CLOSE_INFLIGHT.discard(lk)

                    threading.Thread(target=_exec_stage_tp, daemon=True, name=f"ms-tp{st_num}-{sym}").start()
                    return

    # 3. Direct Millisecond Stop-Loss / Breathable 4-Stage Lock Exit (zero premature +1.5% choke!)
    close_reason = ""
    if tr["hit_trailing"]:
        close_reason = f"觸發4階保護停利線 {new_sl:.6g}（最高 +{tr['peak_pnl']:.2f}% → 落袋 {pnl_pct:+.2f}%）"
    elif pos_side == "short":
        if new_sl and price >= new_sl:
            close_reason = f"觸及空單結構ATR停損線 {new_sl:.6g}（{pnl_pct:+.2f}%）"
        elif pnl_pct <= -4.5:
            close_reason = f"觸及空單風控硬上限（{pnl_pct:+.2f}%）"
    else:
        if new_sl and price <= new_sl:
            close_reason = f"觸及多單結構ATR停損線 {new_sl:.6g}（{pnl_pct:+.2f}%）"
        elif pnl_pct <= -4.5:
            close_reason = f"觸及多單風控硬上限（{pnl_pct:+.2f}%）"

    if close_reason:
        _ms_instant_close_position(sym, pos_side, price, close_reason)
        return

    # 4. Millisecond Professional Pyramiding (滾倉加碼) when profit hits +2.0% / +4.2%
    if AUTO_CFG.get("pyramid_enabled", True) and pnl_pct >= 2.0 and int(pos.get("pyramid_count") or 0) < 2:
        pyr_act = _try_pyramid_scale_in(sym, pos, price, snap or None)
        if pyr_act:
            _record_actions([pyr_act])

    # 5. Event-Driven Fast AI Deep Research Patrol whenever position moves >= 0.35% since last AI check!
    last_ai_pnl = pos.get("ai_review_pnl")
    if last_ai_pnl is not None and abs(pnl_pct - float(last_ai_pnl)) >= 0.35:
        _trigger_event_patrol_async(sym)

    AUTO_STATUS["ms_patrol"]["ticks"] += 1
    AUTO_STATUS["ms_patrol"]["last_ms"] = event_ms or int(time.time() * 1000)
    AUTO_STATUS["ms_patrol"]["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)


def _position_ms_ws_loop():
    """Dedicated Millisecond Binance Futures @bookTicker WebSocket for ALL held positions (paper + Binance live).
    Dynamically re-subscribes within 1s whenever new positions open or close.
    """
    import asyncio, json, websockets

    def _get_watched_syms() -> list:
        syms = set()
        st = load_state()
        for sym, p in (st.get("positions") or {}).items():
            if float(p.get("qty") or 0) > 0 and (p.get("market") == "crypto" or sym.endswith("USDT")):
                syms.add(sym.upper())
        try:
            bn_snap = binance_client.get_live_snapshot()
            for bp in (bn_snap.get("futures_positions") or []):
                s = str(bp.get("symbol") or "").upper()
                if s.endswith("USDT"):
                    syms.add(s)
        except Exception:
            pass
        return sorted(syms)

    async def _run():
        while not _AUTO_STOP.is_set():
            watched = _get_watched_syms()
            AUTO_STATUS["ms_patrol"]["watched"] = watched
            if not watched:
                AUTO_STATUS["ms_patrol"]["connected"] = False
                await asyncio.sleep(1.0)
                continue
            streams = "/".join(f"{s.lower()}@bookTicker" for s in watched)
            url = f"wss://fstream.binance.com/stream?streams={streams}"
            try:
                async with websockets.connect(url, ping_interval=20, ping_timeout=20) as ws:
                    AUTO_STATUS["ms_patrol"]["connected"] = True
                    AUTO_STATUS["ms_patrol"]["error"] = ""
                    last_check = time.time()
                    while not _AUTO_STOP.is_set():
                        now = time.time()
                        if now - last_check >= 2.0:
                            last_check = now
                            cur = _get_watched_syms()
                            if cur != watched:
                                break  # immediately reconnect with updated held symbols
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=1.5)
                        except asyncio.TimeoutError:
                            continue
                        msg = json.loads(raw)
                        d = msg.get("data") or {}
                        sym = str(d.get("s") or "").upper()
                        b = float(d.get("b") or 0)
                        a = float(d.get("a") or 0)
                        mid = (b + a) / 2.0 if (b > 0 and a > 0) else (b or a)
                        ev_ms = int(d.get("E") or int(time.time() * 1000))
                        if sym and mid > 0:
                            _ms_patrol_tick(sym, mid, ev_ms)
            except Exception as e:
                AUTO_STATUS["ms_patrol"]["connected"] = False
                AUTO_STATUS["ms_patrol"]["error"] = str(e)[:100]
                await asyncio.sleep(2.0)

    asyncio.run(_run())


def _handle_ws_tick(sym: str, price: float):
    """Sub-second local price monitor: held positions run at 0ms via _ms_patrol_tick; entries throttled 0.5s."""
    if not AUTO_CFG["enabled"]:
        return
    # Held positions ALWAYS get zero-throttle millisecond patrol immediately!
    state = load_state()
    pos = state.get("positions", {}).get(sym)
    if pos and pos.get("qty", 0) > 0:
        _ms_patrol_tick(sym, price)
        return
    now_t = time.time()
    if now_t - _WS_LAST_PROC.get(sym, 0.0) < 0.5:
        return
    _WS_LAST_PROC[sym] = now_t
    with _SNAP_LOCK:
        snap = _CRYPTO_SNAPSHOT.get(sym)
    if not snap or snap.get("error") or snap.get("is_stable_or_flat"):
        return

    fib = snap.get("fibonacci") or {}
    fib_236 = fib.get("0.236")
    fib_500 = fib.get("0.5")
    fib_786 = fib.get("0.786")
    fb = snap.get("fibonacci_bounce") or {}
    fb_236 = fb.get("0.236")
    fb_500 = fb.get("0.5")
    fb_786 = fb.get("0.786")

    should_trigger = False
    if True:
        if state.get("cash", 0) >= min(float(AUTO_CFG["order_amount"]), 200.0):
            last_t = next((t for t in state.get("trades", []) if t.get("symbol") == sym), None)
            if not (last_t and (int(time.time()) - int(last_t.get("time", 0))) < 3600):
                trend_dir = snap.get("trend_dir", "range")
                confirmed_4h_bull = bool(
                    snap.get("tv_st_dir") == 1
                    and (snap.get("smc_bias") == "bullish" or snap.get("smc_liq_sweep") == "bullish_sweep" or snap.get("r123_bull"))
                    and (snap.get("candle_bias") == "bullish" or snap.get("tv_vwap_bias") == "bullish")
                    and not snap.get("bear_rev")
                )
                if snap.get("alpha_side") in ("long", "short") or confirmed_4h_bull:
                    should_trigger = True
                elif (trend_dir == "up" or snap.get("r123_bull")) and snap.get("alpha_slope_dir") == "up" and fib_500 and fib_786 and fib_786 <= price <= fib_500:
                    has_bull = (snap.get("candle_bias") == "bullish" or snap.get("vol_bias") == "bullish")
                    if not snap.get("bear_rev") and has_bull:
                        should_trigger = True
                elif trend_dir == "down" and snap.get("alpha_slope_dir") == "down" and fb_500 and fb_786 and fb_500 <= price <= fb_786:
                    if snap.get("tv_st_dir") == -1 and (snap.get("bear_rev") or snap.get("candle_bias") == "bearish"):
                        should_trigger = True

    if not should_trigger:
        return

    with _WS_INFLIGHT_LOCK:
        if sym in _WS_INFLIGHT:
            return
        _WS_INFLIGHT.add(sym)

    row_copy = dict(snap)
    row_copy["price"] = price
    req = ScanAllRequest(
        auto_execute=True,
        order_amount=float(AUTO_CFG["order_amount"]),
        ai_gate=bool(AUTO_CFG["ai_gate"]),
        ollama_model=str(AUTO_CFG["ollama_model"]),
    )

    def _run_ws_action():
        try:
            with _SCAN_EXEC_LOCK:
                res = _apply_scan(req, [row_copy])
            _record_actions(res.get("actions_taken", []))
        except Exception as e:
            print(f"[ws-action] {sym} error: {e}")
        finally:
            with _WS_INFLIGHT_LOCK:
                _WS_INFLIGHT.discard(sym)

    threading.Thread(target=_run_ws_action, daemon=True, name=f"ws-act-{sym}").start()


def _crypto_ws_loop():
    """Persistent local Binance WebSocket receiving 1-second ticks for all 20 watched coins."""
    import asyncio, json, websockets

    crypto_syms = [w[1].lower() for w in SCAN_WATCHLIST if w[0] == "crypto"]
    url = "wss://fstream.binance.com/stream?streams=" + "/".join(f"{s}@miniTicker" for s in crypto_syms)

    async def _run():
        while not _AUTO_STOP.is_set():
            try:
                async with websockets.connect(url, ping_interval=20, ping_timeout=20) as ws:
                    AUTO_STATUS["ws"]["connected"] = True
                    AUTO_STATUS["ws"]["error"] = ""
                    while not _AUTO_STOP.is_set():
                        raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                        msg = json.loads(raw)
                        d = msg.get("data") or {}
                        sym, c = d.get("s"), d.get("c")
                        if sym and c:
                            AUTO_STATUS["ws"]["ticks"] += 1
                            AUTO_STATUS["ws"]["last_tick"] = int(time.time())
                            _handle_ws_tick(sym, float(c))
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                AUTO_STATUS["ws"]["connected"] = False
                AUTO_STATUS["ws"]["error"] = str(e)[:100]
                await asyncio.sleep(3)

    asyncio.run(_run())


def _auto_loop(kind: str):
    base_watch = [w for w in SCAN_WATCHLIST if (w[0] == "crypto") == (kind == "crypto")]
    while not _AUTO_STOP.is_set():
        if AUTO_CFG["enabled"]:
            try:
                # Always include currently held positions of this market so SL/TP never misses a held asset
                st_now = load_state()
                watch = list(base_watch)
                seen = {w[1] for w in watch}
                for sym, p in (st_now.get("positions") or {}).items():
                    pm = p.get("market") or ("crypto" if sym.endswith("USDT") else "us")
                    if (pm == "crypto") == (kind == "crypto") and sym not in seen:
                        watch.append((pm, sym, sym.replace("USDT", "")))
                        seen.add(sym)
                res = _run_scan(
                    ScanAllRequest(
                        auto_execute=True,
                        order_amount=float(AUTO_CFG["order_amount"]),
                        ai_gate=bool(AUTO_CFG["ai_gate"]),
                        ollama_model=str(AUTO_CFG["ollama_model"]),
                    ),
                    watch,
                )
                if kind == "crypto":
                    with _SNAP_LOCK:
                        for row in res.get("rows", []):
                            if row.get("symbol"):
                                _CRYPTO_SNAPSHOT[row["symbol"]] = row
                AUTO_STATUS[kind]["last_run"] = int(time.time())
                AUTO_STATUS[kind]["error"] = ""
                _record_actions(res.get("actions_taken", []))
            except Exception as e:
                AUTO_STATUS[kind]["error"] = str(e)[:120]
        _AUTO_STOP.wait(AUTO_CFG["crypto_sec"] if kind == "crypto" else AUTO_CFG["stock_sec"])


LIVE_NEWS_STATE: Dict[str, Any] = {
    "updated_at": None,
    "fxh": "",
    "headlines": [],
    "ai_sentiment": "分析中...",
    "ai_credibility": None,
    "ai_summary": "本地 AI 正在抓取最新財經與幣圈新聞...",
}


def _live_news_loop():
    """Near real-time news & Feixiaohao sync (every 5s); analyzed via FreeLLMAPI (0% local GPU load)."""
    from backend.llm_trader import fetch_feixiaohao_info, freellm_chat_json
    last_head_sig = ""
    while not _AUTO_STOP.is_set():
        try:
            news = fetch_market_news("crypto", "BTCUSDT")
            fxh = fetch_feixiaohao_info("BTCUSDT")
            heads = (
                [f"[美股] {t}" for t in news.get("cnyes", [])[:2]]
                + [f"[宏觀] {t}" for t in news.get("jin10", [])[:2]]
                + [f"[幣圈] {t}" for t in news.get("crypto", [])[:2]]
            )
            LIVE_NEWS_STATE["fxh"] = fxh
            LIVE_NEWS_STATE["headlines"] = heads
            LIVE_NEWS_STATE["updated_at"] = int(time.time())
            sig = "||".join(heads)
            if heads and sig != last_head_sig:
                last_head_sig = sig
                prompt = (
                    f"你是即時財經與幣圈新聞分析員。請根據以下最新快訊與非小號情緒，給出市場情緒(偏多/偏空/中性)、"
                    f"新聞可信度(0-100整數)與一句話重點摘要(45字內繁體中文)。\n"
                    f"非小號：{fxh}\n快訊：\n" + "\n".join(heads) +
                    '\n只回傳 JSON：{"sentiment":"偏多或偏空或中性","credibility":80,"summary":"一句話重點"}'
                )
                d, _, _ = freellm_chat_json(prompt, "", timeout=15.0)
                if d:
                    LIVE_NEWS_STATE["ai_sentiment"] = str(d.get("sentiment", "中性"))
                    LIVE_NEWS_STATE["ai_credibility"] = d.get("credibility")
                    LIVE_NEWS_STATE["ai_summary"] = str(d.get("summary", ""))
        except Exception:
            pass
        _AUTO_STOP.wait(5)


_LAST_EVENT_PATROL: Dict[str, float] = {}


def _patrol_single_position(sym: str, pos: Dict[str, Any], state: Dict[str, Any]):
    if not pos or float(pos.get("qty") or 0) <= 0:
        return None, None
    mkt = pos.get("market") or ("crypto" if sym.endswith("USDT") else "us")
    with _SNAP_LOCK:
        cached = _CRYPTO_SNAPSHOT.get(sym) if mkt == "crypto" else None
    if cached and not cached.get("error") and _MS_PRICES.get(sym):
        row = dict(cached)
        row["price"] = float(_MS_PRICES[sym])
    else:
        row = _scan_one((mkt, sym, sym.replace("USDT", "")))
    if row.get("error") or row.get("price") is None:
        return None, None
    price = float(row["price"])
    avg_p = float(pos.get("avg_price") or 0)
    pos_side = pos.get("side", "long")
    res, err = review_open_position_ai(
        row=row,
        pos=pos,
        live_headlines=LIVE_NEWS_STATE.get("headlines"),
        fxh_text=LIVE_NEWS_STATE.get("fxh", ""),
        trades=state.get("trades", []),
    )
    if not res:
        return None, None
    thought = res["thought"]
    rev_item = {"symbol": sym, "action": res["action"], "thought": thought, "new_sl": res["new_sl"], "new_tp": res["new_tp"]}
    pnl_pct = ((avg_p - price) / avg_p * 100.0) if (pos_side == "short" and avg_p > 0) else (((price - avg_p) / avg_p * 100.0) if avg_p > 0 else 0.0)
    # Strict Quant Discipline: NEVER let LLM patrol panic-dump a losing trade before structural ATR SL!
    # Structural ATR SL + Binance Algo SL handles all stop-losses; AI patrol only assists parabolic >= +6.5% exhaustion exits.
    allow_ai_close = (pnl_pct >= 6.5)
    act_txt = None
    if res["action"] == "close" and AUTO_CFG["enabled"] and allow_ai_close:
        close_side = "cover" if pos_side == "short" else "sell"
        lbl = "平空" if pos_side == "short" else "平多"
        try:
            with TRADE_LOCK:
                cur_st = load_state()
                cur_pos = cur_st.get("positions", {}).get(sym)
                if cur_pos and float(cur_pos.get("qty") or 0) > 0:
                    cur_st = execute_paper_trade(
                        market=mkt,
                        symbol=sym,
                        side=close_side,
                        price=price,
                        amount=float(cur_pos["qty"]) * price,
                        note=f"[AI自主巡檢{lbl}] {thought}",
                    )
                    act_txt = f"AI自主{lbl} {sym} @ {price}（{thought}）"
                    if mkt == "crypto" and binance_client.BINANCE_CFG.get("live_enabled"):
                        try:
                            binance_client.mirror_trade_to_binance(sym, close_side, price)
                        except Exception:
                            pass
                    if mkt == "crypto" and pionex_client.PIONEX_CFG.get("live_enabled"):
                        try:
                            pionex_client.mirror_trade_to_pionex(sym, close_side, price)
                        except Exception:
                            pass
                    reflect_and_learn_async(
                        cur_st.get("trades", []),
                        AUTO_CFG.get("ollama_model") or "crypto-trader-ai:latest",
                        LIVE_NEWS_STATE.get("headlines"),
                        LIVE_NEWS_STATE.get("fxh", ""),
                    )
        except Exception:
            pass
    else:
        updates: Dict[str, Any] = {
            "ai_review": thought,
            "ai_review_time": int(time.time()),
            "ai_review_pnl": round(pnl_pct, 2),
        }
        cur_sl = pos.get("sl_price")
        if res["new_sl"] and pnl_pct >= 1.2 and avg_p > 0:
            nsl = float(res["new_sl"])
            if pos_side == "short":
                if nsl >= price * 1.0085 and nsl <= avg_p * 0.9955 and (not cur_sl or nsl < cur_sl):
                    updates["sl_price"] = round(nsl, 10)
            else:
                if nsl <= price * 0.9915 and nsl >= avg_p * 1.0045 and (not cur_sl or nsl > cur_sl):
                    updates["sl_price"] = round(nsl, 10)
        if res["new_tp"] and avg_p > 0:
            ntp = float(res["new_tp"])
            if pos_side == "short" and ntp <= avg_p * 0.982 and ntp < price:
                updates["tp_price"] = round(ntp, 10)
            elif pos_side == "long" and ntp >= avg_p * 1.018 and ntp > price:
                updates["tp_price"] = round(ntp, 10)
        update_position_meta(sym, **updates)
        # Sync AI's autonomous tightened stop-loss directly to Binance Algo STOP_MARKET SL!
        if updates.get("sl_price") and mkt == "crypto" and binance_client.BINANCE_CFG.get("live_enabled"):
            threading.Thread(
                target=binance_client.sync_binance_trailing_sl,
                args=(sym, float(updates["sl_price"])),
                daemon=True,
            ).start()
    return rev_item, act_txt


_PATROL_RR_IDX = 0


def _patrol_open_positions_once():
    """Autonomous parallel AI patrol: researches open positions (smooth 2-per-cycle batch on local GPU so RTX 3080 never queues up)."""
    global _PATROL_RR_IDX
    state = load_state()
    positions = dict(state.get("positions") or {})
    if not positions:
        return {"reviewed": [], "actions": []}
    items = list(positions.items())
    on_local_gpu = get_ai_engine_status().get("active_backend") != "freellmapi"
    if on_local_gpu and len(items) > 2:
        # Round-robin 2 positions per sweep on local RTX 3080 so GPU never saturates (ms-WS already guards all positions <10ms!)
        start = _PATROL_RR_IDX % len(items)
        batch = [items[(start + i) % len(items)] for i in range(2)]
        _PATROL_RR_IDX = (start + 2) % len(items)
        items = batch
    reviewed, actions = [], []
    max_w = 1 if on_local_gpu else min(8, len(items))
    with ThreadPoolExecutor(max_workers=max(1, max_w)) as ex:
        futs = [ex.submit(_patrol_single_position, sym, pos, state) for sym, pos in items]
        for f in futs:
            try:
                rev_item, act_txt = f.result()
                if rev_item:
                    reviewed.append(rev_item)
                if act_txt:
                    actions.append(act_txt)
            except Exception:
                pass
    if actions:
        _record_actions(actions)
    return {"reviewed": reviewed, "actions": actions}


def _trigger_event_patrol_async(sym: str):
    """Event-driven instant AI patrol when a held position moves >= 0.35% or hits a 15s flash spike."""
    now = time.time()
    cooldown = 30.0 if (get_ai_engine_status().get("active_backend") != "freellmapi") else 5.0
    if now - _LAST_EVENT_PATROL.get(sym, 0.0) < cooldown:
        return
    _LAST_EVENT_PATROL[sym] = now
    def _job():
        try:
            st = load_state()
            pos = (st.get("positions") or {}).get(sym)
            if pos:
                _, act_txt = _patrol_single_position(sym, pos, st)
                if act_txt:
                    _record_actions([act_txt])
        except Exception:
            pass
    threading.Thread(target=_job, daemon=True, name=f"ai-patrol-{sym}").start()


def _ai_position_patrol_loop():
    """Autonomously research open positions (15s on cloud FreeLLMAPI; 30s smooth round-robin on local RTX 3080, paired with <10ms BookTicker guard)."""
    _AUTO_STOP.wait(6)
    while not _AUTO_STOP.is_set():
        if AUTO_CFG["enabled"]:
            try:
                _patrol_open_positions_once()
            except Exception:
                pass
        wait_s = 30 if (get_ai_engine_status().get("active_backend") != "freellmapi") else 15
        _AUTO_STOP.wait(wait_s)


def _ai_learning_loop():
    """Continuously study live financial news + closed trades every 30 min to refine ai_memory.json."""
    _AUTO_STOP.wait(45)
    while not _AUTO_STOP.is_set():
        try:
            state = load_state()
            reflect_on_trades(
                state.get("trades", []),
                model=AUTO_CFG.get("ollama_model") or "crypto-trader-ai:latest",
                live_headlines=LIVE_NEWS_STATE.get("headlines"),
                fxh_text=LIVE_NEWS_STATE.get("fxh", ""),
            )
        except Exception as e:
            print(f"[ai-learning-loop] error: {e}")
        _AUTO_STOP.wait(1800)


def _start_auto_threads():
    for kind in ("crypto", "stock"):
        threading.Thread(target=_auto_loop, args=(kind,), daemon=True, name=f"auto-{kind}").start()
    threading.Thread(target=_crypto_ws_loop, daemon=True, name="auto-crypto-ws").start()
    threading.Thread(target=_position_ms_ws_loop, daemon=True, name="auto-ms-patrol-ws").start()
    threading.Thread(target=_live_news_loop, daemon=True, name="auto-live-news").start()
    threading.Thread(target=_ai_position_patrol_loop, daemon=True, name="auto-ai-patrol").start()
    threading.Thread(target=_ai_learning_loop, daemon=True, name="auto-ai-learning").start()
    threading.Thread(target=_binance_orphan_guard_loop, daemon=True, name="auto-binance-orphan-guard").start()


@app.get("/api/news/live")
def api_news_live():
    return LIVE_NEWS_STATE


@app.get("/api/auto/status")
def api_auto_status():
    st = load_state()
    daily_pnl = _daily_realized_pnl_pct(st)
    daily_lim = float(AUTO_CFG.get("daily_loss_limit_pct", -4.0))
    return {
        "enabled": AUTO_CFG["enabled"],
        "order_amount": AUTO_CFG["order_amount"],
        "position_pct": AUTO_CFG.get("position_pct", 8.0),
        "ai_gate": AUTO_CFG["ai_gate"],
        "ollama_model": AUTO_CFG["ollama_model"],
        "trailing_enabled": AUTO_CFG["trailing_enabled"],
        "trailing_activate_pct": AUTO_CFG["trailing_activate_pct"],
        "trailing_callback_pct": AUTO_CFG["trailing_callback_pct"],
        "pyramid_enabled": AUTO_CFG["pyramid_enabled"],
        "min_quant_score": AUTO_CFG["min_quant_score"],
        "max_positions": AUTO_CFG["max_positions"],
        "daily_loss_limit_pct": daily_lim,
        "daily_pnl_pct": daily_pnl,
        "circuit_breaker_active": daily_pnl <= daily_lim,
        "open_positions_count": len(st.get("positions") or {}),
        "crypto_sec": AUTO_CFG["crypto_sec"],
        "stock_sec": AUTO_CFG["stock_sec"],
        "crypto_last_run": AUTO_STATUS["crypto"]["last_run"],
        "stock_last_run": AUTO_STATUS["stock"]["last_run"],
        "ws_connected": AUTO_STATUS["ws"]["connected"],
        "ws_ticks": AUTO_STATUS["ws"]["ticks"],
        "ws_last_tick": AUTO_STATUS["ws"]["last_tick"],
        "ms_patrol": AUTO_STATUS["ms_patrol"],
        "btc_shield": _get_btc_regime_shield(),
        "errors": [e for e in (AUTO_STATUS["crypto"]["error"], AUTO_STATUS["stock"]["error"], AUTO_STATUS["ws"]["error"]) if e],
        "recent_actions": AUTO_STATUS["recent_actions"],
        "ai_engine": get_ai_engine_status(),
    }


class AutoConfigRequest(BaseModel):
    enabled: Optional[bool] = None
    order_amount: Optional[float] = None
    ai_gate: Optional[bool] = None
    ollama_model: Optional[str] = None
    trailing_enabled: Optional[bool] = None
    trailing_activate_pct: Optional[float] = None
    trailing_callback_pct: Optional[float] = None
    pyramid_enabled: Optional[bool] = None
    min_quant_score: Optional[int] = None
    max_positions: Optional[int] = None
    daily_loss_limit_pct: Optional[float] = None


@app.post("/api/auto/config")
def api_auto_config(req: AutoConfigRequest):
    if req.enabled is not None:
        AUTO_CFG["enabled"] = bool(req.enabled)
    if req.order_amount is not None and req.order_amount > 0:
        AUTO_CFG["order_amount"] = float(req.order_amount)
    if req.ai_gate is not None:
        AUTO_CFG["ai_gate"] = bool(req.ai_gate)
    if req.ollama_model is not None:
        AUTO_CFG["ollama_model"] = req.ollama_model.strip()
    if req.trailing_enabled is not None:
        AUTO_CFG["trailing_enabled"] = bool(req.trailing_enabled)
    if req.trailing_activate_pct is not None and req.trailing_activate_pct >= 0.5:
        AUTO_CFG["trailing_activate_pct"] = round(float(req.trailing_activate_pct), 2)
    if req.trailing_callback_pct is not None and req.trailing_callback_pct >= 0.3:
        AUTO_CFG["trailing_callback_pct"] = round(float(req.trailing_callback_pct), 2)
    if req.pyramid_enabled is not None:
        AUTO_CFG["pyramid_enabled"] = bool(req.pyramid_enabled)
    if req.min_quant_score is not None and 50 <= req.min_quant_score <= 95:
        AUTO_CFG["min_quant_score"] = int(req.min_quant_score)
    if req.max_positions is not None and 1 <= req.max_positions <= 50:
        AUTO_CFG["max_positions"] = int(req.max_positions)
    if req.daily_loss_limit_pct is not None and -50.0 <= req.daily_loss_limit_pct <= -1.0:
        AUTO_CFG["daily_loss_limit_pct"] = round(float(req.daily_loss_limit_pct), 1)
    return api_auto_status()


@app.get("/api/ollama/models")
def api_ollama_models():
    """List models installed in the local Ollama (for the UI dropdown)."""
    import httpx
    try:
        r = httpx.get("http://127.0.0.1:11434/api/tags", timeout=3.0)
        return {"online": True, "models": [m["name"] for m in r.json().get("models", [])]}
    except Exception as e:
        return {"online": False, "models": [], "error": str(e)[:100]}


@app.get("/api/ai/memory")
def api_ai_memory():
    mem = load_ai_memory()
    lora_st = lora_trainer.get_lora_status()
    mem["training_samples"] = lora_st.get("clean_samples", mem.get("training_samples") or 0)
    mem["lora"] = lora_st
    return mem


@app.get("/api/ai/lora/status")
def api_ai_lora_status(force_probe: bool = False):
    return lora_trainer.get_lora_status(force_probe=force_probe)


class LoraTrainRequest(BaseModel):
    force: bool = False


@app.post("/api/ai/lora/train")
def api_ai_lora_train(req: LoraTrainRequest, request: Request):
    _require_localhost(request)
    return lora_trainer.start_lora_training_async(force=bool(req.force), triggered_by="manual_api")


@app.post("/api/ai/dataset/dedup")
def api_ai_dataset_dedup(request: Request):
    _require_localhost(request)
    st = load_state()
    res = deduplicate_training_dataset(trades=st.get("trades", []), backup=True)
    return {"dedup": res, "lora": lora_trainer.get_lora_status()}


@app.get("/api/ai/history_kb")
def api_ai_history_kb():
    kb = load_history_kb()
    mem = load_ai_memory()
    lora_st = lora_trainer.get_lora_status()
    return {
        "kb": kb,
        "learning_status": {
            "local_model": mem.get("local_model") or "crypto-trader-ai:latest",
            "local_model_synced_at": mem.get("local_model_synced_at"),
            "training_samples": lora_st.get("clean_samples", mem.get("training_samples") or 0),
            "target_samples": lora_st.get("next_trigger_samples", 1000),
            "lora_progress_pct": lora_st.get("progress_pct", 0.0),
            "lora_status": lora_st.get("status", "idle"),
            "lora_version": lora_st.get("lora_version", 0),
            "lora_deps_ready": lora_st.get("deps_ready", False),
            "rules_count": len(mem.get("rules") or []),
            "knowledge_count": len(mem.get("knowledge") or []),
            "reviews_count": len(mem.get("reviews") or []),
            "events_count": len(kb.get("events") or []),
            "cycles_count": len(kb.get("macro_cycles") or []),
            "pillars_count": len(kb.get("math_trading_pillars") or []),
        },
    }


@app.post("/api/ai/patrol_now")
def api_ai_patrol_now():
    return _patrol_open_positions_once()


@app.post("/api/ai/reflect_now")
def api_ai_reflect_now():
    state = load_state()
    model = AUTO_CFG.get("ollama_model") or "qwen3.5:9b"
    return reflect_on_trades(
        state.get("trades", []),
        model=model,
        live_headlines=LIVE_NEWS_STATE.get("headlines"),
        fxh_text=LIVE_NEWS_STATE.get("fxh", ""),
    )


def _require_localhost(request: Request) -> None:
    if _is_remote_request(request):
        raise HTTPException(status_code=403, detail="資安限制：實盤控制 API 僅允許家裡電腦本機 (127.0.0.1) 存取")


def _require_localhost_or_remote_ro(request: Request) -> None:
    if not _is_remote_request(request):
        return
    if _is_remote_authenticated(request):
        return
    raise HTTPException(status_code=403, detail="資安限制：請先完成遠端 PIN 碼驗證")


class PionexConfigRequest(BaseModel):
    live_enabled: Optional[bool] = None
    confirm: str = ""
    order_usdt: Optional[float] = None
    max_positions: Optional[int] = None
    auto_leverage: Optional[bool] = None
    leverage: Optional[int] = None
    daily_loss_limit_usdt: Optional[float] = None
    place_native_sl: Optional[bool] = None


@app.get("/api/pionex/status")
def api_pionex_status(request: Request):
    _require_localhost(request)
    return pionex_client.get_status()


@app.post("/api/pionex/test")
def api_pionex_test(request: Request):
    _require_localhost(request)
    res = pionex_client.test_connection_and_balances()
    pos, pos_err = pionex_client.get_open_futures_positions() if res.get("ok") else ([], "")
    res["futures_positions"] = pos
    res["positions_error"] = pos_err
    return res


@app.post("/api/pionex/config")
def api_pionex_config(req: PionexConfigRequest, request: Request):
    _require_localhost(request)
    st, err = pionex_client.update_config(
        live_enabled=req.live_enabled,
        confirm=req.confirm,
        order_usdt=req.order_usdt,
        max_positions=req.max_positions,
        auto_leverage=req.auto_leverage,
        leverage=req.leverage,
        daily_loss_limit_usdt=req.daily_loss_limit_usdt,
        place_native_sl=req.place_native_sl,
    )
    if err:
        raise HTTPException(status_code=400, detail=err)
    return st


# --- Binance USDT-M Perpetual Futures Live API (localhost write, authenticated remote read-only) ---
@app.get("/api/binance/status")
def api_binance_status(request: Request):
    _require_localhost_or_remote_ro(request)
    return binance_client.get_status()


@app.get("/api/binance/live")
def api_binance_live(request: Request):
    _require_localhost_or_remote_ro(request)
    binance_client.ensure_user_stream_started()
    snap = binance_client.get_live_snapshot()
    with _ORPHAN_POS_LOCK:
        snap["adopted_orphans"] = list(_ORPHAN_BINANCE_POSITIONS.values())
    return snap


@app.post("/api/binance/test")
def api_binance_test(request: Request):
    _require_localhost(request)
    res = binance_client.test_connection_and_balances()
    if res.get("ok") and binance_client.BINANCE_CFG.get("live_enabled"):
        threading.Thread(target=_reconcile_binance_orphans, daemon=True, name="orphan-post-test").start()
    return res


@app.post("/api/binance/config")
def api_binance_config(req: PionexConfigRequest, request: Request):
    _require_localhost(request)
    st, err = binance_client.update_config(
        live_enabled=req.live_enabled,
        confirm=req.confirm,
        order_usdt=req.order_usdt,
        max_positions=req.max_positions,
        auto_leverage=req.auto_leverage,
        leverage=req.leverage,
        daily_loss_limit_usdt=req.daily_loss_limit_usdt,
        place_native_sl=req.place_native_sl,
    )
    if err:
        raise HTTPException(status_code=400, detail=err)
    if st.get("live_enabled"):
        threading.Thread(target=_reconcile_binance_orphans, daemon=True, name="orphan-post-enable").start()
    return st


# --- Official LINE Messaging API Push Alerts ---
@app.get("/api/line/status")
def api_line_status(request: Request):
    _require_localhost_or_remote_ro(request)
    return line_notifier.get_status()


@app.post("/api/line/test")
def api_line_test(request: Request):
    _require_localhost(request)
    ok, err = line_notifier.send_line_push(
        "TEST",
        "✅ Crypto-Lab LINE 實盤推播測試成功！\n往後幣安開倉、4階 TP1–TP3 落袋、停損、孤兒倉接管、IP 換號(-2015)與滿千自動 LoRA 都會即時通知你。",
    )
    return {"ok": ok, "error": err, "status": line_notifier.get_status()}


@app.post("/api/line/webhook")
async def api_line_webhook(request: Request):
    """Optional LINE Messaging API webhook: send any message to your LINE Bot to auto-capture your LINE_USER_ID."""
    try:
        body = await request.json()
        for ev in (body.get("events") or []):
            uid = ((ev.get("source") or {}).get("userId") or "").strip()
            if uid.startswith("U"):
                line_notifier.record_webhook_user_id(uid)
                break
    except Exception:
        pass
    return {"ok": True}


# --- Local Meta-Labeling Gate, Shadow Log & Small-Account Risk Status ---
@app.get("/api/meta/status")
def api_meta_status(request: Request):
    _require_localhost_or_remote_ro(request)
    from meta_lab import meta_inference, shadow_logger
    gate = {}
    if meta_inference.GATE_REPORT_PATH.exists():
        try:
            import json as _json
            gate = _json.loads(meta_inference.GATE_REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            gate = {}
    return {
        "live_deployment_allowed": meta_inference.is_live_allowed(),
        "overall_verdict": gate.get("overall_verdict", "尚未完成驗證"),
        "mode_selected": gate.get("mode_selected", "shadow_only"),
        "small_account_rules": shadow_logger.SMALL_ACCOUNT_RULES,
        "shadow_summary": shadow_logger.summarize_shadow_log(),
        "frozen_models": gate.get("frozen_shadow_models", {}),
    }


@app.post("/api/meta/review-proposal")
async def api_meta_review_proposal(request: Request):
    """確定性策略提案審核器（純數學紅線，不依賴 LLM，依據 rules_of_thumb.md）。"""
    _require_localhost_or_remote_ro(request)
    from neg_results_dataset import proposal_reviewer
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            raise ValueError("JSON body must be an object")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"無效的 JSON 提案格式: {exc}")
    return proposal_reviewer.review(payload)


@app.get("/api/meta/rules-of-thumb")
def api_meta_rules_of_thumb(request: Request):
    """回傳確定性審核基準（累積試驗數、6 年運氣夏普下限、即時最小名目門檻與 83 筆目錄回歸摘要）。"""
    _require_localhost_or_remote_ro(request)
    from neg_results_dataset import proposal_reviewer
    return {
        "n_trials_cumulative": proposal_reviewer.N_TRIALS_CUM,
        "luck_sharpe_ann_6y": round(proposal_reviewer.luck_sharpe(proposal_reviewer.N_TRIALS_CUM, 2180), 4),
        "min_notional": dict(proposal_reviewer.MIN_NOTIONAL),
        "catalog_regression": proposal_reviewer.audit_catalog(),
    }


@app.post("/api/meta/ai-review-proposal")
async def api_meta_ai_review_proposal(request: Request):
    """兩段式部署管線：自然語言提案 -> quant-reviewer-v2 抽取 JSON -> proposal_gate.review() -> 白話解釋。"""
    _require_localhost_or_remote_ro(request)
    from neg_results_dataset import deploy_reviewer_agent
    try:
        payload = await request.json()
        prompt = str((payload or {}).get("prompt") or "").strip()
        model = str((payload or {}).get("model") or deploy_reviewer_agent.DEFAULT_MODEL).strip()
        if not prompt:
            raise ValueError("Missing non-empty 'prompt'")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"無效請求: {exc}")
    return deploy_reviewer_agent.run_agent(prompt, model=model, temperature=0.0)
