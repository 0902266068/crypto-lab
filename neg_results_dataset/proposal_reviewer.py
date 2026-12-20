"""確定性策略提案審核器。輸入提案參數，輸出 通過/否決 與逐條理由。
數值規則完全來自 neg_results_dataset/rules_of_thumb.md 與 83 組實證紅線，
純數學確定性判定，不依賴任何語言模型（LLM）。

CLI 用法：
  python neg_results_dataset/proposal_reviewer.py                 # 執行預設 demo
  python neg_results_dataset/proposal_reviewer.py --audit-catalog # 回歸驗證全部 83 組歷史策略
  python neg_results_dataset/proposal_reviewer.py --json "{...}"  # 審核單一 JSON 提案
  python neg_results_dataset/proposal_reviewer.py --refresh-limits # 從幣安即時更新 MIN_NOTIONAL
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from scipy.stats import norm as _scipy_norm
    def _norm_ppf(p: float) -> float:
        return float(_scipy_norm.ppf(p))
except Exception:
    _STD_NORM = statistics.NormalDist(0.0, 1.0)
    def _norm_ppf(p: float) -> float:
        return float(_STD_NORM.inv_cdf(p))

DATASET_DIR = Path(__file__).resolve().parent
ROOT_DIR = DATASET_DIR.parent
CATALOG_PATH = DATASET_DIR / "strategy_catalog.csv"
LIMITS_CACHE_PATH = ROOT_DIR / "data" / "meta_parquet" / "v3_extra" / "exchange_limits.json"

DEFAULT_MIN_NOTIONAL: Dict[str, float] = {"BTC": 50.0, "ETH": 20.0, "SOL": 5.0}


def _normalize_coin(coin: Optional[str]) -> Optional[str]:
    if not coin:
        return None
    c = str(coin).strip().upper()
    for suf in ("USDT", "USDC", "BUSD", "USD", "-PERP", "_PERP"):
        if c.endswith(suf) and len(c) > len(suf):
            c = c[: -len(suf)]
            break
    return c


def load_min_notional() -> Dict[str, float]:
    """Load cached live Binance MIN_NOTIONAL limits (fallback to DEFAULT_MIN_NOTIONAL)."""
    limits = dict(DEFAULT_MIN_NOTIONAL)
    if LIMITS_CACHE_PATH.exists():
        try:
            raw = json.loads(LIMITS_CACHE_PATH.read_text(encoding="utf-8"))
            for sym, info in raw.items():
                base = _normalize_coin(sym)
                if not base or not isinstance(info, dict):
                    continue
                eff = info.get("effective_min_notional_usdt") or info.get("futures_min_notional_usdt")
                if eff is not None and float(eff) > 0:
                    limits[base] = float(eff)
        except Exception:
            pass
    return limits


def load_n_trials_cum() -> int:
    """Read cumulative pre-registered trial count from strategy_catalog.csv (fallback 83)."""
    if CATALOG_PATH.exists():
        try:
            with CATALOG_PATH.open("r", encoding="utf-8-sig", newline="") as f:
                n = sum(1 for _ in csv.DictReader(f))
            if n > 0:
                return n
        except Exception:
            pass
    return 83


def refresh_min_notional(symbols: Optional[List[str]] = None, timeout: float = 8.0) -> Dict[str, float]:
    """Fetch live Binance USDT-M Futures & Spot MIN_NOTIONAL filters and update cache."""
    import httpx

    target_syms = [f"{_normalize_coin(s)}USDT" for s in (symbols or ["BTC", "ETH", "SOL"])]
    fut_map: Dict[str, float] = {}
    spot_map: Dict[str, float] = {}

    with httpx.Client(timeout=timeout) as client:
        r_f = client.get("https://fapi.binance.com/fapi/v1/exchangeInfo")
        r_f.raise_for_status()
        for s in r_f.json().get("symbols", []):
            sym = s.get("symbol")
            if sym in target_syms:
                for flt in s.get("filters", []):
                    if flt.get("filterType") == "MIN_NOTIONAL":
                        fut_map[sym] = float(flt.get("notional", 5.0))

        r_s = client.get("https://api.binance.com/api/v3/exchangeInfo")
        r_s.raise_for_status()
        for s in r_s.json().get("symbols", []):
            sym = s.get("symbol")
            if sym in target_syms:
                for flt in s.get("filters", []):
                    if flt.get("filterType") in ("NOTIONAL", "MIN_NOTIONAL"):
                        spot_map[sym] = float(flt.get("minNotional", 5.0))

    updated: Dict[str, Any] = {}
    if LIMITS_CACHE_PATH.exists():
        try:
            updated = json.loads(LIMITS_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            updated = {}
    for sym in target_syms:
        f_min = fut_map.get(sym, DEFAULT_MIN_NOTIONAL.get(_normalize_coin(sym) or "", 5.0))
        s_min = spot_map.get(sym, 5.0)
        entry = updated.get(sym, {})
        entry.update({
            "futures_min_notional_usdt": f_min,
            "spot_min_notional_usdt": s_min,
            "effective_min_notional_usdt": max(f_min, s_min),
        })
        updated[sym] = entry
        MIN_NOTIONAL[_normalize_coin(sym) or sym] = max(f_min, s_min)

    if LIMITS_CACHE_PATH.parent.exists():
        LIMITS_CACHE_PATH.write_text(json.dumps(updated, indent=2, ensure_ascii=False), encoding="utf-8")
    return dict(MIN_NOTIONAL)


MIN_NOTIONAL: Dict[str, float] = load_min_notional()
N_TRIALS_CUM: int = load_n_trials_cum()


def luck_sharpe(n_trials: int, T_days: float, periods: int = 365) -> float:
    """Bailey & López de Prado (2014) 零假設最大預期年化夏普近似下限 SR0_ann。"""
    nt = max(2, int(n_trials))
    t_eff = max(1.0, float(T_days))
    emc = 0.5772156649
    sr0 = (1.0 - emc) * _norm_ppf(1.0 - 1.0 / nt) + emc * _norm_ppf(1.0 - 1.0 / (nt * math.e))
    return float(sr0 * math.sqrt(periods / t_eff))


PARAM_ALIASES: Dict[str, str] = {
    "fee_roundtrip_pct": "fee_roundtrip",
    "rt_fee": "fee_roundtrip",
    "fee": "fee_roundtrip",
    "net_cagr": "cagr",
    "annual_return": "cagr",
    "mdd": "mdd_1x",
    "max_drawdown": "mdd_1x",
    "sharpe": "net_sharpe",
    "sharpe_ann": "net_sharpe",
    "wr": "win_rate",
    "llm_leverage": "llm_sets_leverage",
    "oos_tuning": "uses_oos_tuning",
    "timeframe": "tf",
}


def _normalize_proposal_keys(p: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(p)
    for alias, canon in PARAM_ALIASES.items():
        if canon not in out and alias in out and out[alias] is not None:
            out[canon] = out[alias]
    return out


def review(p: Dict[str, Any]) -> Dict[str, Any]:
    """確定性策略提案審核器。

    核心欄位（缺值填 None）：
      tf, fee_roundtrip, tp_pct, win_rate, rr, net_sharpe, dsr, mdd_1x,
      regimes_pos (0-5), best_regime_share, equity, coin, leg_notional,
      new_trials, uses_oos_tuning, llm_sets_leverage

    選用擴充欄位（來自 rules_of_thumb.md ROT-02~ROT-10）：
      strategy_type ('directional' | 'market_neutral'), cagr, T_days,
      n_trades, boot_ci95_lo, annual_turnover_drag, gross_sharpe,
      uses_funding_contrarian_naked, uses_ml_filter, baseline_net_exp
    """
    p = _normalize_proposal_keys(p)
    fails: List[str] = []
    warns: List[str] = []
    g = lambda k: p.get(k)

    stype = str(g("strategy_type") or "directional").strip().lower()
    is_neutral = any(k in stype for k in ("neutral", "funding_arb", "arb", "carry"))
    tf_norm = str(g("tf")).strip().upper() if g("tf") is not None else None

    # ROT-01: 1H (或更低週期) 事前吃單成本佔 TP > 10%
    if tf_norm in ("1H", "30M", "15M", "5M", "1M") and g("fee_roundtrip") is not None and g("tp_pct") is not None:
        if float(g("tp_pct")) <= 0 or float(g("fee_roundtrip")) / float(g("tp_pct")) > 0.10:
            ratio = float(g("fee_roundtrip")) / max(float(g("tp_pct")), 1e-9)
            fails.append(f"ROT-01 成本佔 TP 達 {ratio:.1%}（超過 10%），吃單成本將反殺毛利")

    # ROT-02: 年化換手成本 > 3% 且無足夠毛夏普緩衝
    if g("annual_turnover_drag") is not None and float(g("annual_turnover_drag")) > 0.03:
        g_sh = g("gross_sharpe")
        if g_sh is None or float(g_sh) <= 1.5:
            fails.append(f"ROT-02 年化換手成本拖累 {float(g('annual_turnover_drag')):.1%} > 3.0%，摩擦過高")

    # ROT-03: 禁止以極端資金費率作為方向性逆勢裸單
    if g("uses_funding_contrarian_naked"):
        fails.append("ROT-03 禁止對極端資金費率裸開方向性逆勢單（6 年實證全虧 -62.5%~-77.1%）")

    # ROT-04: Meta-Labeling GIGO 紅線
    if g("uses_ml_filter") and g("baseline_net_exp") is not None and float(g("baseline_net_exp")) <= 0.0:
        fails.append(
            f"ROT-04 純規則基線淨期望 {float(g('baseline_net_exp')):.3%} <= 0，Meta-Labeling 無法將負期望基線轉正"
        )

    # ROT-05: 雙高幻想目標 & 損益平衡檢查
    wr = g("win_rate")
    rr = g("rr")
    if wr is not None and rr is not None:
        wr_f, rr_f = float(wr), float(rr)
        if wr_f >= 0.80 and rr_f >= 2.0:
            fails.append(f"ROT-05 不可行目標：勝率≥80% 且盈虧比≥2 於 {N_TRIALS_CUM} 組實證中 0 組出現")
        if rr_f > 0:
            be = 1.0 / (1.0 + rr_f)
            if wr_f < be:
                fails.append(f"ROT-05 勝率 {wr_f:.1%} 低於盈虧比 {rr_f:.2f} 的損益平衡 {be:.1%}")

    # ROT-06: 多重檢定 DSR & 淨夏普門檻
    nt = N_TRIALS_CUM + int(g("new_trials") or 0)
    t_days = float(g("T_days") or 2180.0)
    sr0_ann = luck_sharpe(nt, t_days)
    sharpe_floor = 2.0 if is_neutral else 1.0

    if g("dsr") is not None and float(g("dsr")) < 0.95:
        fails.append(f"ROT-06 DSR {float(g('dsr')):.3f} < 0.95（累積 N_trials={nt}，運氣夏普門檻≈{sr0_ann:.2f}）")
    if g("net_sharpe") is not None and float(g("net_sharpe")) < sharpe_floor:
        fails.append(f"ROT-06 淨夏普 {float(g('net_sharpe')):.2f} < {sharpe_floor:.1f}（累積 N_trials={nt} 運氣基準≈{sr0_ann:.2f}）")

    # ROT-07: 樣本數 & 日期分群 Bootstrap 下界
    if g("n_trades") is not None and int(g("n_trades")) < 100:
        fails.append(f"ROT-07 有效樣本僅 {int(g('n_trades'))} 筆 < 100，樣本集中不足以推論顯著性")
    if g("boot_ci95_lo") is not None and float(g("boot_ci95_lo")) <= 0.0:
        fails.append(f"ROT-07 日期分群 Bootstrap 淨期望 95% 下界 {float(g('boot_ci95_lo')):.4%} <= 0")

    # ROT-08: 市場中性/套利類年化下限（需顯著高於 4% 美元無風險利率）
    cagr_val = g("cagr") if g("cagr") is not None else (g("net_cagr") if g("net_cagr") is not None else g("annual_return"))
    if is_neutral and cagr_val is not None and float(cagr_val) < 0.06:
        fails.append(f"ROT-08 市場中性淨年化 {float(cagr_val):.2%} < 6.0%（接近 4% 無風險利率，缺乏超額補償）")

    # ROT-09: 1x 最大回撤上限（方向型 25%、市場中性 5%）
    mdd_cap = 0.05 if is_neutral else 0.25
    if g("mdd_1x") is not None and abs(float(g("mdd_1x"))) > mdd_cap:
        fails.append(f"ROT-09 1x 最大回撤 {abs(float(g('mdd_1x'))):.1%} > {mdd_cap:.0%}")

    # Regime 穩健度與集中度
    reg_floor = 4 if is_neutral else 3
    if g("regimes_pos") is not None and int(g("regimes_pos")) < reg_floor:
        fails.append(f"僅 {int(g('regimes_pos'))}/5 個 regime 為正（需≥{reg_floor}/5），高度依賴單一行情")
    if g("best_regime_share") is not None and float(g("best_regime_share")) > 0.60:
        fails.append(f"單一 regime 貢獻 {float(g('best_regime_share')):.1%} 獲利（>60%）")

    # ROT-10: 交易所真實最小名目容量檢查
    coin_key = _normalize_coin(g("coin"))
    if coin_key:
        need = MIN_NOTIONAL.get(coin_key, 5.0) * 3.0
        if g("leg_notional") is not None:
            if float(g("leg_notional")) < need:
                fails.append(f"ROT-10 容量不足：{coin_key} 每腿需≥{need:.0f}U（3×最小名目），目前 {float(g('leg_notional')):.1f}U")
        elif g("equity") is not None and is_neutral:
            est_leg = float(g("equity")) / 2.0
            if est_leg < need:
                fails.append(f"ROT-10 容量不足：以總本金 {float(g('equity')):.0f}U 拆雙腿（{est_leg:.1f}U/腿）低於 {coin_key} 門檻 {need:.0f}U")

    if g("equity") is not None and float(g("equity")) <= 100.0 and not fails:
        warns.append(f"ROT-10 小資金提醒（本金 {float(g('equity')):.0f}U）：實盤須嚴守單一出場、最多 2 倉與固定波動目標槓桿")

    # 紀律與工程紅線
    if g("uses_oos_tuning"):
        fails.append("ROT-11 使用樣本外結果調參，OOS 驗證已失效")
    if g("llm_sets_leverage"):
        fails.append("LLM 信心度決定槓桿：未校準且不可重現，槓桿必須由確定性波動率目標決定")
    if int(g("new_trials") or 0) > 8:
        warns.append(f"單輪試驗數 {int(g('new_trials'))} > 8，多重檢定門檻快速升高，建議縮減並預先註冊")

    # 確定性精算欄位（供模型白話解釋，杜絕模型心算誤差）
    computed: Dict[str, Any] = {
        "n_trials_cumulative": nt,
        "luck_sharpe_ann": round(sr0_ann, 4),
    }
    if g("fee_roundtrip") is not None and g("tp_pct") is not None and float(g("tp_pct")) > 0:
        c2tp = float(g("fee_roundtrip")) / float(g("tp_pct"))
        computed["cost_to_tp_ratio"] = round(c2tp, 6)
        computed["cost_to_tp_pct"] = round(c2tp * 100.0, 2)
        computed["min_tp_pct_for_10pct_rule"] = round(float(g("fee_roundtrip")) / 0.10 * 100.0, 2)
    if rr is not None and float(rr) > 0:
        be_wr = 1.0 / (1.0 + float(rr))
        computed["breakeven_win_rate"] = round(be_wr, 6)
        computed["breakeven_win_rate_pct"] = round(be_wr * 100.0, 2)
    if coin_key:
        m_not = MIN_NOTIONAL.get(coin_key, 5.0)
        computed["coin"] = coin_key
        computed["exchange_min_notional_usdt"] = m_not
        computed["required_min_leg_notional_usdt"] = round(m_not * 3.0, 2)
        computed["required_min_capital_2legs_usdt"] = round(m_not * 6.0, 2)

    # 零實證防誤放行保護：若完全沒有提供任何可檢核之數值／風控／成本／容量欄位，禁止靜默放行
    checkable_keys = (
        "fee_roundtrip", "tp_pct", "win_rate", "rr", "net_sharpe", "dsr", "mdd_1x",
        "regimes_pos", "best_regime_share", "leg_notional", "cagr", "n_trades",
        "boot_ci95_lo", "annual_turnover_drag", "uses_oos_tuning", "llm_sets_leverage",
        "uses_funding_contrarian_naked", "uses_ml_filter",
    )
    if not fails and not any(g(k) is not None for k in checkable_keys):
        fails.append("缺少可供確定性閘門檢核的數值欄位（夏普/DSR/回撤/成本/容量皆空），不得放行")

    verdict = "否決" if fails else ("可進入影子模式驗證" if not warns else "有條件通過")
    return dict(
        verdict=verdict,
        fails=fails,
        warns=warns,
        computed=computed,
        meta=dict(
            strategy_type="market_neutral" if is_neutral else "directional",
            n_trials_cumulative=nt,
            luck_sharpe_ann=round(sr0_ann, 4),
            min_notional_table=dict(MIN_NOTIONAL),
        ),
    )


def audit_catalog(catalog_path: Path = CATALOG_PATH) -> Dict[str, Any]:
    """將確定性審核器回歸套用至 strategy_catalog.csv 全部 83 組歷史實驗，驗證零誤放行。"""
    total, rejected, approved = 0, 0, 0
    approved_ids: List[str] = []
    with catalog_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            total += 1
            is_neut = row["strategy_type"] == "market_neutral_funding_arb"
            reg_pos = int(str(row["regimes_positive"]).split("/")[0])
            # Parse tp_pct proxy for 1H rows where params has tp=...
            proposal: Dict[str, Any] = dict(
                strategy_type="market_neutral" if is_neut else "directional",
                tf=row["timeframe"],
                net_sharpe=float(row["net_sharpe"]),
                dsr=float(row["dsr_cum83"]),
                mdd_1x=float(row["mdd_1x_pct"]) / 100.0,
                regimes_pos=reg_pos,
                best_regime_share=float(row["max_regime_profit_share"]),
                cagr=float(row["cagr_pct"]) / 100.0,
                n_trades=int(row["n_trades"]),
                boot_ci95_lo=float(row["boot_ci95_lo"]) if row["boot_ci95_lo"] not in ("", "nan", "NaN") else None,
                new_trials=0,
            )
            if row["win_rate_ref"] not in ("", "nan", "NaN"):
                proposal["win_rate"] = float(row["win_rate_ref"])
            if row["payoff_rr_ref"] not in ("", "nan", "NaN"):
                proposal["rr"] = float(row["payoff_rr_ref"])
            res = review(proposal)
            if res["verdict"] == "否決":
                rejected += 1
            else:
                approved += 1
                approved_ids.append(row["strategy_id"])
    return dict(total=total, rejected=rejected, approved=approved, approved_ids=approved_ids)


def main() -> None:
    ap = argparse.ArgumentParser(description="確定性量化策略提案審核器")
    ap.add_argument("--json", type=str, default=None, help="以 JSON 字串輸入單一提案進行審核")
    ap.add_argument("--audit-catalog", action="store_true", help="對 strategy_catalog.csv 全部 83 組做回歸審核")
    ap.add_argument("--refresh-limits", action="store_true", help="向幣安即時更新 MIN_NOTIONAL 門檻")
    args = ap.parse_args()

    if args.refresh_limits:
        lim = refresh_min_notional()
        print(json.dumps({"refreshed_min_notional": lim}, ensure_ascii=False, indent=2))
        if not args.json and not args.audit_catalog:
            return

    if args.audit_catalog:
        rep = audit_catalog()
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        sys.exit(0 if rep["approved"] == 0 else 2)

    if args.json:
        raw_json = sys.stdin.read() if args.json == "-" else args.json
        prop = json.loads(raw_json)
        print(json.dumps(review(prop), ensure_ascii=False, indent=2))
        return

    demo = dict(
        tf="1H", fee_roundtrip=0.0017, tp_pct=0.012, win_rate=0.80, rr=2.0,
        net_sharpe=0.5, dsr=0.2, mdd_1x=-0.4, regimes_pos=2, coin="BTC",
        leg_notional=40, new_trials=20, uses_oos_tuning=True, llm_sets_leverage=True,
    )
    print(json.dumps(review(demo), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
