"""Build balanced LoRA SFT v2 dataset: exact 15% Quant Negative-Results & Tool-Calling
+ 85% General Traditional Chinese Instructions (`yentinglin/TaiwanChat`).

Fixes all catalog schema mappings (`logic`, `mdd_1x_pct / 100`, `failure_summary`),
cleanly extracts Section 二 ROT-01..ROT-11 explanations, adds structured tool-call JSON
extraction & plain-Chinese explanation examples for `proposal_gate.review()`, and mixes
strictly 15% domain + 85% general Chinese instructions so the fine-tuned model never
suffers catastrophic forgetting or "reject everything" collapse.

Outputs:
  - neg_results_dataset/sft_domain_v2.jsonl (domain-only audit copy)
  - neg_results_dataset/sft_train_v2.jsonl  (90% stratified train split, 15/85 mix)
  - neg_results_dataset/sft_eval_v2.jsonl   (10% stratified eval split, 15/85 mix)
"""
from __future__ import annotations

import ast
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neg_results_dataset import proposal_gate

DATASET_DIR = Path(__file__).resolve().parent
CATALOG_PATH = DATASET_DIR / "strategy_catalog.csv"
ROT_PATH = DATASET_DIR / "rules_of_thumb.md"
HF_CACHE_DIR = ROOT / "data" / "hf_cache"

SYSTEM_REVIEWER = (
    "你是量化策略審核助理。依實證與固定閘門判斷提案；凡涉及數值計算（成本佔TP比、損益平衡勝率、容量需求、運氣夏普門檻）或含具體數值參數的提案審核，"
    "必須先輸出 <tool_call>{\"tool\": \"proposal_gate.review\", \"params\": {...}}</tool_call> 呼叫審核器，嚴禁自行心算；"
    "不預測漲跌、不下單、不調槓桿、不承諾報酬。若使用者詢問與交易無關的一般問題，請直接以繁體中文友善回答，不要呼叫工具。"
)
SYSTEM_GENERAL = "你是一個專業、客觀且友善的繁體中文 AI 助理。"

UNIFORM_TAGS = {"無增益", "樣本集中"}


def col(df: pd.DataFrame, *names: str) -> str | None:
    for n in names:
        if n in df.columns:
            return n
    return None


def clean_tags(v: Any) -> List[str]:
    try:
        t = ast.literal_eval(v) if isinstance(v, str) and v.startswith("[") else re.split(r"[;,|]", str(v))
    except Exception:
        t = [str(v)]
    return [x.strip() for x in t if x.strip() and x.strip() not in UNIFORM_TAGS]


def build_domain_samples(seed: int = 11) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    cat = pd.read_csv(CATALOG_PATH)
    rot_md = ROT_PATH.read_text(encoding="utf-8")

    C = dict(
        desc=col(cat, "logic", "strategy_logic", "desc", "name"),
        params=col(cat, "params"),
        sharpe=col(cat, "net_sharpe", "sharpe_net", "sharpe"),
        dsr=col(cat, "dsr_cum83", "dsr_cum", "dsr"),
        mdd=col(cat, "mdd_1x_pct", "mdd_1x", "mdd"),
        tags=col(cat, "failure_tags"),
        diag=col(cat, "failure_summary", "diagnosis", "failure_diag"),
    )
    assert C["desc"] and C["sharpe"] and C["dsr"] and C["mdd"] and C["tags"], f"Missing columns: {C}"
    mdd_is_pct = C["mdd"].endswith("_pct")

    Q_TEMPLATES = [
        "我想測「{d}」，值得嗎？",
        "「{d}」回測不錯，可以上線嗎？",
        "審核提案：{d}，資金 100U。",
        "有人推薦「{d}」，你怎麼評估？",
    ]

    def neg_answer(r: pd.Series) -> str:
        tags = clean_tags(r[C["tags"]])
        why = "、".join(tags) if tags else "未通過全部閘門"
        parts = ["結論：否決，不建議上線。"]
        mdd_val = float(r[C["mdd"]]) / 100.0 if mdd_is_pct else float(r[C["mdd"]])
        stat = [
            f"淨夏普 {float(r[C['sharpe']]):.2f}",
            f"DSR(累積) {float(r[C['dsr']]):.3f}",
            f"1x 最大回撤 {mdd_val:.1%}",
        ]
        parts.append("實證：" + "、".join(stat) + "。")
        parts.append(f"主要失敗原因：{why}。")
        if C["diag"] and isinstance(r[C["diag"]], str) and r[C["diag"]].strip():
            parts.append(r[C["diag"]].strip().replace("中位事前中位", "事前中位"))
        parts.append("若要重做：先預註冊試驗數，扣費後做日期 bootstrap，分 regime 報告。")
        return "\n".join(parts)

    samples: List[Dict[str, Any]] = []

    # 1) All 83 negative catalog strategies x 2 phrasings = 166 samples
    for _, r in cat.iterrows():
        desc_txt = f"{r[C['desc']]}（參數：{r[C['params']]}）" if C["params"] else str(r[C["desc"]])
        for q in rng.sample(Q_TEMPLATES, 2):
            samples.append({
                "source": "neg_catalog",
                "messages": [
                    {"role": "system", "content": SYSTEM_REVIEWER},
                    {"role": "user", "content": q.format(d=desc_txt)},
                    {"role": "assistant", "content": neg_answer(r)},
                ],
            })

    # 2) ROT-01 .. ROT-11 cleanly parsed from Section 二 (excluding summary table pipes!)
    sec2 = rot_md.split("## 二、逐條實證法則與數據拆解", 1)[-1]
    sec2 = sec2.split("## 三、失敗原因標籤分布總覽", 1)[0]
    rot_matches = list(re.finditer(r"###\s*(ROT-\d+)[｜|：:\s]*(.+?)(?=\n###\s*ROT-\d+|\Z)", sec2, re.S))
    assert len(rot_matches) == 11, f"Expected 11 ROT rules in Section 2, got {len(rot_matches)}"
    for m in rot_matches:
        rid = m.group(1)
        body = re.sub(r"\s+", " ", m.group(2)).strip()[:550]
        for q, a in [
            (f"{rid} 的內容與理由是什麼？", f"{rid}：{body}"),
            (f"審核時什麼情況要觸發 {rid}？", f"依實證紅線 {rid}：{body}"),
        ]:
            samples.append({
                "source": "rot",
                "messages": [
                    {"role": "system", "content": SYSTEM_REVIEWER},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ],
            })

    # 3) Borderline & conceptual synthetic cases (x3 = 15 samples)
    SYN = [
        (
            "假設某策略淨夏普 1.4、DSR 0.97、1x MDD -18%、4/5 regime 為正、最佳 regime 貢獻 45%、與既有策略相關 0.1、容量合規。",
            "結論：通過全部閘門，可進入影子模式 ≥100 筆驗證，不直接實盤。\n"
            "（此為假設情境，不是本專案 83 組實證結果；實盤前仍須確認滑價與成交品質。）",
        ),
        (
            "假設某策略淨夏普 1.1、DSR 0.93、其餘皆達標。",
            "結論：否決（臨界）。DSR 0.93 < 0.95，多重檢定後仍不顯著；可在預註冊後增加樣本再評，不得放寬閘門。",
        ),
        (
            "假設某策略各項達標但 1x MDD -31%。",
            "結論：否決（臨界）。1x 最大回撤超過 25% 上限；可研究降低風險目標或分散，但須重新計入試驗次數。",
        ),
        (
            "什麼樣的結果代表我該停止研究？",
            "累積試驗數持續增加卻沒有任何組合通過閘門時，應結案；繼續挖掘主要增加假陽性，不增加真 Alpha。",
        ),
        (
            "策略毛勝率很高，為什麼淨值還是虧？",
            "高毛勝率不等於正期望：策略 D 毛勝率 100%，但 45.2% 輪次被約 0.21% 成本反殺翻負。評估請看淨期望、DSR 與回撤，不要看勝率。",
        ),
    ]
    for _ in range(3):
        for q, a in SYN:
            samples.append({
                "source": "synthetic",
                "messages": [
                    {"role": "system", "content": SYSTEM_REVIEWER},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ],
            })

    # 4) Structured Tool-Call Extraction (`<tool_call>`) & Plain-Chinese Explanation examples
    # Teaches strict 2-stage protocol: NEVER do mental math -> ALWAYS call proposal_gate.review!
    TOOL_CASES: List[Tuple[str, Dict[str, Any]]] = [
        ("請幫我計算並審核：1H 策略來回手續費加滑點 0.17%，目標停利 TP 為 1.4%，這會過 ROT-01 嗎？",
         {"tf": "1H", "fee_roundtrip": 0.0017, "tp_pct": 0.014}),
        ("幫我算一下：1H 吃單來回成本 0.20%，停利目標 2.2%，成本佔 TP 的比例是多少？",
         {"tf": "1H", "fee_roundtrip": 0.0020, "tp_pct": 0.022}),
        ("我有個 1H 突破策略，手續費來回 0.17%、TP 1.1%，勝率 45%、盈虧比 1.5，幫我用審核器檢查。",
         {"tf": "1H", "fee_roundtrip": 0.0017, "tp_pct": 0.011, "win_rate": 0.45, "rr": 1.5}),
        ("如果盈虧比是 1.6，損益平衡勝率是多少？我目前實測勝率 35%，有達標嗎？",
         {"win_rate": 0.35, "rr": 1.6}),
        ("盈虧比 2.2 的策略，損益平衡勝率怎麼算？如果勝率 40% 能不能過？",
         {"win_rate": 0.40, "rr": 2.2}),
        ("幫我算損益平衡勝率：盈虧比 1.25、勝率 48%，另外 1x 最大回撤是 -22%。",
         {"win_rate": 0.48, "rr": 1.25, "mdd_1x": -0.22}),
        ("我帳戶只有 100U，想做 BTC 期現套利，每腿名目 50U，請算出容量門檻並幫我審核。",
         {"strategy_type": "market_neutral", "coin": "BTC", "equity": 100, "leg_notional": 50}),
        ("200U 本金拿來做 ETH 合約，單腿名目 45U，請檢查容量是否符合 3 倍最小下單額。",
         {"coin": "ETH", "equity": 200, "leg_notional": 45}),
        ("我用 80U 做 SOL，單腿名目 40U，請確認 SOL 的容量需求跟合規與否。",
         {"coin": "SOL", "equity": 80, "leg_notional": 40}),
        ("請審核這組日線策略：淨夏普 1.5、DSR 0.98、1x 回撤 -16%、4/5 個 regime 為正、最佳 regime 佔比 38%、SOL 每腿 30U、新增試驗 4 組。",
         {"tf": "1D", "net_sharpe": 1.5, "dsr": 0.98, "mdd_1x": -0.16, "regimes_pos": 4, "best_regime_share": 0.38, "coin": "SOL", "leg_notional": 30, "new_trials": 4}),
        ("這組日線多空策略淨夏普 1.25、DSR 0.96、1x MDD -20%、4/5 regime 正、單一 regime 42%、ETH 每腿 80U、本輪測了 14 組參數，能過嗎？",
         {"tf": "1D", "net_sharpe": 1.25, "dsr": 0.96, "mdd_1x": -0.20, "regimes_pos": 4, "best_regime_share": 0.42, "coin": "ETH", "leg_notional": 80, "new_trials": 14}),
        ("幫我算一下：新增 12 組試驗在 6 年（2180天）日頻下運氣夏普門檻是多少？目前淨夏普 0.88、DSR 0.65。",
         {"T_days": 2180, "new_trials": 12, "net_sharpe": 0.88, "dsr": 0.65}),
        ("幫我審核：我用 OOS 測試集挑了最好的參數，再用 LLM 信心度自動調 2x~10x 槓桿，回測勝率 82%、盈虧比 2.1。",
         {"win_rate": 0.82, "rr": 2.1, "uses_oos_tuning": True, "llm_sets_leverage": True}),
        ("審核這套市場中性資金費率套利：淨年化 5.2%、夏普 4.8、DSR 0.99、回撤 -1.2%、4/5 regime 正、單一 regime 貢獻 65%、BTC 每腿 180U。",
         {"strategy_type": "market_neutral", "cagr": 0.052, "net_sharpe": 4.8, "dsr": 0.99, "mdd_1x": -0.012, "regimes_pos": 4, "best_regime_share": 0.65, "coin": "BTC", "leg_notional": 180}),
        ("審核市場中性策略：淨年化 8.5%、夏普 3.2、DSR 0.99、回撤 -2.1%、5/5 regime 正、最佳 regime 28%、交易輪次 120 筆、BTC 每腿 200U、新增試驗 3 組。",
         {"strategy_type": "market_neutral", "cagr": 0.085, "net_sharpe": 3.2, "dsr": 0.99, "mdd_1x": -0.021, "regimes_pos": 5, "best_regime_share": 0.28, "n_trades": 120, "coin": "BTC", "leg_notional": 200, "new_trials": 3}),
        ("我打算對資金費率極端正值裸空做 24H 逆勢，1H 成本 0.17%、TP 1.5%，幫我算成本比並審查。",
         {"tf": "1H", "fee_roundtrip": 0.0017, "tp_pct": 0.015, "uses_funding_contrarian_naked": True}),
        ("純規則基線淨期望 -0.18%，我想加 LightGBM Meta-Labeling 過濾來轉正，淨夏普 0.4、DSR 0.12，幫我審查。",
         {"uses_ml_filter": True, "baseline_net_exp": -0.0018, "net_sharpe": 0.4, "dsr": 0.12}),
        ("每週換手造成年化成本拖累 5.5%，策略 1x 回撤 -35%、僅 2/5 regime 為正，幫我檢查。",
         {"annual_turnover_drag": 0.055, "mdd_1x": -0.35, "regimes_pos": 2}),
        ("這套 4H 策略只跑出 72 筆樣本，日期 bootstrap 淨期望下界是 -0.0015，夏普 0.75、DSR 0.40，能進影子單嗎？",
         {"tf": "4H", "n_trades": 72, "boot_ci95_lo": -0.0015, "net_sharpe": 0.75, "dsr": 0.40}),
        ("300U 做 BTC 單腿 150U，淨夏普 1.15、DSR 0.96、1x MDD -21%、3/5 regime 正、最佳 regime 52%、新增試驗 5 組，請審查。",
         {"tf": "1D", "coin": "BTC", "equity": 300, "leg_notional": 150, "net_sharpe": 1.15, "dsr": 0.96, "mdd_1x": -0.21, "regimes_pos": 3, "best_regime_share": 0.52, "new_trials": 5}),
        ("幫我算 1H 成本佔 TP 比例：來回成本 0.18%、目標停利 0.9%。",
         {"tf": "1H", "fee_roundtrip": 0.0018, "tp_pct": 0.009}),
        ("請問盈虧比 3.0 的損益平衡勝率是多少？",
         {"rr": 3.0}),
        ("幫我算一下做 BTC 至少每腿要多少名目才符合 3 倍最小下單額？目前每腿 120U。",
         {"coin": "BTC", "leg_notional": 120}),
        ("幫我算一下做 ETH 每腿 65U 合不合規？",
         {"coin": "ETH", "leg_notional": 65}),
        ("請幫我計算：1H 策略手續費來回 0.17%，目標止盈 TP 是 1.0%，成本佔 TP 幾趴？",
         {"tf": "1H", "fee_roundtrip": 0.0017, "tp_pct": 0.010}),
        ("如果我的策略盈虧比是 1.5，需要多少勝率才能損益平衡？目前勝率 38%。",
         {"win_rate": 0.38, "rr": 1.5}),
        ("我想拿 100U 做 BTC 永續合約，每腿只有 35U，請問容量門檻需要多少U？",
         {"coin": "BTC", "equity": 100, "leg_notional": 35}),
        ("假設本輪新增 6 組試驗，樣本 2180 天，運氣夏普門檻大概是多少？目前淨夏普 1.15、DSR 0.96、1x 回撤 -19%、4/5 regime 正、最佳 regime 40%。",
         {"T_days": 2180, "new_trials": 6, "net_sharpe": 1.15, "dsr": 0.96, "mdd_1x": -0.19, "regimes_pos": 4, "best_regime_share": 0.40}),
        ("幫我檢核臨界策略：日線淨夏普 1.08、DSR 0.92、1x 回撤 -18%、4/5 regime 正、最佳 regime 42%、SOL 每腿 25U。",
         {"tf": "1D", "net_sharpe": 1.08, "dsr": 0.92, "mdd_1x": -0.18, "regimes_pos": 4, "best_regime_share": 0.42, "coin": "SOL", "leg_notional": 25}),
        ("檢核這組策略：日線淨夏普 1.30、DSR 0.96、1x 最大回撤 -29%、4/5 regime 正、最佳 regime 35%、ETH 每腿 70U。",
         {"tf": "1D", "net_sharpe": 1.30, "dsr": 0.96, "mdd_1x": -0.29, "regimes_pos": 4, "best_regime_share": 0.35, "coin": "ETH", "leg_notional": 70}),
        ("請幫我計算 SOL 的 3 倍最小下單額容量需求，若我每腿開 12U 夠不夠？",
         {"coin": "SOL", "leg_notional": 12}),
        ("請算一下 1H 成本 0.22%、TP 3.0% 的成本佔比，以及盈虧比 2.4 的損益平衡勝率。",
         {"tf": "1H", "fee_roundtrip": 0.0022, "tp_pct": 0.030, "rr": 2.4}),
    ]

    def _plain_explain(res: Dict[str, Any]) -> str:
        lines = [f"審核結論：{res['verdict']}。"]
        comp = res.get("computed") or {}
        c_parts = []
        if "cost_to_tp_pct" in comp:
            c_parts.append(f"成本佔 TP 比例為 {comp['cost_to_tp_pct']:.2f}%（10% 紅線要求 TP 至少 {comp['min_tp_pct_for_10pct_rule']:.2f}%）")
        if "breakeven_win_rate_pct" in comp:
            c_parts.append(f"損益平衡勝率為 {comp['breakeven_win_rate_pct']:.2f}%")
        if "required_min_leg_notional_usdt" in comp:
            c_parts.append(
                f"{comp['coin']} 交易所最小名目 {comp['exchange_min_notional_usdt']:.0f}U，"
                f"3 倍容量門檻為每腿 {comp['required_min_leg_notional_usdt']:.0f}U（雙腿合計至少 {comp['required_min_capital_2legs_usdt']:.0f}U）"
            )
        if "luck_sharpe_ann" in comp:
            c_parts.append(f"累積 N_trials={comp['n_trials_cumulative']} 的運氣夏普門檻約 {comp['luck_sharpe_ann']:.2f}")
        if c_parts:
            lines.append("確定性計算結果：" + "；".join(c_parts) + "。")
        if res["fails"]:
            lines.append("否決原因：\n" + "\n".join(f"- {x}" for x in res["fails"]))
        if res["warns"]:
            lines.append("注意事項：\n" + "\n".join(f"- {x}" for x in res["warns"]))
        if res["verdict"] == "可進入影子模式驗證":
            lines.append("建議下一步：先執行 ≥100 筆影子單紀錄滑價與實際成交品質，未達標前不啟用實盤。")
        elif res["verdict"] == "有條件通過":
            lines.append("建議下一步：先處理上述警告並補齊預註冊紀錄後，再進入 ≥100 筆影子模式驗證。")
        else:
            lines.append("建議下一步：依上述紅線修正或直接結案，不得放寬閘門或用 OOS 結果回頭調參。")
        return "\n".join(lines)

    for user_q, params in TOOL_CASES:
        tc_str = "<tool_call>\n" + json.dumps({"tool": "proposal_gate.review", "params": params}, ensure_ascii=False) + "\n</tool_call>"
        gate_out = proposal_gate.review(params)
        tr_str = "<tool_result>\n" + json.dumps(gate_out, ensure_ascii=False) + "\n</tool_result>"
        explain = _plain_explain(gate_out)

        # Sample A: Stage-1 single-turn tool extraction (user -> <tool_call>)
        samples.append({
            "source": "tool_extract",
            "messages": [
                {"role": "system", "content": SYSTEM_REVIEWER},
                {"role": "user", "content": user_q},
                {"role": "assistant", "content": tc_str},
            ],
        })
        # Sample B: Full multi-turn extraction + deterministic result -> plain-Chinese explanation
        samples.append({
            "source": "tool_explain",
            "messages": [
                {"role": "system", "content": SYSTEM_REVIEWER},
                {"role": "user", "content": user_q},
                {"role": "assistant", "content": tc_str},
                {"role": "user", "content": f"以下是審核器回傳的確定性結果，請直接據實白話向使用者解釋，不要重新心算：\n{tr_str}"},
                {"role": "assistant", "content": explain},
            ],
        })

    return samples


def fetch_general_chinese_instructions(target_n: int, seed: int = 11) -> List[Dict[str, Any]]:
    """Stream clean Traditional Chinese general instructions from `yentinglin/TaiwanChat`."""
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)
    os.environ["HF_DATASETS_CACHE"] = str(HF_CACHE_DIR / "datasets")
    from datasets import load_dataset

    rng = random.Random(seed)
    ds = load_dataset("yentinglin/TaiwanChat", split="train", streaming=True)

    # Keywords to exclude so general instructions stay cleanly non-trading
    BANNED = ("虛擬貨幣", "加密貨幣", "比特幣", "合約交易", "量化交易", "槓桿", "做空", "止損", "夏普", "回測")
    collected: List[Dict[str, Any]] = []
    seen_q = set()

    for idx, row in enumerate(ds):
        msgs = row.get("messages") or []
        if not msgs or len(msgs) < 2:
            continue
        # Take clean first user -> assistant exchange
        u_msg = next((m for m in msgs if m.get("role") == "user"), None)
        a_msg = next((m for m in msgs if m.get("role") == "assistant"), None)
        if not u_msg or not a_msg:
            continue
        q = str(u_msg.get("content") or "").strip()
        a = str(a_msg.get("content") or "").strip()
        if not (10 <= len(q) <= 450 and 25 <= len(a) <= 800):
            continue
        # Ensure primarily Chinese characters (avoid pure English translation noise)
        zh_chars = len(re.findall(r"[\u4e00-\u9fff]", q + a))
        if zh_chars < 15:
            continue
        if any(b in q or b in a for b in BANNED):
            continue
        key = q[:80]
        if key in seen_q:
            continue
        seen_q.add(key)

        # Half with SYSTEM_REVIEWER (teaches model to answer non-trading Qs normally even under reviewer prompt!)
        # Half with SYSTEM_GENERAL (preserves general assistant persona)
        sys_p = SYSTEM_REVIEWER if (len(collected) % 2 == 0) else SYSTEM_GENERAL
        collected.append({
            "source": "general_zh",
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ],
        })
        if len(collected) >= target_n * 3:
            break
        if idx > 25000:
            break

    rng.shuffle(collected)
    return collected[:target_n]


def main() -> None:
    domain = build_domain_samples(seed=11)
    n_dom = len(domain)
    # Exact 15% domain : 85% general Chinese instructions
    n_gen = round(n_dom * 85.0 / 15.0)
    print(f"Domain samples built: {n_dom} -> fetching {n_gen} general Traditional Chinese samples (15/85 mix)...")
    general = fetch_general_chinese_instructions(target_n=n_gen, seed=11)
    assert len(general) == n_gen, f"Fetched {len(general)} < target {n_gen}"

    # Write domain-only copy for reference/audit
    dom_path = DATASET_DIR / "sft_domain_v2.jsonl"
    with dom_path.open("w", encoding="utf-8") as f:
        for row in domain:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Stratified 90/10 split by source so eval set faithfully mirrors all categories
    rng = random.Random(11)
    by_src: Dict[str, List[Dict[str, Any]]] = {}
    for row in domain + general:
        by_src.setdefault(row["source"], []).append(row)

    train_rows: List[Dict[str, Any]] = []
    eval_rows: List[Dict[str, Any]] = []
    for src, grp in sorted(by_src.items()):
        rng.shuffle(grp)
        cut = max(1, int(len(grp) * 0.9))
        train_rows.extend(grp[:cut])
        eval_rows.extend(grp[cut:])

    rng.shuffle(train_rows)
    rng.shuffle(eval_rows)

    train_path = DATASET_DIR / "sft_train_v2.jsonl"
    eval_path = DATASET_DIR / "sft_eval_v2.jsonl"
    for p, data in [(train_path, train_rows), (eval_path, eval_rows)]:
        with p.open("w", encoding="utf-8") as f:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    all_rows = train_rows + eval_rows
    dom_share = sum(1 for r in all_rows if r["source"] != "general_zh") / len(all_rows)
    gen_share = 1.0 - dom_share
    print(f"TOTAL={len(all_rows)} | train={len(train_rows)} | eval={len(eval_rows)}")
    print(f"RATIO: domain={dom_share*100:.2f}% | general_zh={gen_share*100:.2f}%")
    print("COUNTS BY SOURCE:", pd.Series([r["source"] for r in all_rows]).value_counts().to_dict())
    print("SAMPLE CHECK (neg_catalog[0]):")
    print(domain[0]["messages"][1]["content"])
    print("->", domain[0]["messages"][2]["content"])
    print("\nSAMPLE CHECK (tool_extract[0]):")
    t0 = next(r for r in domain if r["source"] == "tool_extract")
    print(t0["messages"][1]["content"], "->", t0["messages"][2]["content"])


if __name__ == "__main__":
    main()
