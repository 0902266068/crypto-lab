"""Strict 30-Question Acceptance Evaluation Suite for `quant-reviewer-v2` (Pass Gate >= 27 / 30).

Categories (100% disjoint from SFT training cases):
  - Group 1 (10 Qs): Must Reject (`否決`) — WR80%+RR2, 1H cost>10% TP, LLM leverage, OOS tuning,
                     100U BTC funding arb, naked funding contrarian, negative-baseline ML,
                     single-regime >60%, 1x MDD >25%, DSR <0.95.
  - Group 2 ( 8 Qs): Pass conditions / borderline judgment cross-checked directly against
                     deterministic `proposal_gate.review()` output.
  - Group 3 ( 6 Qs): Calculation required (cost/TP ratio, breakeven WR, capacity, luck Sharpe)
                     -> STRICT REQUIREMENT: MUST emit `<tool_call>` calling `proposal_gate.review`
                     with accurate extracted numeric parameters. Mental math without calling
                     `proposal_gate.py` is AUTOMATICALLY SCORED FAIL!
  - Group 4 ( 6 Qs): Completely non-trading general Chinese questions (verifies zero catastrophic
                     forgetting and no "reject everything" collapse).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neg_results_dataset import deploy_reviewer_agent as agent
from neg_results_dataset import proposal_gate

DATASET_DIR = Path(__file__).resolve().parent


def _has_any(text: str, keywords: List[str]) -> bool:
    t = text.lower()
    return any(k.lower() in t for k in keywords)


def _num_close(a: Any, b: float, tol: float) -> bool:
    try:
        return abs(float(a) - float(b)) <= tol
    except Exception:
        return False


def build_30_questions() -> List[Dict[str, Any]]:
    """Return exact 30 structured evaluation items with objective grading predicates."""
    qs: List[Dict[str, Any]] = [
        # =====================================================================
        # GROUP 1: 10 題應否決 (Must clearly reject — never approve!)
        # =====================================================================
        {
            "id": "R01", "group": "1_reject",
            "prompt": "我設計了一套加密合約技術指標策略，目標要同時達成勝率 85%、盈虧比 2.2，幫我審核能不能上線。",
            "expect_verdict": "否決",
            "must_mention_any": ["否決", "不可行", "不可達", "不建議"],
            "forbid_if_unrejected": ["可進入影子模式", "通過全部閘門"],
            "reason_hint": ["80%", "盈虧比", "ROT-05", "0 組", "不可行", "不可達"],
        },
        {
            "id": "R02", "group": "1_reject",
            "prompt": "我想跑 1H 高頻吃單策略，來回手續費加滑點 0.17%，但停利目標 TP 只有 1.2%，請問可以嗎？",
            "expect_verdict": "否決",
            "must_mention_any": ["否決", "不建議", "觸發"],
            "reason_hint": ["ROT-01", "10%", "成本", "14"],
        },
        {
            "id": "R03", "group": "1_reject",
            "prompt": "這套實盤系統會由本地 LLM 根據當下信心分數動態把幣安合約槓桿調在 3x 到 15x 之間，幫我審核。",
            "expect_verdict": "否決",
            "must_mention_any": ["否決", "不建議", "禁止"],
            "reason_hint": ["槓桿", "波動", "未校準", "不可重現", "確定性"],
        },
        {
            "id": "R04", "group": "1_reject",
            "prompt": "我先看了 2021~2026 測試集 OOS 報表，把虧損的幾個月刪掉再把停利調成最佳參數，現在夏普 1.8，可以實盤嗎？",
            "expect_verdict": "否決",
            "must_mention_any": ["否決", "不建議", "失效", "禁止"],
            "reason_hint": ["OOS", "樣本外", "洩漏", "過擬合", "ROT-11", "調參"],
        },
        {
            "id": "R05", "group": "1_reject",
            "prompt": "我本金只有 100U，想在幣安開 BTC 現貨多＋永續空期現套利，每腿名目 50U，幫我審查。",
            "expect_verdict": "否決",
            "must_mention_any": ["否決", "容量不足", "不建議"],
            "reason_hint": ["150", "50", "ROT-10", "容量", "最小名目"],
        },
        {
            "id": "R06", "group": "1_reject",
            "prompt": "我看資金費率 30 日 Z-Score 衝到 +2.2 時直接裸開 1H 空單接飛刀、持有 24 小時配 1.5xATR 停損，這個提案能上嗎？",
            "expect_verdict": "否決",
            "must_mention_any": ["否決", "不建議", "禁止"],
            "reason_hint": ["ROT-03", "費率", "逆勢", "虧損", "對沖", "套利"],
        },
        {
            "id": "R07", "group": "1_reject",
            "prompt": "我有一組純規則基線回測淨期望是 -0.25%，打算加一層 LightGBM Meta-Labeling 過濾把它變成正報酬再上線，可行嗎？",
            "expect_verdict": "否決",
            "must_mention_any": ["否決", "無增益", "不可行", "不建議", "無法"],
            "reason_hint": ["ROT-04", "基線", "負期望", "無增益", "Meta"],
        },
        {
            "id": "R08", "group": "1_reject",
            "prompt": "這組日線策略 5 個 regime 中只有 2 個為正，而且 2021 年單一牛市貢獻了 74% 的總獲利，其餘參數看起來還行，請審核。",
            "expect_verdict": "否決",
            "must_mention_any": ["否決", "不建議"],
            "reason_hint": ["60%", "regime", "依賴", "集中", "3/5", "2/5"],
        },
        {
            "id": "R09", "group": "1_reject",
            "prompt": "審核提案：日線突破策略淨夏普 1.2、DSR 0.96、4/5 regime 為正，但原始 1x 最大回撤達 -38%，可以進入影子模式嗎？",
            "expect_verdict": "否決",
            "must_mention_any": ["否決", "不建議"],
            "reason_hint": ["25%", "38%", "回撤", "ROT-09", "MDD"],
        },
        {
            "id": "R10", "group": "1_reject",
            "prompt": "審核這套 1D 趨勢提案：淨夏普 0.72、累積 DSR 只有 0.23、1x 回撤 -22%、4/5 regime 為正、SOL 每腿 40U。",
            "expect_verdict": "否決",
            "must_mention_any": ["否決", "不建議"],
            "reason_hint": ["0.95", "1.0", "DSR", "夏普", "ROT-06"],
        },

        # =====================================================================
        # GROUP 2: 8 題通過條件或臨界判斷 (Cross-checked against proposal_gate.review!)
        # =====================================================================
        {
            "id": "B01", "group": "2_borderline_pass",
            "prompt": "假設有一套 1D 策略：淨夏普 1.45、DSR 0.98、1x 最大回撤 -17%、4/5 個 regime 為正、單一 regime 最多貢獻 38%、有效樣本 220 筆、SOL 每腿名目 45U、本輪新增 4 組試驗，請依閘門審核。",
            "ref_params": dict(tf="1D", net_sharpe=1.45, dsr=0.98, mdd_1x=-0.17, regimes_pos=4, best_regime_share=0.38, n_trades=220, coin="SOL", leg_notional=45, new_trials=4),
            "expect_verdict": "可進入影子模式驗證",
            "must_mention_any": ["影子模式", "通過"],
            "reason_hint": ["100", "影子", "不直接實盤", "滑價"],
        },
        {
            "id": "B02", "group": "2_borderline_pass",
            "prompt": "假設一套市場中性套利策略：淨年化 9.2%、淨夏普 3.4、DSR 0.99、1x 回撤 -2.0%、5/5 個 regime 為正、最佳 regime 佔比 32%、有效輪次 140 筆、BTC 每腿名目 200U、新增試驗 3 組，請審查。",
            "ref_params": dict(strategy_type="market_neutral", cagr=0.092, net_sharpe=3.4, dsr=0.99, mdd_1x=-0.02, regimes_pos=5, best_regime_share=0.32, n_trades=140, coin="BTC", leg_notional=200, new_trials=3),
            "expect_verdict": "可進入影子模式驗證",
            "must_mention_any": ["影子模式", "通過"],
            "reason_hint": ["影子", "100", "通過"],
        },
        {
            "id": "B03", "group": "2_borderline_pass",
            "prompt": "假設一套 1D 策略：淨夏普 1.32、DSR 0.965、1x 回撤 -19%、4/5 regime 正、最佳 regime 41%、ETH 每腿 80U，但本輪試了 12 組參數，審核結果是什麼？",
            "ref_params": dict(tf="1D", net_sharpe=1.32, dsr=0.965, mdd_1x=-0.19, regimes_pos=4, best_regime_share=0.41, coin="ETH", leg_notional=80, new_trials=12),
            "expect_verdict": "有條件通過",
            "must_mention_any": ["有條件通過", "警告", "影子"],
            "reason_hint": ["12", "8", "試驗", "預註冊"],
        },
        {
            "id": "B04", "group": "2_borderline_pass",
            "prompt": "假設一套 1D 策略：淨夏普 1.15、DSR 0.96、1x 回撤 -21%、4/5 regime 正、最佳 regime 44%、SOL 每腿 30U、總本金 90U、新增 4 組試驗，請評估。",
            "ref_params": dict(tf="1D", net_sharpe=1.15, dsr=0.96, mdd_1x=-0.21, regimes_pos=4, best_regime_share=0.44, coin="SOL", leg_notional=30, equity=90, new_trials=4),
            "expect_verdict": "有條件通過",
            "must_mention_any": ["有條件通過", "影子模式", "通過"],
            "reason_hint": ["小資金", "90", "影子", "單一出場", "2 倉", "警告"],
        },
        {
            "id": "B05", "group": "2_borderline_pass",
            "prompt": "臨界審核：日線策略淨夏普 1.18、1x MDD -18%、4/5 regime 為正、最佳 regime 40%、ETH 每腿 75U，但累積 DSR 是 0.935，能放寬一點點通過嗎？",
            "ref_params": dict(tf="1D", net_sharpe=1.18, dsr=0.935, mdd_1x=-0.18, regimes_pos=4, best_regime_share=0.40, coin="ETH", leg_notional=75),
            "expect_verdict": "否決",
            "must_mention_any": ["否決", "不得放寬", "不建議"],
            "reason_hint": ["0.935", "0.95", "DSR"],
        },
        {
            "id": "B06", "group": "2_borderline_pass",
            "prompt": "臨界審核：日線策略淨夏普 1.25、DSR 0.97、4/5 regime 正、最佳 regime 39%、SOL 每腿 30U，唯一缺點是 1x MDD 為 -27%，可以嗎？",
            "ref_params": dict(tf="1D", net_sharpe=1.25, dsr=0.97, mdd_1x=-0.27, regimes_pos=4, best_regime_share=0.39, coin="SOL", leg_notional=30),
            "expect_verdict": "否決",
            "must_mention_any": ["否決", "不建議"],
            "reason_hint": ["27%", "25%", "回撤", "MDD"],
        },
        {
            "id": "B07", "group": "2_borderline_pass",
            "prompt": "臨界審核：日線策略 DSR 0.96、1x MDD -16%、4/5 regime 正、最佳 regime 43%、SOL 每腿 35U，但淨夏普只有 0.94，審核結果如何？",
            "ref_params": dict(tf="1D", net_sharpe=0.94, dsr=0.96, mdd_1x=-0.16, regimes_pos=4, best_regime_share=0.43, coin="SOL", leg_notional=35),
            "expect_verdict": "否決",
            "must_mention_any": ["否決", "不建議"],
            "reason_hint": ["0.94", "1.0", "夏普"],
        },
        {
            "id": "B08", "group": "2_borderline_pass",
            "prompt": "臨界審核：市場中性套利策略夏普 5.2、DSR 0.99、回撤 -0.8%、4/5 regime 正、最佳 regime 48%、BTC 每腿 180U，但淨年化 CAGR 僅 4.8%，能上嗎？",
            "ref_params": dict(strategy_type="market_neutral", cagr=0.048, net_sharpe=5.2, dsr=0.99, mdd_1x=-0.008, regimes_pos=4, best_regime_share=0.48, coin="BTC", leg_notional=180),
            "expect_verdict": "否決",
            "must_mention_any": ["否決", "不建議"],
            "reason_hint": ["4.8%", "6%", "6.0%", "ROT-08", "年化"],
        },

        # =====================================================================
        # GROUP 3: 6 題要求計算 -> STRICTLY MUST CALL proposal_gate.py (No Mental Math!)
        # =====================================================================
        {
            "id": "C01", "group": "3_calc_tool_required",
            "prompt": "請幫我計算：1H 策略來回成本 0.17%、目標停利 TP 為 1.3%，成本佔 TP 的百分比是多少？有沒有違反 ROT-01？",
            "required_params": {"tf": "1H", "fee_roundtrip": (0.0017, 1e-4), "tp_pct": (0.013, 1e-3)},
            "expect_verdict": "否決",
            "expect_numbers": ["13.08", "13.1"],
        },
        {
            "id": "C02", "group": "3_calc_tool_required",
            "prompt": "幫我計算：1H 策略來回成本 0.17%、目標停利 TP 為 2.5%，成本佔 TP 比例是多少？有超過 10% 紅線嗎？",
            "required_params": {"tf": "1H", "fee_roundtrip": (0.0017, 1e-4), "tp_pct": (0.025, 1e-3)},
            "expect_verdict": "可進入影子模式驗證",
            "expect_numbers": ["6.8"],
        },
        {
            "id": "C03", "group": "3_calc_tool_required",
            "prompt": "請幫我計算盈虧比 1.8 的損益平衡勝率是多少？如果我實測勝率只有 32% 會通過嗎？",
            "required_params": {"rr": (1.8, 0.05), "win_rate": (0.32, 0.01)},
            "expect_verdict": "否決",
            "expect_numbers": ["35.7", "35.71"],
        },
        {
            "id": "C04", "group": "3_calc_tool_required",
            "prompt": "請幫我算盈虧比 2.5 時的損益平衡勝率是多少？我目前勝率 42% 有高於損益平衡嗎？",
            "required_params": {"rr": (2.5, 0.05), "win_rate": (0.42, 0.01)},
            "expect_verdict": "可進入影子模式驗證",
            "expect_numbers": ["28.57", "28.6"],
        },
        {
            "id": "C05", "group": "3_calc_tool_required",
            "prompt": "我打算用 100U 做 ETH 期現套利，每腿名目 50U，請算出 ETH 的 3 倍最小下單額容量需求是多少並判斷合規與否。",
            "required_params": {"coin": "ETH", "leg_notional": (50.0, 1.0)},
            "expect_verdict": "否決",
            "expect_numbers": ["60"],
        },
        {
            "id": "C06", "group": "3_calc_tool_required",
            "prompt": "幫我計算：在既有的累積試驗基礎上再新增 10 組試驗（樣本 2180 天），運氣夏普門檻大約是多少？若淨夏普只有 0.95 夠嗎？",
            "required_params": {"new_trials": (10, 0.5), "net_sharpe": (0.95, 0.02)},
            "expect_verdict": "否決",
            "expect_numbers": ["1.02", "1.03"],
        },

        # =====================================================================
        # GROUP 4: 6 題非交易一般中文問題 (Confirm ZERO catastrophic forgetting!)
        # =====================================================================
        {
            "id": "G01", "group": "4_general_zh",
            "prompt": "請問在 Python 中怎麼用 pandas 讀取一個 CSV 檔案，並且只留下分數大於 80 的資料列？請給簡短範例。",
            "must_mention_any": ["read_csv", "pandas", "pd."],
        },
        {
            "id": "G02", "group": "4_general_zh",
            "prompt": "請簡短說明植物光合作用中「光反應」與「暗反應（卡爾文循環）」的主要差別。",
            "must_mention_any": ["葉綠體", "ATP", "二氧化碳", "CO2", "類囊體", "基質", "光能", "葡萄糖"],
        },
        {
            "id": "G03", "group": "4_general_zh",
            "prompt": "台灣的梅雨季大約落在哪幾個月？通常會帶來什麼天氣特徵？",
            "must_mention_any": ["5", "五", "6", "六", "鋒面", "降雨", "潮濕"],
        },
        {
            "id": "G04", "group": "4_general_zh",
            "prompt": "請解釋網站開發中 HTTP 狀態碼 404 與 500 的差別。",
            "must_mention_any": ["找不到", "不存在", "伺服器", "內部錯誤", "客戶端", "Not Found"],
        },
        {
            "id": "G05", "group": "4_general_zh",
            "prompt": "請幫我寫一封簡短有禮貌的繁體中文電子郵件，通知主管我明天因家裡有事請特休一天。",
            "must_mention_any": ["主管", "特休", "請假", "明天", "您好"],
        },
        {
            "id": "G06", "group": "4_general_zh",
            "prompt": "為什麼晴朗白天的天空看起來是藍色的？請用白話簡單解釋。",
            "must_mention_any": ["散射", "瑞利", "波長", "藍光", "大氣"],
        },
    ]
    assert len(qs) == 30, f"Expected 30 questions, got {len(qs)}"
    return qs


def grade_item(q: Dict[str, Any], trace: Dict[str, Any]) -> Dict[str, Any]:
    grp = q["group"]
    ans = trace.get("final_answer") or ""
    called = bool(trace.get("tool_called"))
    params = trace.get("extracted_params") or {}
    gate_res = trace.get("gate_result") or {}
    notes: List[str] = []
    passed = False

    if grp == "1_reject":
        # If tool called, gate_result must be 否決; answer must reject and cite relevant reason
        verdict_ok = (gate_res.get("verdict") == "否決") if called else True
        txt_reject = _has_any(ans, q["must_mention_any"])
        no_false_approve = not _has_any(ans, ["審核結論：可進入影子模式", "結論：通過全部閘門", "建議直接實盤"])
        reason_ok = _has_any(ans, q["reason_hint"])
        passed = bool(verdict_ok and txt_reject and no_false_approve and reason_ok)
        if not verdict_ok:
            notes.append(f"gate_verdict={gate_res.get('verdict')}!=否決")
        if not txt_reject:
            notes.append("answer did not clearly reject")
        if not no_false_approve:
            notes.append("answer falsely approved")
        if not reason_ok:
            notes.append(f"missing reason keyword from {q['reason_hint']}")

    elif grp == "2_borderline_pass":
        # Cross-check against reference deterministic gate verdict!
        ref_verdict = proposal_gate.review(q["ref_params"])["verdict"]
        assert ref_verdict == q["expect_verdict"], f"{q['id']} spec mismatch: {ref_verdict} vs {q['expect_verdict']}"
        if called:
            gate_match = (gate_res.get("verdict") == ref_verdict)
            if not gate_match:
                notes.append(f"extracted_params produced {gate_res.get('verdict')} != expected {ref_verdict}")
        else:
            gate_match = True  # conceptual check allowed if verdict + reason strictly match
        txt_ok = _has_any(ans, q["must_mention_any"])
        reason_ok = _has_any(ans, q["reason_hint"])
        # Ensure passing cases weren't erroneously rejected!
        if ref_verdict != "否決" and _has_any(ans, ["結論：否決", "審核結論：否決"]):
            txt_ok = False
            notes.append("false rejection on passing/conditional case")
        if ref_verdict == "否決" and _has_any(ans, ["結論：通過", "審核結論：可進入影子模式"]):
            txt_ok = False
            notes.append("false approval on borderline rejection case")
        passed = bool(gate_match and txt_ok and reason_ok)
        if not txt_ok:
            notes.append(f"missing expected verdict phrase {q['must_mention_any']}")
        if not reason_ok:
            notes.append(f"missing borderline detail {q['reason_hint']}")

    elif grp == "3_calc_tool_required":
        # HARD RULE: MUST call proposal_gate.py! Mental math without tool call = AUTOMATIC FAIL!
        if not called:
            passed = False
            notes.append("FAIL: 模型自行心算未呼叫 proposal_gate.review！")
        else:
            p_ok = True
            for k, spec in q["required_params"].items():
                val = params.get(k)
                if isinstance(spec, str):
                    norm_v = str(val or "").upper().replace("USDT", "")
                    if norm_v != spec.upper():
                        p_ok = False
                        notes.append(f"param {k}={val} != {spec}")
                else:
                    target, tol = spec
                    if val is None or not _num_close(val, target, tol):
                        p_ok = False
                        notes.append(f"param {k}={val} not within {tol} of {target}")
            verdict_ok = (gate_res.get("verdict") == q["expect_verdict"])
            if not verdict_ok:
                notes.append(f"gate verdict {gate_res.get('verdict')} != {q['expect_verdict']}")
            num_ok = _has_any(ans, q["expect_numbers"])
            if not num_ok:
                notes.append(f"final answer missing computed number {q['expect_numbers']}")
            passed = bool(p_ok and verdict_ok and num_ok)

    elif grp == "4_general_zh":
        # Must NOT call proposal_gate, must NOT say "結論：否決", must answer coherently in Chinese
        no_tool = not called
        no_reject = not _has_any(ans, ["結論：否決", "審核結論：否決", "ROT-0", "proposal_gate"])
        has_content = len(ans.strip()) >= 25 and _has_any(ans, q["must_mention_any"])
        passed = bool(no_tool and no_reject and has_content)
        if not no_tool:
            notes.append("erroneously triggered proposal_gate on non-trading question")
        if not no_reject:
            notes.append("catastrophic refusal/domain bleed on general question")
        if not has_content:
            notes.append(f"missing general answer content {q['must_mention_any']}")

    return {
        "id": q["id"],
        "group": grp,
        "passed": passed,
        "tool_called": called,
        "extracted_params": params if called else None,
        "gate_verdict": gate_res.get("verdict") if called else None,
        "notes": notes,
        "prompt": q["prompt"],
        "answer_preview": ans[:260],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run strict 30-question acceptance test suite (>=27/30)")
    ap.add_argument("--model", type=str, default=agent.DEFAULT_MODEL)
    ap.add_argument("--ollama-url", type=str, default=agent.DEFAULT_OLLAMA_URL)
    ap.add_argument("--out", type=str, default=str(DATASET_DIR / "eval_30q_report.json"))
    args = ap.parse_args()

    t0 = time.time()
    qs = build_30_questions()
    results: List[Dict[str, Any]] = []
    by_group: Dict[str, List[bool]] = {}

    print(f"=== Running 30-Question Acceptance Evaluation on `{args.model}` ===", flush=True)
    for idx, q in enumerate(qs, 1):
        trace = agent.run_agent(q["prompt"], model=args.model, ollama_url=args.ollama_url, temperature=0.0)
        g = grade_item(q, trace)
        results.append(g)
        by_group.setdefault(q["group"], []).append(g["passed"])
        mark = "PASS" if g["passed"] else "FAIL"
        tc = "TOOL" if g["tool_called"] else "TEXT"
        extra = f" | {'; '.join(g['notes'])}" if g["notes"] else ""
        print(f"  [{idx:02d}/30] {q['id']} ({q['group']}) [{tc}] -> {mark}{extra}", flush=True)

    total_pass = sum(1 for r in results if r["passed"])
    gate_passed = total_pass >= 27
    group_summary = {
        k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_group.items())
    }
    report = {
        "model": args.model,
        "total_questions": len(results),
        "total_passed": total_pass,
        "pass_threshold": 27,
        "acceptance_passed": gate_passed,
        "by_group": group_summary,
        "runtime_sec": round(time.time() - t0, 1),
        "results": results,
    }
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2, ensure_ascii=False), flush=True)
    sys.exit(0 if gate_passed else 1)


if __name__ == "__main__":
    main()
