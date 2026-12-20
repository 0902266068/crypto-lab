"""Canonical deterministic proposal gate entrypoint (`proposal_gate.py`).

Delegates all math and empirical red-line rules to `proposal_reviewer.py` so both names
share a single source of truth (`proposal_gate.review()`, `proposal_gate.luck_sharpe()`).
"""
from __future__ import annotations

import json
from typing import Any, Dict

from neg_results_dataset.proposal_reviewer import (
    MIN_NOTIONAL,
    N_TRIALS_CUM,
    audit_catalog,
    luck_sharpe,
    main,
    refresh_min_notional,
    review,
)

TOOL_NAME = "proposal_gate.review"

TOOL_SCHEMA_DESC = (
    "呼叫確定性審核器 `proposal_gate.review(params)` 進行所有數值計算與閘門判定。"
    "支援欄位：tf, fee_roundtrip, tp_pct, win_rate, rr, net_sharpe, dsr, mdd_1x, "
    "regimes_pos, best_regime_share, equity, coin, leg_notional, new_trials, "
    "uses_oos_tuning, llm_sets_leverage, strategy_type, cagr, T_days, n_trades, "
    "boot_ci95_lo, annual_turnover_drag, uses_funding_contrarian_naked, "
    "uses_ml_filter, baseline_net_exp。"
)


def review_json(raw_json: str) -> Dict[str, Any]:
    data = json.loads(raw_json)
    if not isinstance(data, dict):
        raise ValueError("Proposal payload must be a JSON object")
    return review(data)


__all__ = [
    "MIN_NOTIONAL",
    "N_TRIALS_CUM",
    "TOOL_NAME",
    "TOOL_SCHEMA_DESC",
    "audit_catalog",
    "luck_sharpe",
    "refresh_min_notional",
    "review",
    "review_json",
]

if __name__ == "__main__":
    main()
