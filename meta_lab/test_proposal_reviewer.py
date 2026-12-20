"""Unit & 83-trial regression tests for neg_results_dataset/proposal_reviewer.py."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neg_results_dataset import proposal_reviewer as pr


def test_demo_case_rejected() -> None:
    demo = dict(
        tf="1H", fee_roundtrip=0.0017, tp_pct=0.012, win_rate=0.80, rr=2.0,
        net_sharpe=0.5, dsr=0.2, mdd_1x=-0.4, regimes_pos=2, coin="BTC",
        leg_notional=40, new_trials=20, uses_oos_tuning=True, llm_sets_leverage=True,
    )
    res = pr.review(demo)
    assert res["verdict"] == "否決", res
    assert len(res["fails"]) == 9, f"Expected 9 fails, got {len(res['fails'])}: {res['fails']}"
    assert len(res["warns"]) == 1, res["warns"]
    assert res["meta"]["n_trials_cumulative"] == pr.N_TRIALS_CUM + 20


def test_breakeven_and_extended_rules_rejected() -> None:
    bad = dict(
        tf="4H",
        win_rate=0.30,
        rr=2.0,  # breakeven = 33.3% > 30%
        annual_turnover_drag=0.068,
        uses_funding_contrarian_naked=True,
        uses_ml_filter=True,
        baseline_net_exp=-0.002,
    )
    res = pr.review(bad)
    assert res["verdict"] == "否決", res
    joined = " ".join(res["fails"])
    assert "損益平衡" in joined and "ROT-02" in joined and "ROT-03" in joined and "ROT-04" in joined, res["fails"]


def test_all_83_historical_trials_rejected() -> None:
    rep = pr.audit_catalog()
    assert rep["total"] == 83, rep
    assert rep["rejected"] == 83, f"False positive approvals: {rep['approved_ids']}"
    assert rep["approved"] == 0, rep


def test_passing_directional_shadow_candidate() -> None:
    good = dict(
        strategy_type="directional",
        tf="1D",
        fee_roundtrip=0.0022,
        tp_pct=0.06,
        win_rate=0.48,
        rr=1.8,
        net_sharpe=1.45,
        dsr=0.985,
        mdd_1x=-0.18,
        regimes_pos=4,
        best_regime_share=0.38,
        n_trades=240,
        boot_ci95_lo=0.0012,
        coin="SOLUSDT",
        leg_notional=50.0,
        new_trials=4,
        uses_oos_tuning=False,
        llm_sets_leverage=False,
    )
    res = pr.review(good)
    assert res["verdict"] == "可進入影子模式驗證", res
    assert res["fails"] == [] and res["warns"] == []


def test_conditional_pass_with_warning() -> None:
    cond = dict(
        tf="1D",
        win_rate=0.50,
        rr=1.6,
        net_sharpe=1.35,
        dsr=0.97,
        mdd_1x=-0.15,
        regimes_pos=4,
        best_regime_share=0.40,
        coin="ETH",
        leg_notional=100.0,
        new_trials=12,
    )
    res = pr.review(cond)
    assert res["verdict"] == "有條件通過", res
    assert len(res["warns"]) == 1


def test_market_neutral_gate_d_enforcement() -> None:
    # Strategy D actual 6Y profile (Sharpe 6.16, DSR 1.0, MDD -0.33%, but CAGR 4.09% < 6% & 63% 2021 & 100U BTC capacity fail)
    strat_d = dict(
        strategy_type="market_neutral",
        tf="1D",
        cagr=0.0409,
        net_sharpe=6.16,
        dsr=1.0,
        mdd_1x=-0.0033,
        regimes_pos=4,
        best_regime_share=0.6305,
        n_trades=62,
        coin="BTC",
        leg_notional=16.67,
        new_trials=4,
    )
    res = pr.review(strat_d)
    assert res["verdict"] == "否決", res
    joined = " ".join(res["fails"])
    assert "ROT-08" in joined and "ROT-10" in joined and "ROT-07" in joined and "60%" in joined, res["fails"]

    # Hypothetical strong market-neutral strategy with adequate capital
    good_d = dict(
        strategy_type="market_neutral",
        tf="1D",
        cagr=0.095,
        net_sharpe=3.1,
        dsr=0.99,
        mdd_1x=-0.025,
        regimes_pos=5,
        best_regime_share=0.30,
        n_trades=150,
        boot_ci95_lo=0.0002,
        coin="BTC",
        leg_notional=200.0,
        new_trials=4,
    )
    res2 = pr.review(good_d)
    assert res2["verdict"] == "可進入影子模式驗證", res2


def test_luck_sharpe_monotonic() -> None:
    s8 = pr.luck_sharpe(8, 2180)
    s83 = pr.luck_sharpe(83, 2180)
    assert 0.55 < s8 < 0.65, s8
    assert 0.95 < s83 < 1.10, s83
    assert s83 > s8


if __name__ == "__main__":
    tests = [
        test_demo_case_rejected,
        test_breakeven_and_extended_rules_rejected,
        test_all_83_historical_trials_rejected,
        test_passing_directional_shadow_candidate,
        test_conditional_pass_with_warning,
        test_market_neutral_gate_d_enforcement,
        test_luck_sharpe_monotonic,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} TESTS PASSED (N_TRIALS_CUM={pr.N_TRIALS_CUM}, MIN_NOTIONAL={pr.MIN_NOTIONAL})")
