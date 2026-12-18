from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riskbridge.config import DecisionConfig
from riskbridge.decision.economics import (
    apply_threshold,
    disparate_impact,
    expected_loss,
    expected_profit,
    frontier,
    policy_report,
    threshold_for_approval_rate,
    threshold_for_bad_rate,
    threshold_for_el_budget,
    threshold_for_profit,
    threshold_for_realized_bad_rate,
)


@pytest.fixture
def decision() -> DecisionConfig:
    return DecisionConfig(
        lgd=0.70,
        funding_rate=0.04,
        servicing_rate=0.01,
        origination_fee=0.01,
        fixed_cost=500.0,
        avg_balance_fraction=0.55,
    )


def test_expected_loss_and_guarantee() -> None:
    assert expected_loss(0.1, 1000.0, 0.5) == pytest.approx(50.0)
    assert expected_loss(0.1, 1000.0, 0.5, 0.8) == pytest.approx(10.0)
    assert expected_loss(np.array([0.1, 0.2]), np.array([1000.0, 2000.0]), 0.5).sum() == pytest.approx(250.0)


def test_expected_profit_matches_hand_calculation(decision: DecisionConfig) -> None:
    performing = expected_profit(0.0, 100_000.0, 12.0, 10.0, 0.5, decision)
    assert performing == pytest.approx(3_250.0)
    risky = expected_profit(0.1, 100_000.0, 12.0, 10.0, 0.5, decision)
    assert risky == pytest.approx(-4_075.0)
    lender = expected_profit(0.1, 100_000.0, 12.0, 10.0, 0.5, decision, lender_view=True)
    assert lender == pytest.approx(-575.0)


def test_threshold_for_approval_rate_targets_share() -> None:
    scores = np.arange(100, dtype=float) / 100.0
    threshold = threshold_for_approval_rate(scores, 0.70)
    assert threshold == pytest.approx(np.quantile(scores, 0.70))
    approved = apply_threshold(scores, threshold)
    assert 0.69 <= approved.mean() <= 0.72


def test_threshold_for_realized_bad_rate() -> None:
    scores = np.arange(100, dtype=float) / 100.0
    target = np.array([0] * 40 + [1] * 60)
    threshold = threshold_for_realized_bad_rate(target, scores, 0.05)
    approved = scores <= threshold
    assert target[approved].mean() <= 0.05
    assert approved.sum() >= 40


def test_limits_and_profit_use_only_complete_score_groups(decision: DecisionConfig) -> None:
    scores = np.array([0.0, 0.1, 0.1])
    amount = np.full(3, 100_000.0)
    for order in (np.array([0, 1, 2]), np.array([0, 2, 1])):
        # Taking the first of the two tied loans could appear feasible or profitable.
        y = np.array([0, 0, 1])[order]
        rate = np.array([10.0, 20.0, 0.0])[order]
        assert threshold_for_realized_bad_rate(y, scores, 0.20) == 0.0
        assert threshold_for_profit(scores, amount, np.full(3, 12), rate, np.zeros(3), decision) == 0.0
    assert threshold_for_bad_rate(scores, 0.055) == 0.0
    assert threshold_for_el_budget(scores, amount, 0.7, 0.04) == 0.0


def test_no_feasible_cutoff_excludes_zero_pd_too(decision: DecisionConfig) -> None:
    scores = np.array([0.0, 0.0])
    amounts = np.ones(2)
    for threshold in (
        threshold_for_realized_bad_rate(np.ones(2), scores, 0.05),
        threshold_for_approval_rate(scores, 0),
        threshold_for_profit(scores, amounts, amounts, amounts, scores, decision),
    ):
        assert not apply_threshold(scores, threshold).any()


def test_threshold_for_el_budget() -> None:
    scores = np.linspace(0.001, 0.5, 100)
    amount = np.full(100, 1000.0)
    threshold = threshold_for_el_budget(scores, amount, 0.70, 0.05)
    approved = scores <= threshold
    el_rate = (scores[approved] * 0.70 * amount[approved]).sum() / amount[approved].sum()
    assert el_rate <= 0.05
    assert approved.sum() > 0


def test_threshold_for_profit_excludes_negative_marginal_loans(decision: DecisionConfig) -> None:
    scores = np.array([0.01] * 50 + [0.50] * 50)
    amount = np.full(100, 100_000.0)
    term = np.full(100, 12.0)
    rate = np.full(100, 10.0)
    guarantee = np.full(100, 0.5)
    threshold = threshold_for_profit(scores, amount, term, rate, guarantee, decision)
    approved = scores <= threshold
    total = expected_profit(scores[approved], amount[approved], term[approved], rate[approved], guarantee[approved], decision)
    assert approved.sum() == 50
    assert total.sum() > 0


def test_policy_report_math(decision: DecisionConfig) -> None:
    frame = pd.DataFrame(
        {
            "target": [0, 1],
            "gross_approval": [100_000.0, 100_000.0],
            "term_months": [12.0, 12.0],
            "initial_rate": [10.0, 10.0],
            "guarantee_ratio": [0.5, 0.5],
        }
    )
    report = policy_report(frame, np.array([0.01, 0.50]), np.array([True, False]), decision)
    assert report["n_approved"] == 1
    assert report["approval_rate"] == pytest.approx(0.5)
    assert report["bad_rate"] == pytest.approx(0.0)
    assert report["profit_per_loan"] > 0
    assert report["el_rate"] == pytest.approx(0.01 * 0.70)


def test_frontier_is_bounded(decision: DecisionConfig) -> None:
    rng = np.random.default_rng(12)
    n = 500
    frame = pd.DataFrame(
        {
            "target": rng.binomial(1, 0.1, n),
            "gross_approval": rng.uniform(20_000, 500_000, n),
            "term_months": rng.choice([24, 60, 120], n),
            "initial_rate": rng.uniform(5, 10, n),
            "guarantee_ratio": rng.uniform(0.4, 0.9, n),
        }
    )
    validation = np.linspace(0.01, 0.2, 80)
    table = frontier(
        frame, rng.uniform(0.001, 0.4, n), decision, validation_pd=validation, points=10
    )
    assert len(table) == 10
    np.testing.assert_allclose(table["threshold"], np.quantile(validation, np.linspace(0.01, 0.99, 10)))
    assert table["approval_rate"].between(0, 1).all()
    assert table["el_rate"].ge(0).all()


def test_disparate_impact_ratio() -> None:
    segments = pd.DataFrame(
        [
            {"segment": "term", "group": "short", "n": 500, "approval_rate": 0.50},
            {"segment": "term", "group": "long", "n": 500, "approval_rate": 0.80},
        ]
    )
    result = disparate_impact(segments, min_n=200)
    assert len(result) == 1
    assert result.iloc[0]["min_group"] == "short"
    assert result.iloc[0]["max_group"] == "long"
    assert result.iloc[0]["disparate_impact_ratio"] == pytest.approx(0.625)
