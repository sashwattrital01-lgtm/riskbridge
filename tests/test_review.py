from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from riskbridge.config import DecisionConfig
from riskbridge.decision.review import (
    APPROVE,
    DECLINE,
    REVIEW,
    ReviewBand,
    case_list,
    replay,
    scenario_note,
    segment_impact,
)

REPORTS = Path(__file__).resolve().parents[1] / "reports"


@pytest.fixture
def loans() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": [0, 1, 0, 1, 1],
            "gross_approval": [10_000, 15_000, 20_000, 25_000, 30_000],
            "term_months": 60,
            "initial_rate": 9.0,
            "guarantee_ratio": 0.5,
            "term_band": ["A", "A", "B", "B", "C"],
            "loan_id": ["RB-1", "RB-2", "RB-3", "RB-4", "RB-5"],
            "business_age": "Startup",
            "approval_year": 2015,
            "region": "West",
            "sector": "Retail",
            "pd_gbm": [0.01, 0.02, 0.02, 0.03, 0.04],
            "approved": 1,
        },
        index=[40, 12, 37, 18, 1],
    )


def test_both_cutoffs_are_inclusive_and_routes_ignore_outcomes(loans):
    validation = np.array([0, 0.01, 0.02, 0.03, 0.1])
    band = ReviewBand.from_validation(validation, (25, 75))
    assert band.approve_through == 0.01
    assert band.review_through == 0.03
    scores = loans.pd_gbm.to_numpy()
    result = replay(loans, scores, band, DecisionConfig(), 9)
    assert list(result.routes) == [APPROVE, REVIEW, REVIEW, REVIEW, DECLINE]
    assert result.review_exposure == 60_000
    assert result.approved["approved_amount"] == 10_000
    assert result.approved["el_total"] == pytest.approx(70)
    assert result.net_profit == pytest.approx(result.approved["profit_total"] - 27)
    flipped = replay(loans.assign(target=1 - loans.target), scores, band, DecisionConfig(), 9)
    np.testing.assert_array_equal(result.routes, flipped.routes)
    assert result.net_profit == flipped.net_profit
    assert result.approved["bad_rate"] != flipped.approved["bad_rate"]


def test_collapsed_band_and_no_auto_approvals(loans):
    band = ReviewBand.from_validation(np.full(10, 0.0))
    result = replay(loans, loans.pd_gbm, band, DecisionConfig())
    assert result.approved["n_approved"] == result.review_count == 0
    assert result.decline_count == len(loans)
    assert case_list(loans, "pd_gbm", result, REVIEW).empty
    assert segment_impact(loans, result.routes, "term_band").bad_rate.isna().all()
    note = scenario_note(
        result,
        "Demo",
        DecisionConfig(),
        {
            "source": "Fixture",
            "generated_at": "test",
            "validation_fy": [2014, 2014],
            "test_fy": [2015, 2016],
        },
    )
    assert "charge-off rate of N/A" in note


def test_segments_and_case_export_use_the_same_routes(loans):
    band = ReviewBand.from_validation(np.array([0, 0.01, 0.02, 0.03, 0.1]), (25, 75))
    result = replay(loans, loans.pd_gbm, band, DecisionConfig())
    by_term = segment_impact(loans, result.routes, "term_band").set_index("group")
    assert by_term.loc["A", "approval_rate"] == 0.5
    assert by_term.loc["A", "bad_rate"] == 0.0
    assert by_term.loc["B", "review_rate"] == 1.0
    assert np.isnan(by_term.loc["C", "bad_rate"])
    np.testing.assert_allclose(
        by_term[["approval_rate", "review_rate", "decline_rate"]].sum(axis=1), 1
    )
    cases = case_list(loans, "pd_gbm", result, REVIEW, term="B", query=" rb- ")
    assert list(cases.loan_id) == ["RB-3", "RB-4"]
    assert set(cases.route) == {REVIEW}
    assert not {"target", "approved", "pd_champion", "expected_profit"}.intersection(cases)
    assert case_list(loans, "pd_gbm", result, REVIEW, query=".*").empty


@pytest.mark.parametrize("targets", [(0, 75), (76, 75), (70, 101)])
def test_bad_percentiles_are_rejected(targets):
    with pytest.raises(ValueError):
        ReviewBand.from_validation(np.array([0.2]), targets)


@pytest.mark.parametrize("scores", [[], [np.nan], [np.inf], [-0.001], [1.001]])
def test_bad_probabilities_never_fall_through_to_a_decline(scores):
    band = ReviewBand.from_validation(np.array([0.1]))
    with pytest.raises(ValueError):
        band.route(np.array(scores))


def test_bad_review_cost_or_alignment(loans):
    band = ReviewBand.from_validation(np.array([0.1]))
    with pytest.raises(ValueError, match="cost"):
        replay(loans, loans.pd_gbm, band, DecisionConfig(), -1)
    with pytest.raises(ValueError, match="one score"):
        replay(loans, np.array([0.1]), band, DecisionConfig())


@pytest.mark.parametrize(
    "model,column",
    [
        ("Gradient boosting", "pd_gbm"),
        ("Scorecard (WOE logistic)", "pd_scorecard"),
    ],
)
def test_committed_replay_matches_policy_and_review_reports(model, column):
    validation = pd.read_parquet(REPORTS / "validation_scores.parquet")
    test = pd.read_parquet(REPORTS / "test_predictions.parquet")
    metadata = json.loads((REPORTS / "run_metadata.json").read_text(encoding="utf-8"))
    policies = pd.read_csv(REPORTS / "policy_metrics.csv", converters={"threshold": float})
    review = (
        pd.read_csv(
            REPORTS / "review_metrics.csv",
            converters={"approve_through_pd": float, "review_through_pd": float},
        )
        .set_index("model")
        .loc[model]
    )
    base = policies.set_index(["model", "policy"]).loc[(model, metadata["primary_policy"])]
    costs = DecisionConfig(**metadata["config"]["decision"])
    band = ReviewBand.from_validation(validation[column])
    assert band.approve_through == base.threshold == review.approve_through_pd
    assert band.review_through == review.review_through_pd
    result = replay(test, test[column], band, costs)
    for key, value in result.approved.items():
        assert value == pytest.approx(base["test_" + key])
    assert result.review_count == review.pending
    assert result.review_exposure == review.pending_amount
    assert result.decline_count == review.declined
    assert result.approved["n_approved"] == review.auto_approved
    assert len(test) == review.auto_approved + review.pending + review.declined
    if model == metadata["champion"]:
        np.testing.assert_array_equal(result.routes == APPROVE, test.approved)
    for row in policies[policies.model == model].itertuples():
        mask = test[column] <= row.threshold
        assert mask.sum() == row.test_n_approved
        assert test.loc[mask, "target"].mean() == pytest.approx(row.test_bad_rate)
        assert (validation[column] <= row.threshold).mean() == pytest.approx(
            row.validation_approval_rate
        )
