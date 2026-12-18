from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riskbridge.models.metrics import (
    bootstrap_auc,
    cumulative_gains,
    evaluate_scores,
    expected_calibration_error,
    ks_statistic,
    psi,
)


def test_perfect_ranking_metrics() -> None:
    target = np.array([0, 0, 1, 1])
    score = np.array([0.1, 0.2, 0.8, 0.9])
    metrics = evaluate_scores(target, score)
    assert metrics["auc"] == pytest.approx(1.0)
    assert metrics["ks"] == pytest.approx(1.0)
    assert metrics["gini"] == pytest.approx(1.0)
    assert metrics["n"] == 4
    assert metrics["defaults"] == 2


def test_ks_statistic_separation() -> None:
    target = np.array([0, 0, 0, 1, 1, 1])
    score = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert ks_statistic(target, score) == pytest.approx(1.0)


def test_tied_scores_do_not_gain_separation_from_file_order() -> None:
    scores = np.full(4, 0.5)
    share = np.array([0.0, 0.25, 0.5, 1.0])
    for target in (np.array([0, 0, 1, 1]), np.array([1, 0, 1, 0])):
        assert ks_statistic(target, scores) == 0
        np.testing.assert_allclose(cumulative_gains(target, scores, share), share)


def test_ece_zero_for_constant_calibrated_score() -> None:
    target = np.array([0] * 50 + [1] * 50)
    score = np.full(100, 0.5)
    assert expected_calibration_error(target, score) == pytest.approx(0.0, abs=1e-12)


def test_psi_identical_is_zero() -> None:
    values = pd.Series(np.linspace(0, 1, 500))
    assert psi(values, values) == pytest.approx(0.0, abs=1e-12)


def test_psi_detects_shift() -> None:
    rng = np.random.default_rng(3)
    expected = pd.Series(rng.normal(0, 1, 2000))
    actual = pd.Series(rng.normal(4, 1, 2000))
    assert psi(expected, actual) > 0.25


def test_psi_categorical_shift() -> None:
    expected = pd.Series(["a"] * 900 + ["b"] * 100)
    actual = pd.Series(["a"] * 100 + ["b"] * 900)
    assert psi(expected, actual) > 0.25


def test_bootstrap_interval_contains_auc() -> None:
    rng = np.random.default_rng(42)
    target = rng.binomial(1, 0.2, 1000)
    score = np.clip(0.2 + 0.5 * target + rng.normal(0, 0.2, 1000), 0, 1)
    low, high = bootstrap_auc(target, score, n_boot=50, seed=42)
    assert 0 <= low <= high <= 1
    assert low <= evaluate_scores(target, score)["auc"] <= high
