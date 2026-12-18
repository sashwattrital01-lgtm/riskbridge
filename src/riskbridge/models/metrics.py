"""Credit-risk evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Kolmogorov-Smirnov separation between good and bad score distributions."""
    """Evaluate separation at attainable thresholds, including each entire tie."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(np.abs(tpr - fpr)))


def cumulative_gains(y_true: np.ndarray, y_score: np.ndarray, share: np.ndarray) -> np.ndarray:
    """Interpolate proportionally within a tied group instead of using file order."""
    groups = pd.DataFrame({"p": y_score, "y": y_true}).groupby("p")["y"]
    totals = groups.agg(["size", "sum"]).sort_index(ascending=False).cumsum()
    positions = np.r_[0, totals["size"].to_numpy() / len(y_true)]
    captured = np.r_[0, totals["sum"].to_numpy() / max(1, np.sum(y_true))]
    return np.interp(share, positions, captured)


def expected_calibration_error(y_true: np.ndarray, y_score: np.ndarray, bins: int = 10) -> float:
    frame = pd.DataFrame({"y": y_true, "p": y_score})
    frame["bucket"] = pd.qcut(frame["p"], q=bins, duplicates="drop")
    table = frame.groupby("bucket", observed=True).agg(
        n=("y", "size"), observed=("y", "mean"), predicted=("p", "mean")
    )
    return float((table["n"] / table["n"].sum() * (table["observed"] - table["predicted"]).abs()).sum())


def calibration_slope_intercept(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """Fit observed ~ a + b * logit(predicted); b=1 and a=0 mean perfect calibration."""
    from sklearn.linear_model import LogisticRegression

    clipped = np.clip(y_score, 1e-6, 1 - 1e-6)
    logit = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    model.fit(logit, y_true)
    return float(model.coef_[0][0]), float(model.intercept_[0])


def evaluate_scores(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    slope, intercept = calibration_slope_intercept(y_true, y_score)
    auc = float(roc_auc_score(y_true, y_score))
    return {
        "n": int(len(y_true)),
        "defaults": int(y_true.sum()),
        "auc": auc,
        "ks": ks_statistic(y_true, y_score),
        "gini": 2 * auc - 1,
        "brier": float(brier_score_loss(y_true, y_score)),
        "log_loss": float(log_loss(y_true, np.clip(y_score, 1e-6, 1 - 1e-6))),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "ece": expected_calibration_error(y_true, y_score),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "mean_pd": float(y_score.mean()),
        "observed_default_rate": float(y_true.mean()),
    }


def bootstrap_auc(
    y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 100, seed: int = 42
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    values = []
    for _ in range(n_boot):
        index = rng.integers(0, len(y_true), len(y_true))
        if y_true[index].min() == y_true[index].max():
            continue
        values.append(roc_auc_score(y_true[index], y_score[index]))
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Population stability index for a numeric or categorical feature."""
    if pd.api.types.is_numeric_dtype(expected) and expected.nunique() > 10:
        edges = np.unique(np.quantile(expected.astype(float), np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            return 0.0
        expected_bin = pd.cut(expected.astype(float), edges, include_lowest=True)
        actual_bin = pd.cut(actual.astype(float), edges, include_lowest=True)
        expected_counts = expected_bin.value_counts(normalize=True)
        actual_counts = actual_bin.value_counts(normalize=True)
    else:
        expected = expected.astype("string").fillna("Missing")
        actual = actual.astype("string").fillna("Missing")
        expected_counts = expected.value_counts(normalize=True)
        actual_counts = actual.value_counts(normalize=True)
    index = expected_counts.index.union(actual_counts.index)
    e = expected_counts.reindex(index, fill_value=1e-4).clip(lower=1e-4)
    a = actual_counts.reindex(index, fill_value=1e-4).clip(lower=1e-4)
    return float(((a - e) * np.log(a / e)).sum())


def psi_table(
    train: pd.DataFrame, test: pd.DataFrame, features: list[str]
) -> pd.DataFrame:
    rows = []
    for feature in features:
        rows.append({"feature": feature, "psi": psi(train[feature], test[feature])})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
