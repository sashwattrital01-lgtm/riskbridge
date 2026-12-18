"""Expected loss, profit, and cutoff policies."""

from __future__ import annotations

import numpy as np
import pandas as pd

from riskbridge.config import DecisionConfig


def expected_loss(
    pd_score: np.ndarray | float,
    amount: np.ndarray | float,
    lgd: float,
    guarantee_ratio: np.ndarray | float | None = None,
) -> np.ndarray | float:
    """Gross expected loss, optionally net of the SBA guarantee for a lender view."""
    loss = np.asarray(pd_score) * lgd * np.asarray(amount)
    if guarantee_ratio is not None:
        loss = loss * (1 - np.asarray(guarantee_ratio))
    return loss


def expected_profit(
    pd_score: np.ndarray | float,
    amount: np.ndarray | float,
    term_months: np.ndarray | float,
    rate: np.ndarray | float,
    guarantee_ratio: np.ndarray | float,
    config: DecisionConfig,
    lender_view: bool = False,
) -> np.ndarray | float:
    """Lifetime expected profit under the stated, simplified loan economics."""
    pd_arr = np.asarray(pd_score, dtype=float)
    amount_arr = np.asarray(amount, dtype=float)
    years = np.asarray(term_months, dtype=float) / 12.0
    avg_balance = amount_arr * config.avg_balance_fraction
    interest = np.asarray(rate, dtype=float) / 100.0 * years * avg_balance
    funding = config.funding_rate * years * avg_balance
    servicing = config.servicing_rate * years * avg_balance
    fee = config.origination_fee * amount_arr
    performing = interest - funding - servicing + fee - config.fixed_cost
    loss = expected_loss(
        pd_arr,
        amount_arr,
        config.lgd,
        guarantee_ratio if lender_view else None,
    )
    return (1 - pd_arr) * performing - loss


# A zero PD is a real observation after isotonic calibration. A cutoff of
# zero would still approve those loans when no feasible portfolio exists.
APPROVE_NONE = -1.0


def _cutoff_groups(pd_score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return sorted row indices, attainable cutoffs and their inclusive end positions."""
    scores = np.asarray(pd_score, dtype=float)
    if scores.ndim != 1 or not np.all((0 <= scores) & (scores <= 1)):
        raise ValueError("Expected a vector of probabilities in [0, 1]")
    order = np.argsort(scores, kind="stable")
    cutoffs, counts = np.unique(scores[order], return_counts=True)
    return order, cutoffs, counts.cumsum() - 1


def _last_feasible(cutoffs: np.ndarray, feasible: np.ndarray) -> float:
    valid = cutoffs[feasible]
    return float(valid[-1]) if valid.size else APPROVE_NONE


def threshold_for_bad_rate(pd_score: np.ndarray, target: float) -> float:
    """Highest PD cutoff whose approved portfolio has average PD <= target."""
    order, cutoffs, ends = _cutoff_groups(pd_score)
    means = np.cumsum(np.asarray(pd_score)[order])[ends] / (ends + 1)
    return _last_feasible(cutoffs, means <= target)


def threshold_for_realized_bad_rate(
    y_true: np.ndarray, pd_score: np.ndarray, target: float
) -> float:
    """Highest PD cutoff whose approved validation cohort has realized bad rate <= target."""
    order, cutoffs, ends = _cutoff_groups(pd_score)
    rates = np.cumsum(np.asarray(y_true, dtype=int)[order])[ends] / (ends + 1)
    return _last_feasible(cutoffs, rates <= target)


def threshold_for_approval_rate(pd_score: np.ndarray, target: float) -> float:
    """PD cutoff that approves approximately ``target`` share of applications."""
    pd_score = np.asarray(pd_score, dtype=float)
    if len(pd_score) == 0 or target == 0:
        return APPROVE_NONE
    return float(np.quantile(pd_score, target))


def threshold_for_el_budget(
    pd_score: np.ndarray,
    amount: np.ndarray,
    lgd: float,
    target_el_rate: float,
) -> float:
    """Highest cutoff whose dollar-weighted expected-loss rate stays within budget."""
    order, cutoffs, ends = _cutoff_groups(pd_score)
    loss = np.cumsum(expected_loss(pd_score, amount, lgd)[order])[ends]
    exposure = np.cumsum(np.asarray(amount, dtype=float)[order])[ends]
    return _last_feasible(cutoffs, loss <= target_el_rate * exposure)


def threshold_for_profit(
    pd_score: np.ndarray,
    amount: np.ndarray,
    term_months: np.ndarray,
    rate: np.ndarray,
    guarantee_ratio: np.ndarray,
    config: DecisionConfig,
) -> float:
    """Sweep PD cutoffs and choose the one with the highest total expected profit."""
    pd_score = np.asarray(pd_score, dtype=float)
    profit = np.asarray(
        expected_profit(pd_score, amount, term_months, rate, guarantee_ratio, config)
    )
    order, cutoffs, ends = _cutoff_groups(pd_score)
    cumulative = np.cumsum(profit[order])[ends]
    if not cumulative.size or cumulative.max() <= 0:
        return APPROVE_NONE
    return float(cutoffs[cumulative.argmax()])


def apply_threshold(pd_score: np.ndarray, threshold: float) -> np.ndarray:
    return (np.asarray(pd_score) <= threshold).astype(int)


def policy_report(
    frame: pd.DataFrame,
    pd_score: np.ndarray,
    approved: np.ndarray,
    config: DecisionConfig,
) -> dict[str, float]:
    """Evaluate a cutoff on a labelled portfolio."""
    approved = np.asarray(approved).astype(bool)
    n = int(approved.sum())
    if n == 0:
        return {
            "n_approved": 0,
            "approval_rate": 0.0,
            "bad_rate": 0.0,
            "avg_pd": 0.0,
            "approved_amount": 0.0,
            "el_total": 0.0,
            "el_rate": 0.0,
            "profit_total": 0.0,
            "profit_per_loan": 0.0,
        }
    subset = frame.loc[approved]
    pd_subset = np.asarray(pd_score)[approved]
    loss = expected_loss(pd_subset, subset["gross_approval"].to_numpy(), config.lgd)
    profit = expected_profit(
        pd_subset,
        subset["gross_approval"].to_numpy(),
        subset["term_months"].to_numpy(),
        subset["initial_rate"].to_numpy(),
        subset["guarantee_ratio"].to_numpy(),
        config,
    )
    amount = float(subset["gross_approval"].sum())
    return {
        "n_approved": n,
        "approval_rate": n / len(frame),
        "bad_rate": float(subset["target"].mean()),
        "avg_pd": float(pd_subset.mean()),
        "approved_amount": amount,
        "el_total": float(loss.sum()),
        "el_rate": float(loss.sum() / max(amount, 1e-9)),
        "profit_total": float(profit.sum()),
        "profit_per_loan": float(profit.mean()),
    }


def frontier(
    frame: pd.DataFrame,
    pd_score: np.ndarray,
    config: DecisionConfig,
    *,
    validation_pd: np.ndarray,
    points: int = 40,
) -> pd.DataFrame:
    """Choose the grid on validation before measuring the later cohort."""
    thresholds = np.unique(np.quantile(validation_pd, np.linspace(0.01, 0.99, points)))
    rows = []
    for threshold in thresholds:
        approved = apply_threshold(pd_score, threshold)
        report = policy_report(frame, pd_score, approved, config)
        rows.append({"threshold": float(threshold), **report})
    return pd.DataFrame(rows)


def segment_table(
    frame: pd.DataFrame,
    pd_score: np.ndarray,
    approved: np.ndarray,
    segment: str,
    config: DecisionConfig,
) -> pd.DataFrame:
    approved = np.asarray(approved).astype(bool)
    rows = []
    for group, index in frame.groupby(segment, observed=True).groups.items():
        mask = frame.index.isin(index)
        group_pd = np.asarray(pd_score)[mask]
        group_approved = approved[mask]
        report = policy_report(frame.loc[mask], group_pd, group_approved, config)
        rows.append(
            {
                "segment": segment,
                "group": str(group),
                "n": int(mask.sum()),
                "share": float(mask.mean()),
                "approval_rate": report["approval_rate"],
                "bad_rate": report["bad_rate"],
                "avg_pd": report["avg_pd"],
                "observed_expected": (
                    report["bad_rate"] / report["avg_pd"] if report["avg_pd"] > 0 else np.nan
                ),
                "el_rate": report["el_rate"],
            }
        )
    return pd.DataFrame(rows).sort_values(["segment", "n"], ascending=[True, False])


def disparate_impact(segments: pd.DataFrame, min_n: int = 200) -> pd.DataFrame:
    rows = []
    for segment, group in segments.groupby("segment"):
        valid = group[group["n"] >= min_n]
        if len(valid) < 2:
            continue
        ratio = valid["approval_rate"].min() / max(valid["approval_rate"].max(), 1e-9)
        rows.append(
            {
                "segment": segment,
                "min_group": valid.loc[valid["approval_rate"].idxmin(), "group"],
                "max_group": valid.loc[valid["approval_rate"].idxmax(), "group"],
                "disparate_impact_ratio": float(ratio),
            }
        )
    return pd.DataFrame(rows)
