"""Replay a validation-defined referral band on an already scored loan book."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from riskbridge.config import DecisionConfig
from riskbridge.decision.economics import policy_report, threshold_for_approval_rate

APPROVE = "Auto-approve"
REVIEW = "Manual review"
DECLINE = "Decline"
ROUTES = (APPROVE, REVIEW, DECLINE)
DEFAULT_TARGETS = (70, 75)


def _probabilities(values: np.ndarray) -> np.ndarray:
    scores = np.asarray(values, dtype=float)
    if scores.ndim != 1 or not scores.size or not np.all((0 <= scores) & (scores <= 1)):
        raise ValueError("Expected a nonempty vector of probabilities in [0, 1]")
    return scores


@dataclass(frozen=True)
class ReviewBand:
    """Two cumulative percentiles of the *validation* PD distribution."""

    targets: tuple[int, int]
    approve_through: float
    review_through: float

    @classmethod
    def from_validation(
        cls, scores: np.ndarray, targets: tuple[int, int] = DEFAULT_TARGETS
    ) -> ReviewBand:
        low, high = targets
        if not 0 < low <= high <= 100:
            raise ValueError("Expected 0 < approval percentile <= review percentile <= 100")
        validation = _probabilities(scores)
        return cls(
            targets,
            threshold_for_approval_rate(validation, low / 100),
            threshold_for_approval_rate(validation, high / 100),
        )

    def route(self, scores: np.ndarray) -> np.ndarray:
        """Route solely by PD. Equal scores always receive the same route."""
        pd_score = _probabilities(scores)
        return np.where(
            pd_score <= self.approve_through,
            APPROVE,
            np.where(pd_score <= self.review_through, REVIEW, DECLINE),
        )


@dataclass(frozen=True)
class Replay:
    band: ReviewBand
    routes: np.ndarray
    approved: dict[str, float]
    review_count: int
    review_exposure: float
    review_cost: float

    @property
    def decline_count(self) -> int:
        return len(self.routes) - int(self.approved["n_approved"]) - self.review_count

    @property
    def net_profit(self) -> float:
        return self.approved["profit_total"] - self.review_cost * self.review_count


def replay(
    frame: pd.DataFrame,
    scores: np.ndarray,
    band: ReviewBand,
    costs: DecisionConfig,
    review_cost: float = 0.0,
) -> Replay:
    """Measure booked economics on auto-approvals only. Referrals remain pending."""
    if not np.isfinite(review_cost) or review_cost < 0:
        raise ValueError("Review cost must be finite and nonnegative")
    routes = band.route(scores)
    if len(routes) != len(frame):
        raise ValueError("Expected one score per loan")
    pending = routes == REVIEW
    return Replay(
        band=band,
        routes=routes,
        approved=policy_report(frame, scores, routes == APPROVE, costs),
        review_count=int(pending.sum()),
        review_exposure=float(frame.loc[pending, "gross_approval"].sum()),
        review_cost=review_cost,
    )


def segment_impact(frame: pd.DataFrame, routes: np.ndarray, segment: str) -> pd.DataFrame:
    """Use the full segment denominator, including groups with zero approvals."""
    approved = routes == APPROVE
    rows = pd.DataFrame(
        {
            "group": frame[segment].astype("string").fillna("Unknown"),
            "approved": approved,
            "review": routes == REVIEW,
            "declined": routes == DECLINE,
            "outcome": frame["target"].where(approved),
        }
    )
    result = rows.groupby("group").agg(
        loans=("approved", "size"),
        approval_rate=("approved", "mean"),
        review_rate=("review", "mean"),
        decline_rate=("declined", "mean"),
        bad_rate=("outcome", "mean"),
    )
    return result.sort_values("approval_rate").reset_index()


def case_list(
    frame: pd.DataFrame,
    score_column: str,
    result: Replay,
    route: str,
    *,
    query: str = "",
    term: str | None = None,
) -> pd.DataFrame:
    """Export only origination fields and scenario decisions, never outcomes or stale flags."""
    mask = result.routes == route
    if term is not None:
        mask &= frame["term_band"].eq(term).to_numpy(dtype=bool, na_value=False)
    if query.strip():
        matches = frame["loan_id"].str.contains(query.strip(), case=False, regex=False)
        mask &= matches.to_numpy(dtype=bool, na_value=False)
    columns = [
        "loan_id",
        "approval_year",
        "gross_approval",
        "term_months",
        "initial_rate",
        "sector",
        "region",
        "business_age",
        score_column,
    ]
    cases = frame.loc[mask, columns].copy()
    cases["route"] = route
    cases["approve_through_pd"] = result.band.approve_through
    cases["review_through_pd"] = result.band.review_through
    return cases.sort_values([score_column, "loan_id"]).reset_index(drop=True)


def scenario_note(result: Replay, model: str, costs: DecisionConfig, metadata: dict) -> str:
    """An audit record for one interactive scenario, independent of queue filters."""
    approved = result.approved
    band = result.band
    count = int(approved["n_approved"])
    bad = f"{approved['bad_rate']:.2%}" if count else "N/A"
    el = f"{approved['el_rate']:.3%}" if count else "N/A"
    start, end = metadata["test_fy"]
    return f"""# RiskBridge | Review scenario

{model} · {metadata["source"]} · snapshot {metadata["generated_at"]}

FY{metadata["validation_fy"][0]} policy percentiles {band.targets[0]} and {band.targets[1]}.
Auto-approve at PD <= {band.approve_through!r}. Refer higher PDs through
{band.review_through!r} inclusive. Decline above that ceiling.

## FY{start}–{end} replay on {len(result.routes):,} resolved, previously funded loans

| Route | Loans | Gross amount |
| --- | ---: | ---: |
| Auto-approve | {count:,} | ${approved["approved_amount"]:,.2f} |
| Pending review | {result.review_count:,} | ${result.review_exposure:,.2f} |
| Decline | {result.decline_count:,} | — |

Auto-approved loans had an observed charge-off rate of {bad}. Modeled expected
loss is ${approved["el_total"]:,.2f} ({el} of auto-approved dollars).
Modeled lifetime profit of ${approved["profit_total"]:,.2f} less
${result.review_count * result.review_cost:,.2f} in review costs gives
${result.net_profit:,.2f}. Pending loans have no assumed lending outcome.

## Assumptions

Gross LGD {costs.lgd:.2%}, average balance {costs.avg_balance_fraction:.2%},
annual funding {costs.funding_rate:.2%}, annual servicing {costs.servicing_rate:.2%},
fee {costs.origination_fee:.2%}, fixed cost ${costs.fixed_cost:,.2f} per loan,
review cost ${result.review_cost:,.2f} per referral.

This historical simulation cannot measure the benefit of human review, outcomes
for rejected applicants or realized savings. It does not authorize lending.
"""
