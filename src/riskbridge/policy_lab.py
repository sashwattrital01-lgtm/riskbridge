"""Streamlit controls and case inspection for the historical policy replay."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from riskbridge.config import DecisionConfig
from riskbridge.data.load import FEATURES
from riskbridge.decision.economics import expected_loss
from riskbridge.decision.review import (
    DEFAULT_TARGETS,
    REVIEW,
    ROUTES,
    Replay,
    ReviewBand,
    case_list,
    replay,
    scenario_note,
    segment_impact,
)

SEGMENTS = {
    "Term": "term_band",
    "Business age": "business_age",
    "Amount": "amount_band",
    "Sector": "sector",
    "Region": "region",
    "Fiscal year": "approval_year",
}


def _money(value: float) -> str:
    sign = "-" if value < 0 else ""
    for size, suffix in [(1e9, "B"), (1e6, "M"), (1e3, "K")]:
        if abs(value) >= size:
            return f"{sign}${abs(value) / size:,.2f}{suffix}"
    return f"{sign}${abs(value):,.0f}"


def _reset() -> None:
    for key in list(st.session_state):
        if key.startswith("lab_"):
            del st.session_state[key]


def _controls(
    models: list[str], base: DecisionConfig
) -> tuple[str, tuple[int, int], DecisionConfig, float]:
    with st.container(border=True):
        model_col, targets_col, reset_col = st.columns([3, 5, 1.5], vertical_alignment="bottom")
        model = model_col.selectbox("Model", models, key="lab_model", persist_state="session")
        targets = targets_col.slider(
            "Approval and review percentiles",
            1,
            100,
            DEFAULT_TARGETS,
            format="%d%%",
            help="The left handle sets automatic approval. The right sets the review ceiling. "
            "Bring them together to turn off review.",
            key="lab_targets",
            persist_state="session",
        )
        reset_col.button("Reset", icon=":material/restart_alt:", on_click=_reset, width="stretch")
        st.caption(
            "The two handles set cumulative targets on FY2014 scores. "
            "Equal scores stay together, so the actual shares can differ."
        )
        with st.expander("Loss, funding and review costs"):
            left, middle, right = st.columns(3)
            lgd = left.slider(
                "Gross loss given default",
                0,
                100,
                round(base.lgd * 100),
                format="%d%%",
                key="lab_lgd",
                persist_state="session",
            )
            balance = middle.slider(
                "Average balance",
                0,
                100,
                round(base.avg_balance_fraction * 100),
                format="%d%%",
                key="lab_balance",
                persist_state="session",
            )
            review_cost = right.number_input(
                "Cost per review ($)",
                0.0,
                5000.0,
                0.0,
                5.0,
                key="lab_review_cost",
                persist_state="session",
            )
            funding, servicing, fee, fixed = st.columns(4)
            costs = replace(
                base,
                lgd=lgd / 100,
                avg_balance_fraction=balance / 100,
                funding_rate=funding.number_input(
                    "Annual funding (%)",
                    0.0,
                    20.0,
                    base.funding_rate * 100,
                    0.25,
                    key="lab_funding",
                    persist_state="session",
                )
                / 100,
                servicing_rate=servicing.number_input(
                    "Annual servicing (%)",
                    0.0,
                    10.0,
                    base.servicing_rate * 100,
                    0.25,
                    key="lab_servicing",
                    persist_state="session",
                )
                / 100,
                origination_fee=fee.number_input(
                    "Origination fee (%)",
                    0.0,
                    10.0,
                    base.origination_fee * 100,
                    0.25,
                    key="lab_fee",
                    persist_state="session",
                )
                / 100,
                fixed_cost=fixed.number_input(
                    "Fixed cost per loan ($)",
                    0.0,
                    10000.0,
                    base.fixed_cost,
                    50.0,
                    key="lab_fixed",
                    persist_state="session",
                ),
            )
    return model, targets, costs, review_cost


def _routing(result: Replay) -> None:
    n = len(result.routes)
    counts = (int(result.approved["n_approved"]), result.review_count, result.decline_count)
    for col, label, count in zip(st.columns(3), ROUTES, counts, strict=True):
        col.metric(
            label, f"{count:,}", f"{count / n:.2%} of book", delta_color="off", delta_arrow="off"
        )
    band = result.band
    st.markdown(
        f"**Auto-approve** through {band.approve_through:.4%} probability of default (PD). "
        f"**Review** higher scores through {band.review_through:.4%} PD. "
        "**Decline** above that ceiling."
    )
    if not result.review_count:
        st.info("No cases fall between these cutoffs. Widen the gap to create a review queue.")


def _economics(result: Replay, baseline: pd.Series) -> None:
    approved = result.approved
    n = approved["n_approved"]
    cost = result.review_cost * result.review_count
    st.subheader("Auto-approved loans")
    cols = st.columns(3)
    cols[0].metric("Observed charge-off rate", f"{approved['bad_rate']:.2%}" if n else "N/A")
    cols[1].metric("Expected loss rate", f"{10_000 * approved['el_rate']:.1f} bps" if n else "N/A")
    cols[2].metric("Profit after review costs", _money(result.net_profit))
    st.caption(
        f"{result.review_count:,} referrals × \\${result.review_cost:,.2f} = \\${cost:,.2f} in review costs. "
        f"Pending cases represent {_money(result.review_exposure)} in historical principal. "
        "They add no loan revenue or losses until a decision is made."
    )
    st.markdown("**Comparison with the same model at the original 70% target**")
    rows = []
    for label, key, fmt in [
        ("Auto-approved loans", "n_approved", ",.0f"),
        ("Approval rate", "approval_rate", ".2%"),
        ("Charge-off rate", "bad_rate", ".2%"),
        ("Approved principal", "approved_amount", ",.0f"),
        ("Expected loss", "el_total", ",.0f"),
        ("Expected loss rate", "el_rate", ".3%"),
        ("Modeled profit per loan", "profit_per_loan", ",.2f"),
        ("Modeled loan profit", "profit_total", ",.0f"),
    ]:
        before, after = baseline[f"test_{key}"], approved[key]
        undefined = not n and key in {"bad_rate", "el_rate", "profit_per_loan"}
        rows.append((label, format(before, fmt), "—" if undefined else format(after, fmt)))
    st.dataframe(
        pd.DataFrame(rows, columns=["Metric (USD)", "Original", "Scenario"]),
        hide_index=True,
        alt="Original and simulated results before review costs",
    )
    st.caption(
        "Loan profit excludes the separate review expense. All dollar estimates use the stated assumptions."
    )


def _segments(frame: pd.DataFrame, result: Replay) -> None:
    label = st.selectbox("Break down by", list(SEGMENTS), key="lab_segment")
    table = segment_impact(frame, result.routes, SEGMENTS[label])
    chart = go.Figure()
    for route, field, color in zip(
        ROUTES,
        ["approval_rate", "review_rate", "decline_rate"],
        ["#0F766E", "#E5A23C", "#65788D"],
        strict=True,
    ):
        chart.add_bar(
            name=route,
            x=table[field],
            y=table["group"],
            orientation="h",
            marker_color=color,
            hovertemplate="%{y} · %{x:.2%}<extra>" + route + "</extra>",
        )
    chart.update_layout(
        barmode="stack",
        height=max(275, 37 * len(table) + 90),
        margin=dict(l=0, r=8, b=0, t=0),
        legend=dict(orientation="h", y=1.02, yanchor="bottom"),
        xaxis=dict(range=[0, 1], tickformat=".0%", fixedrange=True),
        yaxis=dict(type="category", automargin=True, fixedrange=True),
    )
    st.plotly_chart(chart, alt=f"Share of each route by {label.lower()}")
    display = table.copy()
    display.columns = [label, "Loans", "Auto-approve", "Review", "Decline", "Charge-offs"]
    st.dataframe(
        display.style.format({c: "{:.2%}" for c in display.columns[2:]}, na_rep="—"),
        hide_index=True,
        alt=f"Route and charge-off rates by {label.lower()}",
    )
    st.caption(
        "Route shares use every loan in the group. Charge-offs use automatic approvals only. "
        "A dash means that no loans were approved. These are business segments."
    )
    st.download_button(
        "Download segment results",
        table.to_csv(index=False),
        file_name=f"riskbridge_{SEGMENTS[label]}.csv",
        mime="text/csv",
        on_click="ignore",
    )


@st.cache_resource(max_entries=1, show_spinner=False)
def _reason_inputs(root: Path, snapshot: str):
    scorecard = joblib.load(root / "reports/model.joblib")["scorecard"]
    features = pd.read_parquet(
        root / "data/processed/loans.parquet", columns=["loan_id", *FEATURES]
    ).set_index("loan_id")
    return scorecard, features


def _cases(
    frame: pd.DataFrame,
    result: Replay,
    column: str,
    costs: DecisionConfig,
    root: Path,
    snapshot: str,
) -> None:
    a, b, c = st.columns(3)
    route = a.selectbox("Route", ROUTES, index=ROUTES.index(REVIEW), key="lab_route")
    term = b.selectbox(
        "Term band", ["All terms", *frame["term_band"].cat.categories], key="lab_term"
    )
    query = c.text_input("Loan ID", placeholder="Search any part of the ID", key="lab_search")
    cases = case_list(
        frame, column, result, route, query=query, term=None if term == "All terms" else term
    )
    if cases.empty:
        st.info("No matching loans. Change the route, term band or loan ID.")
        return
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(f"**{len(cases):,} matching loans** · lowest PD first")
        st.download_button(
            "Download filtered cases",
            lambda: cases.to_csv(index=False),
            file_name="riskbridge_cases.csv",
            mime="text/csv",
            on_click="ignore",
            icon=":material/download:",
        )
    st.caption("Choose a row to inspect a loan. The export excludes historical outcomes.")
    display = cases[
        ["loan_id", "approval_year", column, "gross_approval", "term_months", "sector"]
    ].copy()
    display.columns = ["Loan ID", "FY", "PD", "Amount ($)", "Months", "Sector"]
    display["PD"] = display["PD"].mul(100).round(5)
    display = display.rename(columns={"PD": "PD (%)"})
    selected = st.dataframe(
        display,
        height=285,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row-required",
        selection_default={"selection": {"rows": [0]}},
        alt="Matching historical loan cases with predicted risk and origination information",
    )
    index = selected.selection.rows[0] if selected.selection.rows else 0
    row = cases.iloc[index if index < len(cases) else 0]
    loan_id = row["loan_id"]
    st.subheader(f"{loan_id} · {route}")
    with st.container(horizontal=True):
        st.metric("Selected model PD", f"{row[column]:.4%}")
        st.metric("Principal", f"${row['gross_approval']:,.0f}")
        st.metric(
            "Loss if funded",
            f"${expected_loss(row[column], row['gross_approval'], costs.lgd):,.2f}",
        )
    st.caption(
        f"{row['business_age']} · {row['sector']} · {row['region']} · "
        f"{row['term_months']:.0f} months at {row['initial_rate']:.2f}%"
    )
    if (root / "reports/model.joblib").exists() and (
        root / "data/processed/loans.parquet"
    ).exists():
        scorecard, features = _reason_inputs(root, snapshot)
        st.markdown("**Scorecard factors that increase log-odds**")
        if column != "pd_scorecard":
            st.caption(
                "These factors come from the separate scorecard. They do not explain the boosting model."
            )
        reasons = scorecard.reason_codes(features.loc[loan_id], top_n=4)
        for reason in reasons:
            st.text(reason.replace("_", " "))
        if not reasons:
            st.caption("This case has no positive scorecard contributions.")
    else:
        st.info("Install the model bundle and processed loan panel to see scorecard factors.")
    if st.toggle("Reveal historical outcome", key=f"outcome_{loan_id}"):
        outcome = frame.loc[frame["loan_id"] == loan_id, "target"].iloc[0]
        st.info("Charged off" if outcome else "Paid in full")


def render_policy_lab(artifacts: dict, model_columns: dict[str, str], root: Path) -> None:
    metadata = artifacts["metadata"]
    frame = artifacts["predictions"]
    st.header("Policy lab")
    st.caption(
        f"Replay a lending rule on {len(frame):,} previously funded U.S. SBA loans from FY2015–16. "
        "The decisions are simulated. No loan is issued or denied."
    )
    base = DecisionConfig(**metadata["config"]["decision"])
    models = sorted(model_columns, key=lambda m: m != metadata["champion"])
    model, targets, costs, review_cost = _controls(models, base)
    column = model_columns[model]
    band = ReviewBand.from_validation(artifacts["validation"][column].to_numpy(), targets)
    result = replay(frame, frame[column].to_numpy(), band, costs, review_cost)
    _routing(result)
    section = st.segmented_control(
        "Inspect scenario",
        ["Economics", "Segment access", "Case review"],
        default="Economics",
        required=True,
        key="lab_section",
        label_visibility="collapsed",
        persist_state="session",
    )
    if section == "Economics":
        policies = artifacts["policies"]
        baseline = policies.loc[
            (policies["policy"] == metadata["primary_policy"]) & (policies["model"] == model)
        ].iloc[0]
        _economics(result, baseline)
    elif section == "Segment access":
        _segments(frame, result)
    else:
        _cases(frame, result, column, costs, root, metadata["generated_at"])
    st.divider()
    st.download_button(
        "Download scenario brief",
        scenario_note(result, model, costs, metadata),
        file_name="riskbridge_scenario.md",
        mime="text/markdown",
        icon=":material/download:",
        on_click="ignore",
    )
