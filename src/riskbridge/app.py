"""RiskBridge Streamlit cockpit.

Run from the project root:
    $env:PYTHONPATH='src'
    python -m streamlit run src/riskbridge/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_auc_score, roc_curve

from riskbridge.models.metrics import cumulative_gains
from riskbridge.policy_lab import render_policy_lab

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"

TEAL = "#0F766E"
TEAL_LIGHT = "#5EEAD4"
AMBER = "#D97706"
ROSE = "#BE123C"
SLATE = "#64748B"
GRID = "#E2E8F0"

SCORECARD = "Scorecard (WOE logistic)"
GBM = "Gradient boosting"
MODEL_COLUMNS = {SCORECARD: "pd_scorecard", GBM: "pd_gbm"}
MODEL_COLORS = {SCORECARD: AMBER, GBM: TEAL}
PRIMARY_POLICY = "Approval target: 70%"

st.set_page_config(
    page_title="RiskBridge · SME Credit Decision Cockpit",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background: #F0FDFA;
        border: 1px solid #CCFBF1;
        border-radius: 10px;
        padding: 12px 14px;
    }
    div[data-testid="stMetricLabel"] {color: #64748B;}
    div[data-testid="stMetricValue"] {color: #0F766E;}
    .rb-note {
        background: #F0FDFA;
        border-left: 4px solid #0F766E;
        padding: 10px 14px;
        border-radius: 4px;
        color: #134E4A;
        font-size: 0.92rem;
    }
    .rb-warn {
        background: #FFF7ED;
        border-left: 4px solid #D97706;
        padding: 10px 14px;
        border-radius: 4px;
        color: #7C2D12;
        font-size: 0.92rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False, max_entries=1)
def load_artifacts(root: str, snapshot: int) -> dict[str, object]:
    reports = Path(root) / "reports"
    required = [
        "test_predictions.parquet",
        "validation_scores.parquet",
        "review_metrics.csv",
        "model_metrics.csv",
        "policy_metrics.csv",
        "frontier.csv",
        "segment_metrics.csv",
        "fairness_summary.csv",
        "psi.csv",
        "run_metadata.json",
    ]
    missing = [name for name in required if not (reports / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing artifacts: " + ", ".join(missing) + ". Run the pipeline first."
        )
    return {
        "predictions": pd.read_parquet(reports / "test_predictions.parquet"),
        "validation": pd.read_parquet(reports / "validation_scores.parquet"),
        "review": pd.read_csv(reports / "review_metrics.csv").set_index("model"),
        "metrics": pd.read_csv(reports / "model_metrics.csv"),
        "policies": pd.read_csv(reports / "policy_metrics.csv", converters={"threshold": float}),
        "frontier": pd.read_csv(reports / "frontier.csv"),
        "segments": pd.read_csv(reports / "segment_metrics.csv"),
        "fairness": pd.read_csv(reports / "fairness_summary.csv"),
        "drift": pd.read_csv(reports / "psi.csv"),
        "metadata": json.loads((reports / "run_metadata.json").read_text(encoding="utf-8")),
    }


def money(value: float) -> str:
    if value < 0:
        return "-" + money(-value)
    if abs(value) >= 1e9:
        return f"${value / 1e9:,.2f}B"
    if abs(value) >= 1e6:
        return f"${value / 1e6:,.2f}M"
    if abs(value) >= 1e3:
        return f"${value / 1e3:,.1f}K"
    return f"${value:,.0f}"


def pct(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}%}"


def style_figure(figure: go.Figure, height: int = 360) -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"color": "#0F172A", "size": 12},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        title={"x": 0, "xanchor": "left"},
    )
    figure.update_xaxes(gridcolor=GRID, zeroline=False)
    figure.update_yaxes(gridcolor=GRID, zeroline=False)
    return figure


def build_roc(predictions: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    for model, column in MODEL_COLUMNS.items():
        fpr, tpr, _ = roc_curve(predictions["target"], predictions[column])
        auc = roc_auc_score(predictions["target"], predictions[column])
        figure.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{model} · AUC {auc:.3f}",
                line={"color": MODEL_COLORS[model], "width": 3},
            )
        )
    figure.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random",
            line={"color": "#CBD5E1", "dash": "dash"},
        )
    )
    figure.update_xaxes(title="False positive rate", range=[0, 1])
    figure.update_yaxes(title="True positive rate", range=[0, 1])
    figure.update_layout(title="ROC · out-of-time test")
    return style_figure(figure, 380)


def build_calibration(predictions: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    for model, column in MODEL_COLUMNS.items():
        frame = pd.DataFrame({"p": predictions[column], "y": predictions["target"]})
        frame["bucket"] = pd.qcut(frame["p"], q=10, duplicates="drop")
        table = frame.groupby("bucket", observed=True).agg(
            predicted=("p", "mean"), observed=("y", "mean")
        )
        figure.add_trace(
            go.Scatter(
                x=table["predicted"],
                y=table["observed"],
                mode="lines+markers",
                name=model,
                line={"color": MODEL_COLORS[model], "width": 2},
            )
        )
    figure.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect calibration",
            line={"color": "#CBD5E1", "dash": "dash"},
        )
    )
    figure.update_xaxes(title="Mean predicted PD", tickformat=".0%", range=[0, 1])
    figure.update_yaxes(title="Observed default rate", tickformat=".0%", range=[0, 1])
    figure.update_layout(title="Calibration · tied scores grouped")
    return style_figure(figure, 380)


def build_frontier(frontier: pd.DataFrame, policies: pd.DataFrame, metric: str) -> go.Figure:
    figure = go.Figure()
    labels = {
        "bad_rate": ("Realized bad rate", ".1%"),
        "profit_per_loan": ("Modeled profit per approved loan", "$,.0f"),
    }
    for model in (SCORECARD, GBM):
        frame = frontier[frontier["model"] == model].sort_values("approval_rate")
        figure.add_trace(
            go.Scatter(
                x=frame["approval_rate"],
                y=frame[metric],
                mode="lines",
                name=model,
                line={"color": MODEL_COLORS[model], "width": 3},
            )
        )
    primary = policies[policies["policy"] == PRIMARY_POLICY]
    for _, row in primary.iterrows():
        figure.add_trace(
            go.Scatter(
                x=[row["test_approval_rate"]],
                y=[row[f"test_{metric}"]],
                mode="markers",
                name=f"{row['model']} at 70%",
                marker={"color": MODEL_COLORS[row["model"]], "size": 11, "line": {"color": "white", "width": 1}},
                showlegend=False,
            )
        )
    title, tickformat = labels[metric]
    figure.update_xaxes(title="Approval rate", tickformat=".0%", range=[0.3, 1.0])
    figure.update_yaxes(title=title, tickformat=tickformat)
    return style_figure(figure, 390)


def build_segments(segments: pd.DataFrame, segment: str) -> go.Figure:
    frame = segments[segments["segment"] == segment].sort_values("approval_rate")
    figure = px.bar(
        frame,
        x="approval_rate",
        y="group",
        orientation="h",
        color="approval_rate",
        color_continuous_scale=["#BE123C", "#D97706", "#0F766E"],
        range_color=[0, 1],
        text=frame["approval_rate"].map(lambda value: f"{value:.1%}"),
    )
    figure.update_traces(textposition="outside", cliponaxis=False)
    figure.update_xaxes(title="Approval rate", tickformat=".0%", range=[0, 1.12])
    figure.update_yaxes(title="")
    figure.update_layout(coloraxis_showscale=False, title=f"Approval by {segment.replace('_', ' ')}")
    return style_figure(figure, max(320, 52 * len(frame)))


def build_drift(drift: pd.DataFrame) -> go.Figure:
    frame = drift.sort_values("psi")
    colors = frame["status"].map({"stable": TEAL, "monitor": AMBER, "shift": ROSE}).fillna(SLATE)
    figure = go.Figure(
        go.Bar(
            x=frame["psi"],
            y=frame["feature"],
            orientation="h",
            marker_color=colors,
            text=frame["psi"].map(lambda value: f"{value:.3f}"),
            textposition="outside",
        )
    )
    figure.add_vline(x=0.10, line_dash="dash", line_color=AMBER)
    figure.add_vline(x=0.25, line_dash="dash", line_color=ROSE)
    figure.update_xaxes(title="PSI (0.10 monitor, 0.25 shift)", range=[0, max(0.8, frame["psi"].max() * 1.15)])
    figure.update_yaxes(title="")
    figure.update_layout(title="Feature and score stability · train vs test")
    return style_figure(figure, 430)


def render_executive(artifacts: dict[str, object]) -> None:
    metadata = artifacts["metadata"]
    policies = artifacts["policies"]
    frontier = artifacts["frontier"]
    champion = metadata["champion"]
    challenger = SCORECARD if champion == GBM else GBM
    primary = policies[policies["policy"] == PRIMARY_POLICY].set_index("model")
    champ = primary.loc[champion]
    base = primary.loc[challenger]

    st.markdown("## Executive view")
    st.caption(
        f"Out-of-time test · FY{metadata['test_fy'][0]}-{metadata['test_fy'][1]} · "
        f"{metadata['test_rows']:,} resolved SBA 7(a) loans · champion selected on FY2014 validation AUC"
    )

    columns = st.columns(3)
    columns[0].metric("Approval rate", pct(champ["test_approval_rate"]))
    columns[1].metric("Realized bad rate", pct(champ["test_bad_rate"], 2))
    columns[2].metric("Expected loss", f"{champ['test_el_rate'] * 10_000:,.0f} bps")
    lower = st.columns(2)
    lower[0].metric("Profit / loan", money(champ["test_profit_per_loan"]))
    lower[1].metric("Test AUC", f"{metadata['test_auc']:.3f}")

    st.markdown(
        f"""
        <div class="rb-note">
        At the <b>70% approval target</b>, the champion approves <b>{pct(champ['test_approval_rate'])}</b>
        of applications with a <b>{pct(champ['test_bad_rate'], 2)}</b> realized bad rate and
        <b>{champ['test_el_rate'] * 10_000:,.0f} bps</b> expected loss. The scorecard approves
        <b>{pct(base['test_approval_rate'])}</b> at <b>{pct(base['test_bad_rate'], 2)}</b> bad rate but
        earns <b>{money(base['test_profit_per_loan'])}</b> per loan versus
        <b>{money(champ['test_profit_per_loan'])}</b> for the champion. The AUC winner is not
        automatically the profit winner.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    left, right = st.columns(2)
    with left:
        st.markdown("**Realized bad rate**")
        st.plotly_chart(build_frontier(frontier, policies, "bad_rate"), width="stretch")
    with right:
        st.markdown("**Modeled profit per loan**")
        st.plotly_chart(build_frontier(frontier, policies, "profit_per_loan"), width="stretch")

    band = artifacts["review"].loc[champion]
    with st.container(border=True):
        st.subheader("What would go to manual review?")
        st.markdown(
            f"Keep the 70th percentile for automatic approvals and review through the 75th. "
            f"That sends **{int(band['pending']):,} loans** "
            f"({money(band['pending_amount'])} in principal) to a reviewer. "
            "The historical data contains no reviewer decisions."
        )
        st.button(
            "Explore the policy lab", icon=":material/tune:", type="primary",
            on_click=st.session_state.update, args=({"view": "Policy lab"},),
        )

    st.markdown("### Policy comparison")
    st.caption(
        "Cutoffs are set on FY2014, keeping identical scores together. "
        "The 5% charge-off limit and 4% expected loss budget apply to validation. "
        "Compare the later results below."
    )
    display = policies[
        [
            "policy",
            "model",
            "test_approval_rate",
            "test_bad_rate",
            "test_el_rate",
            "test_profit_per_loan",
            "test_profit_total",
        ]
    ].copy()
    display.columns = ["Policy", "Model", "Approval", "Bad rate", "EL rate", "Profit / loan", "Profit total"]
    st.dataframe(
        display.style.format(
            {
                "Approval": "{:.1%}",
                "Bad rate": "{:.2%}",
                "EL rate": "{:.2%}",
                "Profit / loan": "${:,.0f}",
                "Profit total": "${:,.0f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.markdown("### Downloads")
    downloads = st.columns(2)
    brief = REPORTS / "policy_brief.md"
    report = REPORTS / "executive_report.pdf"
    if brief.exists():
        downloads[0].download_button(
            "Credit policy brief (Markdown)",
            brief.read_text(encoding="utf-8"),
            file_name="riskbridge_policy_brief.md",
            mime="text/markdown",
            width="stretch",
        )
    if report.exists():
        downloads[1].download_button(
            "Executive report (PDF)",
            report.read_bytes(),
            file_name="riskbridge_executive_report.pdf",
            mime="application/pdf",
            width="stretch",
        )


def render_quality(artifacts: dict[str, object]) -> None:
    predictions = artifacts["predictions"]
    metrics = artifacts["metrics"]
    metadata = artifacts["metadata"]

    st.markdown("## Model quality")
    st.caption("Measured on the FY2015-16 out-of-time test set. No test data is used for fitting or calibration.")

    test = metrics[(metrics["split"] == "test") & (metrics["variant"] == "calibrated")].set_index("model")
    display = test[["auc", "gini", "ks", "brier", "log_loss", "ece", "mean_pd", "observed_default_rate"]].copy()
    display.columns = ["AUC", "Gini", "KS", "Brier", "Log loss", "ECE", "Mean PD", "Observed"]
    st.dataframe(
        display.style.format(
            {
                "AUC": "{:.3f}",
                "Gini": "{:.3f}",
                "KS": "{:.3f}",
                "Brier": "{:.4f}",
                "Log loss": "{:.4f}",
                "ECE": "{:.4f}",
                "Mean PD": "{:.2%}",
                "Observed": "{:.2%}",
            }
        ),
        width="stretch",
    )
    st.caption(
        f"Bootstrap 95% AUC interval for the champion: "
        f"{metadata['test_auc_ci'][0]:.3f} to {metadata['test_auc_ci'][1]:.3f} (100 resamples)."
    )

    left, right = st.columns(2)
    with left:
        st.plotly_chart(build_roc(predictions), width="stretch")
    with right:
        st.plotly_chart(build_calibration(predictions), width="stretch")

    st.markdown("### Cumulative gains")
    figure = go.Figure()
    share = np.linspace(0, 1, 201)
    figure.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line={"color": "#CBD5E1", "dash": "dash"})
    )
    for model, column in MODEL_COLUMNS.items():
        captured = cumulative_gains(
            predictions["target"].to_numpy(), predictions[column].to_numpy(), share
        )
        figure.add_trace(
            go.Scatter(
                x=share,
                y=captured,
                mode="lines",
                name=model,
                line={"color": MODEL_COLORS[model], "width": 3},
            )
        )
    figure.update_xaxes(title="Share of applications reviewed, highest PD first", tickformat=".0%", range=[0, 1])
    figure.update_yaxes(title="Share of defaults captured", tickformat=".0%", range=[0, 1])
    figure.update_layout(title="Cumulative gains")
    st.plotly_chart(style_figure(figure, 380), width="stretch", alt="Cumulative share of charge-offs by highest risk first")
    st.caption("Between score thresholds the curve assumes proportional sampling within a tie.")


def render_fairness(artifacts: dict[str, object]) -> None:
    segments = artifacts["segments"]
    fairness = artifacts["fairness"]
    drift = artifacts["drift"]

    st.markdown("## Segment access")
    st.caption("Fixed 70% benchmark · Use Policy lab to inspect a different scenario.")
    st.markdown(
        "<div class='rb-warn'>The SBA file has no applicant race, sex, or age. This is an access "
        "and outcome audit across business segments, not a protected-class disparate-impact test.</div>",
        unsafe_allow_html=True,
    )
    st.write("")

    st.markdown("### Approval ratio by segment")
    display = fairness.copy()
    display.columns = ["Segment", "Lowest-approval group", "Highest-approval group", "Ratio"]
    st.dataframe(
        display.style.format({"Ratio": "{:.2f}"}),
        width="stretch",
        hide_index=True,
    )

    segment = st.selectbox(
        "Inspect a segment",
        ["term_band", "business_age", "sector", "region", "amount_band"],
        index=0,
    )
    st.plotly_chart(build_segments(segments, segment), width="stretch")
    table = segments[segments["segment"] == segment].sort_values("approval_rate")
    st.dataframe(
        table[["group", "n", "share", "approval_rate", "bad_rate", "avg_pd", "el_rate", "observed_expected"]]
        .rename(
            columns={
                "group": "Group",
                "n": "Applications",
                "share": "Share",
                "approval_rate": "Approval",
                "bad_rate": "Bad rate",
                "avg_pd": "Avg PD",
                "el_rate": "EL rate",
                "observed_expected": "Observed / expected",
            }
        )
        .style.format(
            {
                "Applications": "{:,}",
                "Share": "{:.1%}",
                "Approval": "{:.1%}",
                "Bad rate": "{:.2%}",
                "Avg PD": "{:.2%}",
                "EL rate": "{:.2%}",
                "Observed / expected": "{:.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    if segment == "term_band":
        st.info(
            "The benchmark approves about 4% of loans lasting up to three years and "
            "88% of loans lasting five to seven years. In Policy lab, select Segment access "
            "to see how many loans in each group would reach a reviewer."
        )

    st.markdown("### Stability")
    st.plotly_chart(build_drift(drift), width="stretch")
    st.caption(
        "Feature drift is material even though the score distribution is stable. Monitor both; "
        "score stability is not the same as feature stability."
    )


def render_method(artifacts: dict[str, object]) -> None:
    metadata = artifacts["metadata"]

    st.markdown("## Method and data")
    st.caption("A public benchmark, a reproducible pipeline, and an explicit decision layer.")

    st.markdown("### Data")
    st.markdown(
        f"""
        **Source:** U.S. Small Business Administration, 7(a) FOIA extract
        ([data.sba.gov]({metadata['source_url']})), as of 2026-09-30.

        **Panel:** {metadata['rows']:,} resolved loans (PIF or CHGOFF) approved FY2010-2016.
        Active `EXEMPT` loans and cancelled commitments are excluded, which can bias the default rate.

        **Target:** `CHGOFF` within the observed performance window versus `PIF`. This is a
        resolved-loan proxy for credit default, not a 90+ days-past-due definition.
        """
    )

    split = pd.DataFrame(
        [
            ["Train", f"FY{metadata['train_fy'][0]}-{metadata['train_fy'][1]}", f"{metadata['train_rows']:,}"],
            ["Validation (calibration)", "FY2014 (50%)", f"{metadata['validation_calibration_rows']:,}"],
            ["Validation (policy)", "FY2014 (50%)", f"{metadata['validation_policy_rows']:,}"],
            ["Test", f"FY{metadata['test_fy'][0]}-{metadata['test_fy'][1]}", f"{metadata['test_rows']:,}"],
        ],
        columns=["Split", "Fiscal years", "Rows"],
    )
    st.dataframe(split, width="stretch", hide_index=True)

    st.markdown("### Models")
    st.markdown(
        """
        - **Scorecard:** quantile WOE bins + logistic regression; selected by IV; per-applicant
          reason codes from the log-odds contributions. This is the interpretable benchmark.
        - **Gradient boosting:** histogram gradient boosting with one-hot categorical encoding;
          isotonic calibration on half of the FY2014 validation cohort. This is the champion.
        - **Champion selection:** validation AUC only. The test set is never used for fitting,
          calibration, or model selection.
        - **Policy:** the 70% approval cutoff is selected on the validation policy half and applied
          unchanged to the test set. Realized test approval can drift from the target.
        """
    )

    st.markdown("### Economics")
    st.markdown(
        f"""
        - Gross LGD: **{metadata['lgd']:.0%}**; the SBA guarantee is a separate lender-view sensitivity,
          not silently netted out of PD.
        - Funding **4%/yr**, servicing **1%/yr**, origination fee **1%**, fixed cost **$500/loan**,
          average balance **55%** of approval.
        - Profit is a modeled lifetime quantity, not audited savings. The approval/bad-rate frontier
          is the decision surface if finance disagrees.
        """
    )

    st.markdown("### Limitations")
    st.markdown(
        """
        - **US SBA, not Chinese SME data.** The method transfers; the coefficients do not. A China
          pilot needs tax invoices, marketplace GMV, payment flows, logistics activity, and a lawful
          protected-attribute audit.
        - **No reject inference.** Only approved loans are observed; the model inherits the lender's
          prior selection.
        - **Resolved-loan selection.** Active loans are excluded, which can bias the default rate for
          later vintages.
        - **Term is a product variable.** Short-term loans default far more often; term is known at
          approval but proxies for loan purpose and lender process, which the file does not contain.
        - **No protected attributes.** The fairness section is an access/outcome audit, not a
          disparate-impact compliance test.
        """
    )

    st.markdown("### Reproduce")
    st.code(
        "$env:PYTHONPATH='src'\n"
        "python -m riskbridge.data.load --config configs/base.yaml --force\n"
        "python -m riskbridge.pipeline --config configs/base.yaml\n"
        "python -m riskbridge.reporting --config configs/base.yaml\n"
        "python -m streamlit run src/riskbridge/app.py",
        language="powershell",
    )


def main() -> None:
    st.sidebar.markdown("## RiskBridge")
    st.sidebar.caption("SME credit risk and decision engine")
    st.sidebar.markdown(
        "A calibrated PD model, a cutoff policy, expected loss, reason codes, and an access audit "
        "on a public SBA 7(a) benchmark."
    )
    page = st.sidebar.radio(
        "View",
        ["Executive", "Policy lab", "Model quality", "Segment access", "Method & data"],
        key="view",
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Status:** portfolio build v0.2  \n"
        "**Data:** SBA 7(a) FOIA, as of 2026-09-30  \n"
        "**Test:** FY2015-16, out of time  \n"
        "**Not:** a production credit decision system"
    )

    try:
        manifest = REPORTS / "run_metadata.json"
        artifacts = load_artifacts(str(ROOT), manifest.stat().st_mtime_ns if manifest.exists() else 0)
    except FileNotFoundError as error:
        st.error(str(error))
        st.code(
            "$env:PYTHONPATH='src'\n"
            "python -m riskbridge.pipeline --config configs/base.yaml",
            language="powershell",
        )
        return

    if page == "Executive":
        render_executive(artifacts)
    elif page == "Policy lab":
        render_policy_lab(artifacts, MODEL_COLUMNS, ROOT)
    elif page == "Model quality":
        render_quality(artifacts)
    elif page == "Segment access":
        render_fairness(artifacts)
    else:
        render_method(artifacts)


if __name__ == "__main__":
    main()
