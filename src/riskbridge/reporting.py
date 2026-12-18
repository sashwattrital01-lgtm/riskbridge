"""Generate static figures and an executive PDF from RiskBridge artifacts.

Usage:
    python -m riskbridge.reporting --config configs/base.yaml

The pipeline is the source of truth. This module only reads ``reports/*`` and
renders the same numbers into charts and a PDF. If a chart and the pipeline
disagree, the pipeline is right.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sklearn.metrics import roc_auc_score, roc_curve

from riskbridge.config import Config
from riskbridge.decision.review import ROUTES, ReviewBand, segment_impact
from riskbridge.models.metrics import cumulative_gains

TEAL = "#0F766E"
TEAL_LIGHT = "#5EEAD4"
TEAL_PALE = "#F0FDFA"
INK = "#0F172A"
SLATE = "#64748B"
SLATE_LIGHT = "#CBD5E1"
AMBER = "#D97706"
ROSE = "#BE123C"
GRID = "#E2E8F0"

SCORECARD = "Scorecard (WOE logistic)"
GBM = "Gradient boosting"
PRIMARY_POLICY = "Approval target: 70%"
MODEL_COLORS = {SCORECARD: AMBER, GBM: TEAL}
MODEL_COLUMNS = {SCORECARD: "pd_scorecard", GBM: "pd_gbm"}


def _load(config: Config) -> dict[str, object]:
    reports = config.reports_dir
    return {
        "predictions": pd.read_parquet(reports / "test_predictions.parquet"),
        "metrics": pd.read_csv(reports / "model_metrics.csv"),
        "policies": pd.read_csv(reports / "policy_metrics.csv"),
        # Preserve the original binary cutoffs when replaying tied scores.
        "review": pd.read_csv(
            reports / "review_metrics.csv",
            converters={"approve_through_pd": float, "review_through_pd": float},
        ).set_index("model"),
        "frontier": pd.read_csv(reports / "frontier.csv"),
        "segments": pd.read_csv(reports / "segment_metrics.csv"),
        "fairness": pd.read_csv(reports / "fairness_summary.csv"),
        "drift": pd.read_csv(reports / "psi.csv"),
        "metadata": json.loads((reports / "run_metadata.json").read_text(encoding="utf-8")),
    }


def _clean_axis(axis: plt.Axes, grid_axis: str = "y") -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color(SLATE_LIGHT)
    axis.spines["bottom"].set_color(SLATE_LIGHT)
    axis.grid(axis=grid_axis, color=GRID, linewidth=0.9)
    axis.set_axisbelow(True)


def _save(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _money(value: float) -> str:
    if value < 0:
        return "-" + _money(-value)
    if abs(value) >= 1e6:
        return f"${value / 1e6:,.2f}M"
    if abs(value) >= 1e3:
        return f"${value / 1e3:,.1f}K"
    return f"${value:,.0f}"


def make_discrimination(predictions: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12.4, 4.7), gridspec_kw={"wspace": 0.32})
    target = predictions["target"].to_numpy()

    axis = axes[0]
    for model, column in MODEL_COLUMNS.items():
        scores = predictions[column].to_numpy()
        fpr, tpr, _ = roc_curve(target, scores)
        auc = roc_auc_score(target, scores)
        axis.plot(fpr, tpr, color=MODEL_COLORS[model], linewidth=2.4, label=f"{model} · AUC {auc:.3f}")
    axis.plot([0, 1], [0, 1], color=SLATE_LIGHT, linestyle="--", linewidth=1.2)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title("Ranking quality", loc="left", fontsize=13, fontweight="bold")
    axis.legend(loc="lower right", frameon=False, fontsize=8)
    _clean_axis(axis, "both")

    axis = axes[1]
    for model, column in MODEL_COLUMNS.items():
        frame = pd.DataFrame({"p": predictions[column], "y": target})
        frame["bucket"] = pd.qcut(frame["p"], q=10, duplicates="drop")
        table = frame.groupby("bucket", observed=True).agg(
            predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")
        )
        axis.plot(
            table["predicted"],
            table["observed"],
            marker="o",
            markersize=5,
            color=MODEL_COLORS[model],
            linewidth=2.0,
            label=model,
        )
    limit = 1.0
    axis.plot([0, limit], [0, limit], color=SLATE_LIGHT, linestyle="--", linewidth=1.2)
    axis.set_xlim(0, limit)
    axis.set_ylim(0, limit)
    axis.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    axis.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    axis.set_xlabel("Mean predicted PD")
    axis.set_ylabel("Observed default rate")
    axis.set_title("Calibration · decile bins", loc="left", fontsize=13, fontweight="bold")
    axis.legend(loc="upper left", frameon=False, fontsize=8)
    _clean_axis(axis, "both")

    figure.suptitle(
        "Out-of-time test · FY2015-2016 · 103,271 resolved SBA 7(a) loans",
        x=0.01,
        y=1.02,
        ha="left",
        fontsize=10,
        color=SLATE,
    )
    _save(figure, path)


def make_policy_frontier(frontier: pd.DataFrame, policies: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), gridspec_kw={"wspace": 0.34})
    primary = policies[policies["policy"] == PRIMARY_POLICY].set_index("model")

    axis = axes[0]
    for model in (SCORECARD, GBM):
        frame = frontier[frontier["model"] == model].sort_values("approval_rate")
        axis.plot(
            frame["approval_rate"],
            frame["bad_rate"] * 100,
            color=MODEL_COLORS[model],
            linewidth=2.2,
            label=model,
        )
        point = primary.loc[model]
        axis.scatter(
            point["test_approval_rate"],
            point["test_bad_rate"] * 100,
            color=MODEL_COLORS[model],
            edgecolor="white",
            linewidth=1.2,
            s=70,
            zorder=4,
        )
        axis.annotate(
            f"{point['test_bad_rate'] * 100:.2f}% bad",
            (point["test_approval_rate"], point["test_bad_rate"] * 100),
            textcoords="offset points",
            xytext=(6, 8),
            fontsize=8,
            color=MODEL_COLORS[model],
        )
    axis.axvline(0.70, color=SLATE, linestyle="--", linewidth=1.2, label="70% target")
    axis.set_xlim(0.30, 1.0)
    axis.set_xlabel("Approval rate")
    axis.set_ylabel("Realized bad rate (%)")
    axis.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    axis.yaxis.set_major_formatter(mtick.FuncFormatter(lambda value, _: f"{value:.1f}%"))
    axis.set_title("Risk grows at the margin", loc="left", fontsize=13, fontweight="bold")
    axis.legend(loc="upper left", frameon=False, fontsize=8)
    _clean_axis(axis, "both")

    axis = axes[1]
    for model in (SCORECARD, GBM):
        frame = frontier[frontier["model"] == model].sort_values("approval_rate")
        axis.plot(
            frame["approval_rate"],
            frame["profit_per_loan"],
            color=MODEL_COLORS[model],
            linewidth=2.2,
            label=model,
        )
        point = primary.loc[model]
        axis.scatter(
            point["test_approval_rate"],
            point["test_profit_per_loan"],
            color=MODEL_COLORS[model],
            edgecolor="white",
            linewidth=1.2,
            s=70,
            zorder=4,
        )
        axis.annotate(
            _money(point["test_profit_per_loan"]),
            (point["test_approval_rate"], point["test_profit_per_loan"]),
            textcoords="offset points",
            xytext=(8, -18) if model == GBM else (-8, 14),
            ha="left" if model == GBM else "right",
            fontsize=8,
            color=MODEL_COLORS[model],
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )
    axis.axvline(0.70, color=SLATE, linestyle="--", linewidth=1.2, label="70% target")
    axis.set_xlim(0.30, 1.0)
    axis.set_xlabel("Approval rate")
    axis.set_ylabel("Modeled profit per approved loan")
    axis.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    axis.yaxis.set_major_formatter(mtick.FuncFormatter(lambda value, _: f"${value / 1000:,.0f}K"))
    axis.set_title("Profit is not monotone in volume", loc="left", fontsize=13, fontweight="bold")
    axis.legend(loc="upper left", frameon=False, fontsize=8)
    _clean_axis(axis, "both")

    figure.suptitle(
        "Policy frontier · cutoffs set on FY2014 validation, evaluated on FY2015-16 test",
        x=0.01,
        y=1.02,
        ha="left",
        fontsize=10,
        color=SLATE,
    )
    _save(figure, path)


def make_segment_gaps(segments: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12.4, 4.7), gridspec_kw={"wspace": 0.52})

    term = segments[segments["segment"] == "term_band"].sort_values("approval_rate")
    axis = axes[0]
    colors = [ROSE if value < 0.30 else AMBER if value < 0.70 else TEAL for value in term["approval_rate"]]
    bars = axis.barh(term["group"], term["approval_rate"], color=colors, height=0.62)
    for bar, value, n in zip(bars, term["approval_rate"], term["n"], strict=False):
        axis.text(
            value + 0.018,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1%}  (n={int(n):,})",
            va="center",
            fontsize=8,
            color=INK,
        )
    axis.set_xlim(0, 1.0)
    axis.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    axis.set_title("Term is the real access gate", loc="left", fontsize=13, fontweight="bold")
    axis.set_xlabel("Approval rate at the champion threshold")
    _clean_axis(axis, "x")

    age = segments[(segments["segment"] == "business_age") & (segments["n"] >= 500)].sort_values(
        "approval_rate"
    )
    axis = axes[1]
    colors = [TEAL if value >= 0.70 else AMBER for value in age["approval_rate"]]
    bars = axis.barh(age["group"], age["approval_rate"], color=colors, height=0.62)
    for bar, value, n in zip(bars, age["approval_rate"], age["n"], strict=False):
        axis.text(
            value + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1%}  (n={int(n):,})",
            va="center",
            fontsize=8,
            color=INK,
        )
    axis.set_xlim(0, 1.0)
    axis.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    axis.set_title("Business age is a smaller gap", loc="left", fontsize=13, fontweight="bold")
    axis.set_xlabel("Approval rate at the champion threshold")
    _clean_axis(axis, "x")

    figure.suptitle(
        "Access audit · not a protected-class test; the SBA file has no race, sex, or age",
        x=0.01,
        y=1.02,
        ha="left",
        fontsize=10,
        color=SLATE,
    )
    _save(figure, path)


def make_drift(drift: pd.DataFrame, path: Path) -> None:
    frame = drift.sort_values("psi", ascending=True).copy()
    palette = {"stable": TEAL, "monitor": AMBER, "shift": ROSE}
    colors = [palette.get(status, SLATE) for status in frame["status"]]
    figure, axis = plt.subplots(figsize=(9.4, 6.0))
    bars = axis.barh(frame["feature"], frame["psi"], color=colors, height=0.62)
    for bar, value in zip(bars, frame["psi"], strict=False):
        axis.text(
            value + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            fontsize=8,
            color=INK,
        )
    axis.axvline(0.10, color=AMBER, linestyle="--", linewidth=1.2)
    axis.axvline(0.25, color=ROSE, linestyle="--", linewidth=1.2)
    axis.set_xlim(0, max(0.8, float(frame["psi"].max()) * 1.15))
    axis.set_title("Population stability · train FY2010-13 vs test FY2015-16", loc="left", fontsize=13, fontweight="bold")
    axis.set_xlabel("PSI (0.10 monitor, 0.25 shift)")
    _clean_axis(axis, "x")
    axis.legend(
        handles=[
            Patch(color=TEAL, label="Stable"),
            Patch(color=AMBER, label="Monitor"),
            Patch(color=ROSE, label="Shift"),
        ],
        frameon=False,
        loc="lower right",
        fontsize=8,
    )
    _save(figure, path)


def make_review_mix(predictions: pd.DataFrame, row: pd.Series, path: Path) -> None:
    """Explain how far the referral band reaches in each term segment."""
    band = ReviewBand(
        (int(row["approval_percentile"]), int(row["review_percentile"])),
        row["approve_through_pd"],
        row["review_through_pd"],
    )
    routes = band.route(predictions["pd_champion"].to_numpy())
    table = segment_impact(predictions, routes, "term_band").set_index("group")
    table = table.reindex(predictions["term_band"].cat.categories).dropna(subset=["loans"])
    figure, axis = plt.subplots(figsize=(11.2, 4.6))
    figure.subplots_adjust(top=0.71, left=0.13, right=0.71, bottom=0.09)
    figure.text(0.025, 0.93, "RISKBRIDGE    /    SME CREDIT POLICY", color=TEAL, weight="bold", size=9)
    figure.text(0.025, 0.837, "Which loans reach a reviewer?", color=INK, weight="bold", size=19)
    figure.text(
        0.025, 0.766,
        f"{row.name}   ·   {len(predictions):,} resolved loans   ·   "
        f"Auto-approve through {band.approve_through:.4%} PD   ·   Review through {band.review_through:.4%}",
        color=SLATE, size=10,
    )
    fields = ["approval_rate", "review_rate", "decline_rate"]
    palette = [TEAL, "#E7A637", "#CBD5E1"]
    left = np.zeros(len(table))
    for field, color, label, title, pos in zip(
        fields, palette, ROUTES, ["Auto", "Review", "Decline"], [1.09, 1.22, 1.35], strict=True
    ):
        axis.barh(table.index, table[field], height=0.55, left=left, color=color, label=label)
        left += table[field].to_numpy()
        axis.text(pos, 1.015, title, transform=axis.transAxes, ha="center", fontsize=9, weight="bold", color=INK)
        for i, value in enumerate(table[field]):
            axis.text(pos, i, f"{value:.1%}", ha="center", va="center", fontsize=10, color=INK,
                      weight="bold" if field == "review_rate" else "normal")
    axis.invert_yaxis()
    axis.set_xlim(0, 1)
    axis.set_xticks([])
    axis.tick_params(axis="y", length=0, pad=8, labelcolor=INK)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.legend(loc="upper left", bbox_to_anchor=(-0.02, 0.035), ncol=3, frameon=False, fontsize=9)
    _save(figure, path)


def make_cumulative_gains(predictions: pd.DataFrame, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(9.4, 5.4))
    target = predictions["target"].to_numpy()
    share = np.linspace(0.0, 1.0, 201)
    axis.plot([0, 1], [0, 1], color=SLATE_LIGHT, linestyle="--", linewidth=1.2, label="Random")
    for model, column in MODEL_COLUMNS.items():
        values = cumulative_gains(target, predictions[column].to_numpy(), share)
        axis.plot(share, values, color=MODEL_COLORS[model], linewidth=2.4, label=model)
        at_twenty = np.interp(0.20, share, values)
        axis.scatter([0.20], [at_twenty], color=MODEL_COLORS[model], s=55, zorder=4)
        axis.annotate(
            f"{at_twenty:.0%}",
            (0.20, at_twenty),
            textcoords="offset points",
            xytext=(10, 8) if model == GBM else (10, -18),
            fontsize=8,
            color=MODEL_COLORS[model],
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    axis.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    axis.set_xlabel("Share of applications reviewed, highest PD first")
    axis.set_ylabel("Share of defaults captured")
    axis.set_title("Cumulative gains · the champion finds defaults earlier", loc="left", fontsize=13, fontweight="bold")
    axis.legend(loc="lower right", frameon=False, fontsize=8)
    _clean_axis(axis, "both")
    _save(figure, path)


def _pdf_styles() -> dict[str, ParagraphStyle]:
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="HeroKicker",
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#CCFBF1"),
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="HeroTitle",
            fontName="Helvetica-Bold",
            fontSize=26,
            leading=29,
            textColor=colors.white,
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            name="HeroSub",
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#D1FAE5"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="KickerDark",
            fontName="Helvetica-Bold",
            fontSize=8.5,
            leading=11,
            textColor=colors.HexColor(TEAL),
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Section",
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=16,
            textColor=colors.HexColor(TEAL),
            spaceBefore=10,
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Body",
            fontName="Helvetica",
            fontSize=9.3,
            leading=13,
            textColor=colors.HexColor(INK),
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodySmall",
            fontName="Helvetica",
            fontSize=8.5,
            leading=11.5,
            textColor=colors.HexColor(INK),
            spaceAfter=3,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BriefBullet",
            fontName="Helvetica",
            fontSize=8.8,
            leading=12,
            textColor=colors.HexColor(INK),
            leftIndent=10,
            bulletIndent=2,
            spaceAfter=3,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Callout",
            fontName="Helvetica",
            fontSize=8.7,
            leading=12,
            textColor=colors.HexColor("#134E4A"),
            backColor=colors.HexColor(TEAL_PALE),
            borderColor=colors.HexColor(TEAL_LIGHT),
            borderWidth=0.7,
            borderPadding=7,
            spaceBefore=4,
            spaceAfter=8,
        )
    )
    return styles


def _pdf_table(
    rows: list[list[str]],
    widths: list[float],
    *,
    header: bool = True,
    font_size: float = 8.0,
    align_right_from: int = 1,
) -> Table:
    table = Table(rows, colWidths=widths, hAlign="LEFT")
    style = [
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(INK)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(GRID)),
    ]
    if header:
        style += [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(TEAL)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ]
    for column in range(align_right_from, len(widths)):
        style.append(("ALIGN", (column, 0), (column, -1), "RIGHT"))
    table.setStyle(TableStyle(style))
    return table


def _pdf_image(path: Path, width: float) -> Image:
    from PIL import Image as PillowImage

    with PillowImage.open(path) as image:
        aspect = image.height / image.width
    return Image(str(path), width=width, height=width * aspect)


def _page_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor(GRID))
    canvas.setLineWidth(0.5)
    canvas.line(18 * mm, 14 * mm, A4[0] - 18 * mm, 14 * mm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor(SLATE))
    canvas.drawString(18 * mm, 9 * mm, "RiskBridge · modeled economics, not audited savings")
    canvas.drawRightString(A4[0] - 18 * mm, 9 * mm, f"{doc.page}")
    canvas.restoreState()


def make_executive_report(
    artifacts: dict[str, object],
    figures: dict[str, Path],
    output: Path,
) -> None:
    styles = _pdf_styles()
    metrics = artifacts["metrics"]
    policies = artifacts["policies"]
    segments = artifacts["segments"]
    fairness = artifacts["fairness"]
    drift = artifacts["drift"]
    metadata = artifacts["metadata"]
    assert isinstance(metrics, pd.DataFrame)
    assert isinstance(policies, pd.DataFrame)
    assert isinstance(segments, pd.DataFrame)
    assert isinstance(fairness, pd.DataFrame)
    assert isinstance(drift, pd.DataFrame)
    assert isinstance(metadata, dict)

    test = metrics[(metrics["split"] == "test") & (metrics["variant"] == "calibrated")].set_index("model")
    primary = policies[policies["policy"] == PRIMARY_POLICY].set_index("model")
    champion = metadata["champion"]
    challenger = SCORECARD if champion == GBM else GBM
    champ = primary.loc[champion]
    base = primary.loc[challenger]
    profit_policy = policies[policies["policy"] == "Profit max"].set_index("model")
    risk = policies[policies["policy"] == "Risk appetite: 5% bad rate"].set_index("model")
    budget = policies[policies["policy"] == "EL budget: 4%"].set_index("model")
    band = artifacts["review"].loc[champion]
    term = segments[segments["segment"] == "term_band"].sort_values("approval_rate")
    low_term, high_term = term.iloc[0], term.iloc[-1]
    term_ratio = low_term["approval_rate"] / max(high_term["approval_rate"], 1e-9)
    approval_delta = champ["test_approval_rate"] - base["test_approval_rate"]
    bad_delta = champ["test_bad_rate"] - base["test_bad_rate"]
    el_delta = champ["test_el_rate"] - base["test_el_rate"]
    profit_delta = champ["test_profit_per_loan"] - base["test_profit_per_loan"]

    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=14 * mm,
        bottomMargin=18 * mm,
        title="RiskBridge - Executive Report",
        author="RiskBridge Project",
        subject="SME credit risk and decision engine",
    )
    story: list = []

    header = Table(
        [
            [Paragraph("TSINGHUA IMIS · PORTFOLIO FLAGSHIP", styles["HeroKicker"])],
            [Paragraph("RiskBridge", styles["HeroTitle"])],
            [
                Paragraph(
                    "SME credit risk and decision engine: calibrated PD, expected loss, cutoff policy, "
                    "reason codes, and an access audit on a public loan book.",
                    styles["HeroSub"],
                )
            ],
        ],
        colWidths=[A4[0] - 36 * mm],
    )
    header.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(TEAL)),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (0, 0), 12),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 12),
            ]
        )
    )
    story.append(header)
    story.append(Spacer(1, 8))

    story.append(Paragraph("DECISION MEMO", styles["KickerDark"]))
    story.append(
        Paragraph(
            "At a <b>70% approval target</b>, the champion approves "
            f"<b>{champ['test_approval_rate']:.1%}</b> of an out-of-time FY2015-16 SBA 7(a) book "
            f"with a <b>{champ['test_bad_rate']:.2%}</b> realized bad rate and "
            f"<b>{champ['test_el_rate'] * 10_000:,.0f} bps</b> expected loss. The simpler scorecard "
            f"approves <b>{base['test_approval_rate']:.1%}</b> at <b>{base['test_bad_rate']:.2%}</b> "
            f"bad rate but earns <b>{_money(base['test_profit_per_loan'])}</b> per loan versus "
            f"<b>{_money(champ['test_profit_per_loan'])}</b> for the champion. "
            "These are simulated policies on loans that lenders previously funded.",
            styles["Body"],
        )
    )

    kpi_rows = [
        [
            "Approval rate",
            f"{champ['test_approval_rate']:.1%}",
            "Realized bad rate",
            f"{champ['test_bad_rate']:.2%}",
        ],
        [
            "Expected loss",
            f"{champ['test_el_rate'] * 10_000:,.0f} bps",
            "Profit / approved loan",
            _money(champ["test_profit_per_loan"]),
        ],
    ]
    kpi = Table(kpi_rows, colWidths=[40 * mm, 34 * mm, 44 * mm, 30 * mm], hAlign="LEFT")
    kpi.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (0, -1), 7.4),
                ("FONTSIZE", (2, 0), (2, -1), 7.4),
                ("FONTSIZE", (1, 0), (1, -1), 12),
                ("FONTSIZE", (3, 0), (3, -1), 12),
                ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor(SLATE)),
                ("TEXTCOLOR", (2, 0), (2, -1), colors.HexColor(SLATE)),
                ("TEXTCOLOR", (1, 0), (1, -1), colors.HexColor(TEAL)),
                ("TEXTCOLOR", (3, 0), (3, -1), colors.HexColor(TEAL)),
                ("FONTNAME", (1, 0), (1, -1), "Helvetica-Bold"),
                ("FONTNAME", (3, 0), (3, -1), "Helvetica-Bold"),
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(TEAL_PALE)),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor(TEAL_LIGHT)),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.white),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(kpi)
    story.append(Spacer(1, 7))

    story.append(Paragraph("1 · Model evidence", styles["Section"]))
    story.append(
        Paragraph(
            f"A WOE logistic scorecard is the interpretable baseline; a histogram gradient-boosted "
            f"model is the champion on validation AUC (<b>{metadata['validation_auc'][champion]:.3f}</b> "
            f"versus <b>{metadata['validation_auc'][challenger]:.3f}</b>). On the out-of-time test, "
            f"the champion's AUC is <b>{test.loc[champion, 'auc']:.3f}</b> with ECE "
            f"<b>{test.loc[champion, 'ece']:.4f}</b>, against <b>{test.loc[challenger, 'auc']:.3f}</b> "
            f"and <b>{test.loc[challenger, 'ece']:.4f}</b> for the scorecard. Calibration matters "
            "because the cutoff is applied to PD, not to a rank.",
            styles["Body"],
        )
    )
    metric_rows = [["Model", "AUC", "Gini", "KS", "Brier", "ECE", "Mean PD", "Observed"]]
    for name, row in test.iterrows():
        metric_rows.append(
            [
                name,
                f"{row['auc']:.3f}",
                f"{row['gini']:.3f}",
                f"{row['ks']:.3f}",
                f"{row['brier']:.4f}",
                f"{row['ece']:.4f}",
                f"{row['mean_pd']:.1%}",
                f"{row['observed_default_rate']:.1%}",
            ]
        )
    story.append(_pdf_table(metric_rows, [48 * mm, 16 * mm, 16 * mm, 15 * mm, 19 * mm, 17 * mm, 17 * mm, 19 * mm]))
    story.append(Spacer(1, 5))
    story.append(_pdf_image(figures["discrimination"], width=172 * mm))
    story.append(Spacer(1, 5))
    story.append(Paragraph("How to read this report", styles["Section"]))
    frame_rows = [
        ["Ranking", "Calibration", "Decision"],
        [f"AUC {test.loc[champion, 'auc']:.3f}", f"ECE {test.loc[champion, 'ece']:.2%}",
         f"{champ['test_approval_rate']:.1%} approved"],
        ["Separates defaults", "Probability scale", "Cutoff + product mix"],
    ]
    frame = Table(frame_rows, colWidths=[57 * mm, 57 * mm, 58 * mm], hAlign="LEFT")
    frame.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.4),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor(TEAL)),
                ("TEXTCOLOR", (0, 2), (-1, 2), colors.HexColor(SLATE)),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(TEAL)),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor(TEAL_PALE)),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor(TEAL_LIGHT)),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.white),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(frame)
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "AUC is necessary but not sufficient. The report evaluates the score at the cutoff, "
            "in dollars, and by segment. A model that wins on ranking can lose on profit, and a "
            "model that wins on profit can fail an inclusion mandate.",
            styles["Callout"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("2 · The policy tradeoff", styles["Section"]))
    story.append(
        Paragraph(
            f"At the primary 70% target, the champion approves <b>{champ['test_approval_rate']:.1%}</b> "
            f"versus <b>{base['test_approval_rate']:.1%}</b> for the scorecard. The extra "
            f"<b>{approval_delta * 100:+.1f} pp</b> comes with a <b>{bad_delta * 100:+.2f} pp</b> "
            f"bad-rate change and a <b>{el_delta * 10_000:+.0f} bps</b> expected-loss change, but "
            f"<b>{_money(abs(profit_delta))} less profit per loan</b>. At the profit-maximizing cutoff "
            f"the ranking reverses: {_money(profit_policy.loc[champion, 'test_profit_total'])} total "
            f"for the champion versus {_money(profit_policy.loc[challenger, 'test_profit_total'])} for "
            "the scorecard. There is no single best model without an objective.",
            styles["Body"],
        )
    )
    story.append(_pdf_image(figures["policy_frontier"], width=172 * mm))
    story.append(Spacer(1, 3))

    policy_rows = [["Policy", "Model", "Approval", "Bad rate", "EL rate", "Profit / loan"]]
    order = [PRIMARY_POLICY, "Risk appetite: 5% bad rate", "EL budget: 4%", "Profit max"]
    for policy in order:
        for model in (champion, challenger):
            row = policies[(policies["policy"] == policy) & (policies["model"] == model)].iloc[0]
            policy_rows.append(
                [
                    policy,
                    model,
                    f"{row['test_approval_rate']:.1%}",
                    f"{row['test_bad_rate']:.2%}",
                    f"{row['test_el_rate'] * 10_000:,.0f} bps",
                    _money(row["test_profit_per_loan"]),
                ]
            )
    story.append(_pdf_table(policy_rows, [46 * mm, 44 * mm, 20 * mm, 19 * mm, 19 * mm, 22 * mm], align_right_from=2))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "The <b>5% charge-off rule</b> keeps identical scores together. From validation to "
            f"test, gradient boosting moves from {risk.loc[GBM, 'validation_bad_rate']:.2%} to "
            f"{risk.loc[GBM, 'test_bad_rate']:.2%} and the scorecard moves from "
            f"{risk.loc[SCORECARD, 'validation_bad_rate']:.2%} to {risk.loc[SCORECARD, 'test_bad_rate']:.2%}. "
            f"With the <b>4% loss budget</b>, the champion reaches {budget.loc[champion, 'test_el_rate']:.3%} "
            "expected loss on test.",
            styles["BodySmall"],
        )
    )
    story.append(Paragraph("Policy reading", styles["Section"]))
    reading = [
        ["If the objective is...", "The operating point is...", "What it costs"],
        ["Access and volume", "70% approval target", "More approvals, lower profit per loan"],
        ["Strict risk control", "5% validation bad rate", "Near-full approval; drift can breach the target"],
        ["Modeled profit", "Profit-max cutoff", "More exposure to assumed costs and loss rates"],
    ]
    story.append(_pdf_table(reading, [42 * mm, 50 * mm, 72 * mm], align_right_from=99))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            f"<b>Manual review scenario.</b> With validation percentiles "
            f"{int(band['approval_percentile'])} and {int(band['review_percentile'])}, "
            f"{int(band['auto_approved']):,} loans pass automatically, {int(band['pending']):,} "
            f"enter review and {int(band['declined']):,} fall above the review ceiling. "
            "Pending loans contribute no modeled loan profit or loss. Reviewer outcomes are unknown.",
            styles["Callout"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("3 · Access audit", styles["Section"]))
    story.append(
        Paragraph(
            "The SBA file has no applicant race, sex, or age. This is an <b>access and outcome audit "
            "across business segments</b>, not a protected-class disparate-impact test. The largest "
            f"gap is by term: loans of <b>{low_term['group']}</b> are approved at "
            f"<b>{low_term['approval_rate']:.1%}</b>, versus <b>{high_term['approval_rate']:.1%}</b> "
            f"for <b>{high_term['group']}</b> loans ({1 / max(term_ratio, 1e-9):.0f}x). "
            "The low approval rate for short terms warrants a separate product review.",
            styles["Body"],
        )
    )
    story.append(_pdf_image(figures["segment_gaps"], width=172 * mm))
    story.append(Spacer(1, 3))

    audit_rows = [["Segment", "Lowest-approval group", "Highest-approval group", "Ratio"]]
    for _, row in fairness.iterrows():
        audit_rows.append(
            [
                str(row["segment"]).replace("_", " ").capitalize(),
                str(row["min_group"]),
                str(row["max_group"]),
                f"{row['disparate_impact_ratio']:.2f}",
            ]
        )
    story.append(_pdf_table(audit_rows, [40 * mm, 56 * mm, 58 * mm, 18 * mm], align_right_from=3))
    story.append(Spacer(1, 4))
    term_rows = [["Term band", "Applications", "Approval", "Bad rate", "EL rate"]]
    for _, row in term.sort_values("approval_rate", ascending=False).iterrows():
        term_rows.append(
            [
                str(row["group"]),
                f"{int(row['n']):,}",
                f"{row['approval_rate']:.1%}",
                f"{row['bad_rate']:.2%}",
                f"{row['el_rate'] * 10_000:,.0f} bps",
            ]
        )
    story.append(_pdf_table(term_rows, [40 * mm, 34 * mm, 30 * mm, 30 * mm, 30 * mm]))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "<b>What this audit can support:</b> a conversation about which products the policy "
            "serves, whether the decline of short-term loans is intentional, and whether segment-level "
            "targets are needed. <b>What it cannot support:</b> any claim about race, sex, age, or "
            "other protected attributes. A China pilot needs lawful protected-attribute data and a "
            "separate fair-lending review.",
            styles["Callout"],
        )
    )

    story.append(Paragraph("Policy options for the term gap", styles["Section"]))
    options = [
        ["Option", "What it does", "Cost / risk"],
        ["Raise the PD cutoff", "Admits more loans across segments", "May increase charge-offs and expected loss"],
        ["Segment-level target", "Sets a separate term-band appetite", "Needs product-level risk pricing"],
        ["Product redesign", "Collateral, guarantee, or term extension", "Slower; changes the product, not the model"],
    ]
    story.append(_pdf_table(options, [42 * mm, 58 * mm, 64 * mm], align_right_from=99))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "A low approval rate alone cannot establish whether short-term lending is viable. "
            "Review costs, loss severity and product terms separately before changing the cutoff.",
            styles["BodySmall"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("4 · Stability and caveats", styles["Section"]))
    story.append(
        Paragraph(
            "Feature drift is material even though the score distribution is stable. "
            f"PSI is <b>{drift.loc[drift['feature'] == 'processing_method', 'psi'].iloc[0]:.2f}</b> for "
            f"processing method and <b>{drift.loc[drift['feature'] == 'guarantee_ratio', 'psi'].iloc[0]:.2f}</b> "
            "for the guarantee ratio between train and test; the champion score PSI is only "
            f"<b>{drift.loc[drift['feature'] == 'model_score', 'psi'].iloc[0]:.3f}</b>. Score stability "
            "is not the same as feature stability. Monitor both.",
            styles["Body"],
        )
    )
    story.append(_pdf_image(figures["drift"], width=158 * mm))
    story.append(Spacer(1, 3))

    caveats = [
        "<b>US SBA, not Chinese SME data.</b> The method transfers; the coefficients do not. A China "
        "pilot needs tax invoices, marketplace GMV, payment flows, and a lawful protected-attribute audit.",
        "<b>Resolved-loan selection.</b> Only PIF and CHGOFF loans enter the panel. Active EXEMPT loans "
        "are excluded, which can bias the default rate, especially for later vintages.",
        "<b>No reject inference.</b> Only approved loans are observed. A production model must account "
        "for the lender's prior selection.",
        "<b>LGD is a constant.</b> The modeled LGD is 70% gross. Realized workout recoveries and the SBA "
        "guarantee are reported separately, not netted into PD.",
        "<b>Profit is a model.</b> Funding, servicing, fee, average-balance, and fixed-cost assumptions "
        "are explicit but not audited. Use the approval/bad-rate frontier if finance disagrees.",
    ]
    for caveat in caveats:
        story.append(Paragraph(caveat, styles["BriefBullet"], bulletText="•"))

    story.append(Paragraph("Economic assumptions", styles["Section"]))
    assumptions = [
        ["Assumption", "Value", "Why it matters"],
        ["Gross LGD", "70%", "Matches the observed clipped mean; guarantee is a separate sensitivity"],
        ["Funding cost", "4% / year", "Higher funding compresses the interest margin"],
        ["Servicing cost", "1% / year", "Covers collection and account administration"],
        ["Origination fee", "1% of approval", "Up-front revenue, not a proxy for lifetime margin"],
        ["Fixed cost", "$500 / loan", "Underwriting and onboarding cost"],
        ["Average balance", "55% of approval", "Loans amortize; interest is not earned on full principal"],
    ]
    story.append(_pdf_table(assumptions, [38 * mm, 34 * mm, 92 * mm], align_right_from=99))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "These are planning assumptions, not audited unit economics. The approval/bad-rate "
            "frontier is the decision surface if finance disagrees with the profit model.",
            styles["Callout"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("5 · What would change the decision", styles["Section"]))
    story.append(
        Paragraph(
            "A shadow pilot could measure workload, reviewer decisions and segment access "
            "while the lender keeps its existing decision process.",
            styles["Body"],
        )
    )
    pilot = [
        "<b>Weeks 1-4, shadow mode:</b> score new applications, log approve/decline recommendations, "
        "and do not change credit decisions. Capture override reasons and segment mix.",
        "<b>Weeks 5-12, champion-challenger:</b> compare the scorecard and GBM at the same 70% target, "
        "with pre-registered approval, bad-rate, EL, and profit-per-loan metrics. Re-anchor the cutoff "
        "monthly to control calibration drift.",
        "<b>Manual review.</b> Log the time, disposition and cost of every referral. Compare "
        "short-term access before and after review, keeping unresolved cases separate.",
        "<b>Model risk:</b> add reject inference, monitor PSI monthly, and document the LGD and profit "
        "assumptions with finance before any capital decision.",
        "<b>China transfer:</b> rebuild the feature set on tax invoices, marketplace GMV, payment "
        "flows, logistics activity, and firmographics; validate on a lender's own vintage before "
        "comparing to the SBA benchmark.",
    ]
    for bullet in pilot:
        story.append(Paragraph(bullet, styles["BriefBullet"], bulletText="•"))

    story.append(Paragraph("12-week pilot plan", styles["Section"]))
    timeline = [
        ["Phase", "Weeks", "Deliverable", "Exit criterion"],
        ["Shadow", "1-4", "Score log and override reasons", "No decision change; data QA"],
        ["Champion-challenger", "5-8", "Same-target, pre-registered comparison", "No material segment deterioration"],
        ["Policy review", "9-12", "Check workload, calibration and mix", "Approval and bad rate inside appetite"],
    ]
    story.append(_pdf_table(timeline, [30 * mm, 18 * mm, 68 * mm, 50 * mm], align_right_from=99))
    story.append(Spacer(1, 4))

    story.append(Paragraph("Proposed monitoring thresholds", styles["Section"]))
    monitoring = [
        ["Metric", "Green", "Amber", "Red"],
        ["Score PSI", "< 0.10", "0.10-0.25", "> 0.25"],
        ["Calibration ECE", "< 0.01", "0.01-0.02", "> 0.02"],
        ["Approval vs target", "within 2 pp", "2-5 pp", "> 5 pp"],
        ["Bad rate vs appetite", "within 0.5 pp", "0.5-1.0 pp", "> 1.0 pp"],
    ]
    story.append(_pdf_table(monitoring, [48 * mm, 38 * mm, 38 * mm, 38 * mm]))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "These are monitoring triggers, not performance claims. They should be agreed with "
            "credit risk and model risk before the pilot starts, and reviewed after each vintage.",
            styles["Callout"],
        )
    )

    story.append(Paragraph("6 · Reproduce", styles["Section"]))
    story.append(
        Paragraph(
            "With the package installed, run these commands from the repository root. "
            "The first uses the included loan panel and requires no download.<br/>"
            "<font name='Courier'>python -m riskbridge.pipeline --config configs/base.yaml<br/>"
            "python -m riskbridge.reporting --config configs/base.yaml<br/>"
            "python -m streamlit run src/riskbridge/app.py</font>",
            styles["BodySmall"],
        )
    )
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "Prepared as a portfolio case study for Tsinghua University's IMIS program. "
            "The benchmark uses historical U.S. SBA loans. All dollar outcomes are modeled.",
            styles["BodySmall"],
        )
    )

    doc.build(story, onFirstPage=_page_footer, onLaterPages=_page_footer)


def generate(config: Config) -> dict[str, Path]:
    artifacts = _load(config)
    figures_dir = config.reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "discrimination": figures_dir / "discrimination.png",
        "policy_frontier": figures_dir / "policy_frontier.png",
        "segment_gaps": figures_dir / "segment_gaps.png",
        "drift": figures_dir / "drift.png",
        "gains": figures_dir / "cumulative_gains.png",
        "review_mix": figures_dir / "review_mix.png",
    }
    make_discrimination(artifacts["predictions"], figures["discrimination"])
    make_policy_frontier(artifacts["frontier"], artifacts["policies"], figures["policy_frontier"])
    make_segment_gaps(artifacts["segments"], figures["segment_gaps"])
    make_drift(artifacts["drift"], figures["drift"])
    make_cumulative_gains(artifacts["predictions"], figures["gains"])
    make_review_mix(artifacts["predictions"], artifacts["review"].loc[artifacts["metadata"]["champion"]], figures["review_mix"])
    report_path = config.reports_dir / "executive_report.pdf"
    make_executive_report(artifacts, figures, report_path)
    return {**figures, "report": report_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate static figures and the executive report.")
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    config = Config.load(args.config)
    outputs = generate(config)
    print("Generated:")
    for name, path in outputs.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
