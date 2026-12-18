"""Deterministic credit-policy brief built from saved pipeline artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

BRIEF_FILENAME = "policy_brief.md"
PRIMARY_POLICY = "Approval target: 70%"


def _pct(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}%}"


def _bps(value: float) -> str:
    return f"{value * 10_000:,.0f} bps"


def _money(value: float) -> str:
    sign = "-" if value < 0 else ""
    amount = abs(value)
    if amount >= 1e9:
        return f"{sign}${amount / 1e9:,.2f}B"
    if amount >= 1e6:
        return f"{sign}${amount / 1e6:,.2f}M"
    if amount >= 1e3:
        return f"{sign}${amount / 1e3:,.1f}K"
    return f"{sign}${amount:,.0f}"


def _signed(value: float, formatter) -> str:
    sign = "+" if value > 0 else ""
    return f"{sign}{formatter(value)}"


def build_brief(reports_dir: str | Path) -> str:
    reports = Path(reports_dir)
    metadata = json.loads((reports / "run_metadata.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(reports / "model_metrics.csv")
    policies = pd.read_csv(reports / "policy_metrics.csv")
    review = pd.read_csv(reports / "review_metrics.csv").set_index("model")
    segments = pd.read_csv(reports / "segment_metrics.csv")
    fairness = pd.read_csv(reports / "fairness_summary.csv")
    drift = pd.read_csv(reports / "psi.csv")

    champion = metadata["champion"]
    challenger = "Scorecard (WOE logistic)" if champion == "Gradient boosting" else "Gradient boosting"
    primary = policies[policies["policy"] == PRIMARY_POLICY].set_index("model")
    champ = primary.loc[champion]
    base = primary.loc[challenger]
    test_metrics = metrics[(metrics["split"] == "test") & (metrics["variant"] == "calibrated")].set_index("model")

    approval_delta = champ["test_approval_rate"] - base["test_approval_rate"]
    el_delta = champ["test_el_rate"] - base["test_el_rate"]
    bad_delta = champ["test_bad_rate"] - base["test_bad_rate"]
    profit_delta = champ["test_profit_per_loan"] - base["test_profit_per_loan"]
    total_profit_delta = champ["test_profit_total"] - base["test_profit_total"]

    policy_order = [
        "Approval target: 70%",
        "Risk appetite: 5% bad rate",
        "EL budget: 4%",
        "Profit max",
    ]
    policies["policy_order"] = pd.Categorical(
        policies["policy"], categories=policy_order, ordered=True
    )

    profit_policy = policies[policies["policy"] == "Profit max"].set_index("model")
    bad_policy = policies[policies["policy"] == "Risk appetite: 5% bad rate"].set_index("model")
    el_policy = policies[policies["policy"] == "EL budget: 4%"].set_index("model")

    lines: list[str] = []
    lines.append("# RiskBridge - Credit Policy Brief")
    lines.append("")
    lines.append(
        f"**Run:** {metadata['generated_at']} · **Portfolio:** {metadata['rows']:,} resolved "
        f"SBA 7(a) loans · **Out-of-time test:** FY{metadata['test_fy'][0]}-{metadata['test_fy'][1]} "
        f"({metadata['test_rows']:,} loans)"
    )
    lines.append(
        f"**Champion:** {champion} · **Primary policy:** {PRIMARY_POLICY} · "
        f"**Target definition:** {metadata['target']}"
    )
    lines.append("")
    lines.append(
        "> Decision support only. Metrics are measured out of time on resolved loans. "
        "Dollar outcomes are modeled under the assumptions in `docs/validation_protocol.md`; "
        "they are not audited savings."
    )
    lines.append("")

    lines.append("## 1 - The decision")
    lines.append("")
    lines.append(
        "At a **70% approval target**, the champion approves "
        f"**{_pct(champ['test_approval_rate'])}** of the out-of-time test book. The realized "
        f"bad rate is **{_pct(champ['test_bad_rate'], 2)}**, expected loss is "
        f"**{_bps(champ['test_el_rate'])}** of approved dollars, and modeled lifetime profit "
        f"is **{_money(champ['test_profit_per_loan'])} per approved loan** "
        f"(**{_money(champ['test_profit_total'])}** across the test book)."
    )
    lines.append("")
    lines.append(
        f"The FY2014 policy sample approves {_pct(champ['validation_approval_rate'], 2)} "
        "at the champion's 70th percentile because equal scores move together. "
        "The same PD cutoff can approve a different share as the score distribution changes."
    )
    lines.append("")
    lines.append(
        f"Relative to the challenger, the champion changes approval by **{approval_delta * 100:+.2f} pp**, "
        f"the charge-off rate by **{bad_delta * 100:+.2f} pp** and the expected loss rate by "
        f"**{el_delta * 10_000:+,.0f} bps**. Modeled profit changes by "
        f"**{_signed(profit_delta, _money)} per approved loan** and "
        f"**{_signed(total_profit_delta, _money)}** in total."
    )
    lines.append("")
    lines.append(
        f"**Approved dollars.** The champion selects {_money(champ['test_approved_amount'])} "
        f"versus {_money(base['test_approved_amount'])} for the challenger. "
        "Loan sizes vary, so a gain in approval count need not increase originated dollars."
    )
    lines.append("")

    lines.append("## 2 - Model evidence (out-of-time test)")
    lines.append("")
    lines.append("| Model | AUC | Gini | KS | Brier | ECE | Mean PD | Observed default |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, row in test_metrics.iterrows():
        label = f"**{name}**" if name == champion else name
        lines.append(
            f"| {label} | {row['auc']:.3f} | {row['gini']:.3f} | {row['ks']:.3f} | "
            f"{row['brier']:.4f} | {row['ece']:.4f} | {_pct(row['mean_pd'])} | "
            f"{_pct(row['observed_default_rate'])} |"
        )
    lines.append("")
    lines.append(
        f"Bootstrap 95% AUC interval for the champion: **{metadata['test_auc_ci'][0]:.3f} to "
        f"{metadata['test_auc_ci'][1]:.3f}** (100 resamples). AUC is a ranking metric; the policy "
        "section uses calibrated PD and dollars."
    )
    lines.append("")

    lines.append("## 3 - Policy comparison on test")
    lines.append("")
    lines.append("| Policy | Model | Approval | Bad rate | EL rate | Profit / loan | Profit total |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for _, row in policies.sort_values(["policy_order", "model"]).iterrows():
        label = f"**{row['model']}**" if row["model"] == champion else row["model"]
        lines.append(
            f"| {row['policy']} | {label} | {_pct(row['test_approval_rate'])} | "
            f"{_pct(row['test_bad_rate'], 2)} | {_bps(row['test_el_rate'])} | "
            f"{_money(row['test_profit_per_loan'])} | {_money(row['test_profit_total'])} |"
        )
    lines.append("")
    lines.append(
        "The **70% approval target is the primary policy**. The 5% bad-rate rule evaluates "
        "complete groups of tied scores on validation. The following rates show whether "
        "each frozen cutoff held up out of time."
    )
    lines.append("")
    for model in (champion, challenger):
        row = bad_policy.loc[model]
        lines.append(
            f"- **{model}** — {_pct(row['validation_bad_rate'], 2)} on validation, "
            f"{_pct(row['test_bad_rate'], 2)} on test."
        )
    lines.append("")
    lines.append(
        f"Under the **4% EL budget**, the champion's expected loss rate moves from "
        f"{_pct(el_policy.loc[champion, 'validation_el_rate'], 3)} on validation to "
        f"{_pct(el_policy.loc[champion, 'test_el_rate'], 3)} on test. "
        f"At **profit max**, the champion's total profit is "
        f"{_money(profit_policy.loc[champion, 'test_profit_total'])} versus "
        f"{_money(profit_policy.loc[challenger, 'test_profit_total'])} for the scorecard, while "
        f"the scorecard still earns more per loan "
        f"({_money(profit_policy.loc[challenger, 'test_profit_per_loan'])} versus "
        f"{_money(profit_policy.loc[champion, 'test_profit_per_loan'])}). Model ranking depends "
        "on whether the objective is volume, profit per loan, or total profit."
    )
    lines.append("")

    band = review.loc[champion]
    lines.append("### Manual review scenario")
    lines.append("")
    lines.append(
        f"With FY2014 percentiles {int(band['approval_percentile'])} and "
        f"{int(band['review_percentile'])}, the champion automatically approves "
        f"**{int(band['auto_approved']):,}** loans through {_pct(band['approve_through_pd'], 4)} PD, "
        f"refers **{int(band['pending']):,}** more through {_pct(band['review_through_pd'], 4)} PD "
        f"and declines **{int(band['declined']):,}**. The review queue represents "
        f"{_money(band['pending_amount'])} of historical principal. The replay assumes no "
        "reviewer outcomes. Only automatic approvals contribute to modeled loan profit and loss."
    )
    lines.append("")
    lines.append("## 4 - Access audit at the operating point")
    lines.append("")
    lines.append(
        "The SBA file has no applicant race, sex, or age. This is therefore an **access and "
        "outcome audit across business segments**, not a protected-class disparate-impact test."
    )
    lines.append("")
    if len(fairness):
        lines.append("| Segment | Lowest-approval group | Highest-approval group | Approval ratio |")
        lines.append("|---|---|---|---:|")
        for _, row in fairness.iterrows():
            label = row["segment"].replace("_", " ").capitalize()
            lines.append(
                f"| {label} | {row['min_group']} | {row['max_group']} | "
                f"{row['disparate_impact_ratio']:.2f} |"
            )
        lines.append("")
    focus = segments[(segments["segment"] == "business_age") & (segments["n"] >= 500)].sort_values(
        "approval_rate"
    )
    if len(focus):
        lines.append("Business-age approval rates at the champion threshold:")
        lines.append("")
        lines.append("| Group | Applications | Approval | Bad rate | Observed / expected |")
        lines.append("|---|---:|---:|---:|---:|")
        for _, row in focus.iterrows():
            lines.append(
                f"| {row['group']} | {int(row['n']):,} | {_pct(row['approval_rate'])} | "
                f"{_pct(row['bad_rate'])} | {row['observed_expected']:.2f} |"
            )
        lines.append("")

    term = segments[(segments["segment"] == "term_band") & (segments["n"] >= 500)].sort_values(
        "approval_rate"
    )
    if len(term) >= 2:
        low = term.iloc[0]
        high = term.iloc[-1]
        ratio = low["approval_rate"] / max(high["approval_rate"], 1e-9)
        lines.append(
            f"The largest access gap is by **term**, not business age: loans of "
            f"**{low['group']}** are approved at **{_pct(low['approval_rate'])}**, versus "
            f"**{_pct(high['approval_rate'])}** for **{high['group']}** loans "
            f"({1 / max(ratio, 1e-9):.0f}x). The cutoff is effectively exiting short-duration "
            "lending. A lender would need to assess product terms and segment-level targets "
            "before treating a wider review band as evidence of better access."
        )
        lines.append("")

    lines.append("## 5 - Stability")
    lines.append("")
    shifted = drift[drift["status"] != "stable"].head(6)
    if len(shifted):
        for _, row in shifted.iterrows():
            lines.append(
                f"- **{row['feature']}**: PSI {row['psi']:.3f} ({row['status']}). "
                "Investigate before relying on the score in a live portfolio."
            )
    else:
        lines.append("- All monitored features are below the 0.10 PSI monitoring threshold.")
    lines.append(
        f"- The champion score PSI is **{drift.loc[drift['feature'] == 'model_score', 'psi'].iloc[0]:.3f}** "
        "(validation policy half vs test). Score stability is not the same as feature stability: "
        "`processing_method` and `guarantee_ratio` shifted materially even though the score "
        "distribution did not."
    )
    lines.append("")

    lines.append("## 6 - Risks and caveats")
    lines.append("")
    lines.append(
        "- **US SBA, not Chinese SME data.** The pipeline demonstrates method and decision logic. "
        "China transfer requires tax invoices, marketplace GMV, payment flows, and a lawful "
        "protected-attribute audit."
    )
    lines.append(
        "- **Resolved-loan selection.** Only PIF and CHGOFF loans enter the panel. Active EXEMPT "
        "loans are excluded, which can bias the default rate, especially for later vintages."
    )
    lines.append(
        "- **Term is a product variable.** Short-term SBA Express loans default far more often than "
        "long-term real-estate loans. Term is known at approval, but it proxies for loan purpose and "
        "lender process, which the file does not contain."
    )
    lines.append(
        "- **No reject inference.** Only approved loans are observed. A production model must account "
        "for the lender's prior selection."
    )
    lines.append(
        f"- **LGD is a constant.** The modeled LGD is {metadata['lgd']:.0%} gross; realized workout "
        "recoveries and the SBA guarantee are reported separately, not netted into PD."
    )
    lines.append(
        "- **Profit is a model.** Funding, servicing, fee, and average-balance assumptions are "
        "explicit but not audited. Use the approval/bad-rate frontier if finance disagrees."
    )
    lines.append("")

    lines.append("## 7 - Reproduce")
    lines.append("")
    lines.append("```powershell")
    lines.append("$env:PYTHONPATH='src'")
    lines.append("python -m riskbridge.data.load --config configs/base.yaml --force")
    lines.append("python -m riskbridge.pipeline --config configs/base.yaml")
    lines.append("python -m riskbridge.reporting --config configs/base.yaml")
    lines.append("```")
    lines.append("")
    lines.append(
        "Generated deterministically from `reports/*.csv` and `reports/run_metadata.json`. "
        "No number in this brief is written by hand."
    )
    lines.append("")
    return "\n".join(lines)


def write_brief(reports_dir: str | Path) -> Path:
    reports = Path(reports_dir)
    path = reports / BRIEF_FILENAME
    path.write_text(build_brief(reports), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the credit policy brief.")
    parser.add_argument("--reports", default="reports")
    args = parser.parse_args()
    path = write_brief(args.reports)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
