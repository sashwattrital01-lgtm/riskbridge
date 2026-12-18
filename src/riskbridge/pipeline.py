"""End-to-end RiskBridge pipeline: data -> models -> policy -> artifacts."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from riskbridge import __version__
from riskbridge.config import Config
from riskbridge.data.load import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, build_panel
from riskbridge.data.validate import validate_panel
from riskbridge.decision.economics import (
    apply_threshold,
    disparate_impact,
    expected_loss,
    expected_profit,
    frontier,
    policy_report,
    segment_table,
    threshold_for_approval_rate,
    threshold_for_el_budget,
    threshold_for_profit,
    threshold_for_realized_bad_rate,
)
from riskbridge.decision.review import ReviewBand, replay
from riskbridge.explain.briefing import write_brief
from riskbridge.models.metrics import bootstrap_auc, evaluate_scores, psi, psi_table
from riskbridge.models.scorecard import ScorecardModel

SCORECARD = "Scorecard (WOE logistic)"
GBM = "Gradient boosting"
PRIMARY_POLICY = "Approval target: 70%"
POLICIES = [
    "Risk appetite: 5% bad rate",
    "Approval target: 70%",
    "EL budget: 4%",
    "Profit max",
]


def build_gbm(config: Config) -> Pipeline:
    """One-hot encode categoricals and fit a histogram gradient-boosted model."""
    preprocess = ColumnTransformer(
        [
            ("numeric", "passthrough", NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=0.01,
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    model = HistGradientBoostingClassifier(
        max_iter=config.model.gbm_max_iter,
        learning_rate=config.model.gbm_learning_rate,
        max_leaf_nodes=config.model.gbm_max_leaf_nodes,
        min_samples_leaf=config.model.gbm_min_samples_leaf,
        l2_regularization=config.model.gbm_l2,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=config.model.random_state,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def raw_predict(model: ScorecardModel | Pipeline, X: pd.DataFrame) -> np.ndarray:
    proba = model.predict_proba(X)
    if proba.ndim == 2:
        return proba[:, 1]
    return np.asarray(proba)


def calibrate(prediction: np.ndarray, target: np.ndarray) -> IsotonicRegression:
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    calibrator.fit(prediction, target)
    return calibrator


def calibrated_predict(
    model: ScorecardModel | Pipeline,
    calibrator: IsotonicRegression,
    X: pd.DataFrame,
) -> np.ndarray:
    return np.clip(calibrator.predict(raw_predict(model, X)), 0.0, 1.0)


def select_threshold(policy: str, frame: pd.DataFrame, pd_score: np.ndarray, config: Config) -> float:
    if policy == "Risk appetite: 5% bad rate":
        return threshold_for_realized_bad_rate(
            frame["target"].to_numpy(), pd_score, config.decision.target_bad_rate
        )
    if policy == "Approval target: 70%":
        return threshold_for_approval_rate(pd_score, config.decision.target_approval_rate)
    if policy == "EL budget: 4%":
        return threshold_for_el_budget(
            pd_score,
            frame["gross_approval"].to_numpy(),
            config.decision.lgd,
            config.decision.el_budget,
        )
    if policy == "Profit max":
        return threshold_for_profit(
            pd_score,
            frame["gross_approval"].to_numpy(),
            frame["term_months"].to_numpy(),
            frame["initial_rate"].to_numpy(),
            frame["guarantee_ratio"].to_numpy(),
            config.decision,
        )
    raise ValueError(f"unknown policy: {policy}")


def _sample_panel(panel: pd.DataFrame, sample_n: int | None, seed: int) -> pd.DataFrame:
    if sample_n is None or sample_n >= len(panel):
        return panel
    parts = []
    for _, group in panel.groupby(["split", "target"], observed=True):
        take = max(25, int(round(sample_n * len(group) / len(panel))))
        parts.append(group.sample(min(take, len(group)), random_state=seed))
    return pd.concat(parts).sort_values("loan_id").reset_index(drop=True)


def _metric_rows(
    split: str,
    model_name: str,
    y_true: np.ndarray,
    raw: np.ndarray,
    calibrated: np.ndarray,
) -> list[dict[str, object]]:
    rows = []
    for label, scores in [("raw", raw), ("calibrated", calibrated)]:
        metrics = evaluate_scores(y_true, scores)
        rows.append({"split": split, "model": model_name, "variant": label, **metrics})
    return rows


def run_pipeline(
    config: Config,
    sample_n: int | None = None,
    force: bool = False,
    reports_dir: str | Path | None = None,
    save_models: bool = True,
) -> dict[str, object]:
    config.ensure_directories()
    out_dir = Path(reports_dir) if reports_dir else config.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    panel = _sample_panel(build_panel(config, force=force), sample_n, config.model.random_state)
    validate_panel(panel, config)

    train = panel[panel["split"] == "train"].copy()
    validation = panel[panel["split"] == "validation"].copy()
    test = panel[panel["split"] == "test"].copy()
    val_cal, val_policy = train_test_split(
        validation,
        test_size=0.5,
        stratify=validation["target"],
        random_state=config.model.random_state,
    )

    scorecard = ScorecardModel(config.model).fit(train[FEATURES], train["target"])
    gbm = build_gbm(config).fit(train[FEATURES], train["target"])

    raw = {
        split: {
            SCORECARD: raw_predict(scorecard, part[FEATURES]),
            GBM: raw_predict(gbm, part[FEATURES]),
        }
        for split, part in [
            ("train", train),
            ("validation_calibration", val_cal),
            ("validation_policy", val_policy),
            ("test", test),
        ]
    }

    calibrators = {
        SCORECARD: calibrate(raw["validation_calibration"][SCORECARD], val_cal["target"].to_numpy()),
        GBM: calibrate(raw["validation_calibration"][GBM], val_cal["target"].to_numpy()),
    }
    calibrated = {
        split: {
            name: np.clip(calibrators[name].predict(raw[split][name]), 0.0, 1.0)
            for name in (SCORECARD, GBM)
        }
        for split in raw
    }

    metric_rows: list[dict[str, object]] = []
    for split_label, split_key, part in [
        ("validation", "validation_policy", val_policy),
        ("test", "test", test),
    ]:
        for name in (SCORECARD, GBM):
            metric_rows.extend(
                _metric_rows(
                    split_label,
                    name,
                    part["target"].to_numpy(),
                    raw[split_key][name],
                    calibrated[split_key][name],
                )
            )
    metrics = pd.DataFrame(metric_rows)

    # Champion is chosen on the validation policy half, never on test.
    validation_auc = {
        name: evaluate_scores(
            val_policy["target"].to_numpy(), calibrated["validation_policy"][name]
        )["auc"]
        for name in (SCORECARD, GBM)
    }
    champion = max(validation_auc, key=validation_auc.get)
    if validation_auc[GBM] >= validation_auc[SCORECARD] - 0.002:
        champion = GBM

    policy_rows: list[dict[str, object]] = []
    thresholds: dict[str, dict[str, float]] = {}
    for name in (SCORECARD, GBM):
        thresholds[name] = {}
        for policy in POLICIES:
            threshold = select_threshold(
                policy, val_policy, calibrated["validation_policy"][name], config
            )
            thresholds[name][policy] = threshold
            selected = policy_report(
                val_policy,
                calibrated["validation_policy"][name],
                apply_threshold(calibrated["validation_policy"][name], threshold),
                config.decision,
            )
            approved = apply_threshold(calibrated["test"][name], threshold)
            report = policy_report(test, calibrated["test"][name], approved, config.decision)
            policy_rows.append(
                {
                    "policy": policy,
                    "model": name,
                    "threshold": threshold,
                    "validation_approval_rate": selected["approval_rate"],
                    "validation_bad_rate": selected["bad_rate"],
                    "validation_el_rate": selected["el_rate"],
                    **{f"test_{key}": value for key, value in report.items()},
                }
            )
    policy_metrics = pd.DataFrame(policy_rows)

    frontier_rows = []
    for name in (SCORECARD, GBM):
        table = frontier(
            test,
            calibrated["test"][name],
            config.decision,
            validation_pd=calibrated["validation_policy"][name],
        )
        table["model"] = name
        frontier_rows.append(table)
    frontier_table = pd.concat(frontier_rows, ignore_index=True)

    test = test.copy()
    test["amount_band"] = pd.qcut(
        test["gross_approval"],
        q=[0, 0.25, 0.5, 0.75, 1.0],
        labels=["Q1 smallest", "Q2", "Q3", "Q4 largest"],
    )
    test["term_band"] = pd.cut(
        test["term_months"],
        bins=[0, 36, 60, 84, 120, 300],
        labels=["<=3 years", "3-5 years", "5-7 years", "7-10 years", "10+ years"],
    )

    champion_pd = calibrated["test"][champion]
    primary_threshold = thresholds[champion][PRIMARY_POLICY]
    champion_approved = apply_threshold(champion_pd, primary_threshold)
    segments = pd.concat(
        [
            segment_table(test, champion_pd, champion_approved, segment, config.decision)
            for segment in ["business_age", "sector", "region", "amount_band", "term_band"]
        ],
        ignore_index=True,
    )
    fairness = disparate_impact(segments)

    drift = psi_table(train, test, FEATURES)
    drift = pd.concat(
        [
            drift,
            pd.DataFrame(
                [
                    {
                        "feature": "model_score",
                        "psi": psi(
                            pd.Series(calibrated["validation_policy"][champion]),
                            pd.Series(champion_pd),
                        ),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    drift["status"] = np.select(
        [drift["psi"] < 0.1, drift["psi"] < 0.25],
        ["stable", "monitor"],
        default="shift",
    )

    test_predictions = test[
        [
            "loan_id",
            "approval_year",
            "target",
            "gross_approval",
            "term_months",
            "initial_rate",
            "guarantee_ratio",
            "business_age",
            "business_type",
            "processing_method",
            "sector",
            "region",
            "amount_band",
            "term_band",
        ]
    ].copy()
    test_predictions["pd_scorecard_raw"] = raw["test"][SCORECARD]
    test_predictions["pd_scorecard"] = calibrated["test"][SCORECARD]
    test_predictions["pd_gbm_raw"] = raw["test"][GBM]
    test_predictions["pd_gbm"] = calibrated["test"][GBM]
    test_predictions["pd_champion"] = champion_pd
    test_predictions["approved"] = champion_approved
    test_predictions["expected_loss"] = expected_loss(
        champion_pd, test["gross_approval"].to_numpy(), config.decision.lgd
    )
    test_predictions["expected_profit"] = expected_profit(
        champion_pd,
        test["gross_approval"].to_numpy(),
        test["term_months"].to_numpy(),
        test["initial_rate"].to_numpy(),
        test["guarantee_ratio"].to_numpy(),
        config.decision,
    )

    sample_parts = [
        test_predictions[test_predictions["target"] == 0].sample(
            min(450, int((test_predictions["target"] == 0).sum())),
            random_state=config.model.random_state,
        ),
        test_predictions[test_predictions["target"] == 1].sample(
            min(50, int((test_predictions["target"] == 1).sum())),
            random_state=config.model.random_state,
        ),
    ]
    test_sample = pd.concat(sample_parts).sort_values("loan_id").reset_index(drop=True)

    reference = {
        **{feature: float(train[feature].median()) for feature in NUMERIC_FEATURES},
        **{feature: str(train[feature].mode().iloc[0]) for feature in CATEGORICAL_FEATURES},
    }
    # A pickled Config would include a machine-specific absolute path and a
    # WindowsPath or PosixPath that cannot be constructed on the other OS.
    settings = {
        "data": asdict(config.data),
        "model": asdict(config.model),
        "decision": asdict(config.decision),
    }
    bundle = {
        "scorecard": scorecard,
        "gbm": gbm,
        "calibrators": calibrators,
        "features": FEATURES,
        "reference": reference,
        "champion": champion,
        "thresholds": thresholds,
        "primary_policy": PRIMARY_POLICY,
        "config": settings,
        "validation_auc": validation_auc,
    }
    if save_models:
        joblib.dump(bundle, out_dir / "model.joblib")

    metrics.to_csv(out_dir / "model_metrics.csv", index=False)
    policy_metrics.to_csv(out_dir / "policy_metrics.csv", index=False)
    frontier_table.to_csv(out_dir / "frontier.csv", index=False)
    segments.to_csv(out_dir / "segment_metrics.csv", index=False)
    fairness.to_csv(out_dir / "fairness_summary.csv", index=False)
    drift.to_csv(out_dir / "psi.csv", index=False)
    # Only these scores are needed to replay other approval and review targets.
    # Keep full precision so that the interactive cutoffs preserve calibration ties.
    validation_scores = pd.DataFrame({
        "pd_scorecard": calibrated["validation_policy"][SCORECARD],
        "pd_gbm": calibrated["validation_policy"][GBM],
    })
    validation_scores.to_parquet(out_dir / "validation_scores.parquet", index=False)
    review_rows = []
    for name in (SCORECARD, GBM):
        band = ReviewBand.from_validation(calibrated["validation_policy"][name])
        result = replay(test, calibrated["test"][name], band, config.decision)
        review_rows.append({
            "model": name,
            "approval_percentile": band.targets[0],
            "review_percentile": band.targets[1],
            "approve_through_pd": band.approve_through,
            "review_through_pd": band.review_through,
            "auto_approved": result.approved["n_approved"],
            "pending": result.review_count,
            "declined": result.decline_count,
            "pending_amount": result.review_exposure,
        })
    pd.DataFrame(review_rows).to_csv(out_dir / "review_metrics.csv", index=False)
    test_predictions.to_parquet(out_dir / "test_predictions.parquet", index=False)
    test_sample.to_parquet(out_dir / "test_sample.parquet", index=False)

    auc_ci = bootstrap_auc(
        test["target"].to_numpy(), champion_pd, n_boot=100, seed=config.model.random_state
    )
    metadata = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "version": __version__,
        "source": "SBA 7(a) FOIA",
        "source_url": config.data.source_url,
        "rows": int(len(panel)),
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "validation_calibration_rows": int(len(val_cal)),
        "validation_policy_rows": int(len(val_policy)),
        "test_rows": int(len(test)),
        "train_fy": list(config.data.train_fy),
        "validation_fy": list(config.data.validation_fy),
        "test_fy": list(config.data.test_fy),
        "target": "CHGOFF vs PIF",
        "features": FEATURES,
        "champion": champion,
        "primary_policy": PRIMARY_POLICY,
        "validation_auc": validation_auc,
        "test_auc": float(evaluate_scores(test["target"].to_numpy(), champion_pd)["auc"]),
        "test_auc_ci": list(auc_ci),
        "lgd": config.decision.lgd,
        "config": settings,
    }
    (out_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
    brief_path = write_brief(out_dir)

    print(f"Rows: {len(panel):,} | train {len(train):,} | validation {len(validation):,} | test {len(test):,}")
    print(f"Champion (validation AUC): {champion} ({validation_auc[champion]:.3f})")
    print("\nTest metrics (calibrated):")
    print(
        metrics[(metrics["split"] == "test") & (metrics["variant"] == "calibrated")]
        .set_index("model")[["auc", "gini", "ks", "brier", "ece", "mean_pd"]]
        .round(4)
        .to_string()
    )
    print("\nPrimary policy on test:")
    primary = policy_metrics[policy_metrics["policy"] == PRIMARY_POLICY]
    print(
        primary.set_index("model")[
            ["test_approval_rate", "test_bad_rate", "test_el_rate", "test_profit_per_loan"]
        ]
        .round(4)
        .to_string()
    )
    print(f"\nPolicy brief: {brief_path}")
    print(f"Artifacts written to {out_dir}")

    return {
        "panel": panel,
        "metrics": metrics,
        "policy_metrics": policy_metrics,
        "frontier": frontier_table,
        "segments": segments,
        "fairness": fairness,
        "psi": drift,
        "test_predictions": test_predictions,
        "metadata": metadata,
        "brief": str(brief_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the RiskBridge pipeline.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--force", action="store_true", help="rebuild the processed panel")
    parser.add_argument("--sample", type=int, default=None, help="run on a stratified sample")
    args = parser.parse_args()
    config = Config.load(args.config)
    run_pipeline(config, sample_n=args.sample, force=args.force)


if __name__ == "__main__":
    main()
