from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import pytest

from riskbridge.config import Config, DataConfig, DecisionConfig, ModelConfig, PathsConfig
from riskbridge.explain.briefing import build_brief
from riskbridge.pipeline import run_pipeline


@pytest.fixture(scope="session")
def pipeline_artifacts(tmp_path_factory: pytest.TempPathFactory, synthetic_panel: pd.DataFrame):
    import riskbridge.pipeline as pipeline_module

    root = tmp_path_factory.mktemp("riskbridge")
    config = Config(
        paths=PathsConfig(
            processed_data=Path("data/processed/loans.parquet"),
            reports_dir=Path("reports"),
        ),
        data=DataConfig(
            train_fy=(2010, 2013),
            validation_fy=(2014, 2014),
            test_fy=(2015, 2016),
        ),
        model=ModelConfig(
            random_state=42,
            gbm_max_iter=40,
            gbm_learning_rate=0.1,
            gbm_max_leaf_nodes=15,
            gbm_min_samples_leaf=20,
            scorecard_bins=5,
            scorecard_min_iv=0.0,
            scorecard_max_iv=10.0,
        ),
        decision=DecisionConfig(
            lgd=0.70,
            funding_rate=0.04,
            servicing_rate=0.01,
            origination_fee=0.01,
            fixed_cost=500.0,
            avg_balance_fraction=0.55,
            target_bad_rate=0.05,
            target_approval_rate=0.70,
            el_budget=0.04,
        ),
        root=root,
    )
    original = pipeline_module.build_panel
    pipeline_module.build_panel = lambda config, force=False: synthetic_panel
    try:
        result = run_pipeline(config, reports_dir=root / "reports")
    finally:
        pipeline_module.build_panel = original
    return config, result


def test_pipeline_writes_every_contract_artifact(pipeline_artifacts) -> None:
    config, result = pipeline_artifacts
    reports = config.reports_dir
    expected = {
        "model_metrics.csv",
        "policy_metrics.csv",
        "frontier.csv",
        "segment_metrics.csv",
        "fairness_summary.csv",
        "psi.csv",
        "test_predictions.parquet",
        "validation_scores.parquet",
        "review_metrics.csv",
        "test_sample.parquet",
        "run_metadata.json",
        "policy_brief.md",
        "model.joblib",
    }
    assert expected.issubset({path.name for path in reports.iterdir()})
    settings = joblib.load(reports / "model.joblib")["config"]
    assert set(settings) == {"data", "decision", "model"}
    assert Config.from_dict(settings).decision == config.decision
    assert result["metadata"]["primary_policy"] == "Approval target: 70%"
    scores = pd.read_parquet(reports / "validation_scores.parquet")
    assert len(scores) == result["metadata"]["validation_policy_rows"]
    assert set(scores) == {"pd_scorecard", "pd_gbm"}
    policies = result["policy_metrics"]
    risk = policies[policies["policy"] == "Risk appetite: 5% bad rate"]
    assert (risk["validation_bad_rate"] <= config.decision.target_bad_rate).all()
    review = pd.read_csv(reports / "review_metrics.csv")
    total = review[["auto_approved", "pending", "declined"]].sum(axis=1)
    assert (total == result["metadata"]["test_rows"]).all()


def test_pipeline_metrics_and_policy_shape(pipeline_artifacts) -> None:
    _, result = pipeline_artifacts
    metrics = result["metrics"]
    policies = result["policy_metrics"]
    predictions = result["test_predictions"]
    metadata = result["metadata"]

    assert len(metrics) == 8
    assert set(metrics["split"]) == {"validation", "test"}
    assert set(policies["policy"]) == {
        "Approval target: 70%",
        "Risk appetite: 5% bad rate",
        "EL budget: 4%",
        "Profit max",
    }
    assert len(policies) == 8
    assert len(predictions) == metadata["test_rows"]
    assert predictions["target"].isin([0, 1]).all()
    assert predictions["pd_champion"].between(0, 1).all()
    assert predictions["approved"].isin([0, 1]).all()
    assert 0.5 <= metadata["test_auc"] <= 1.0
    assert metadata["test_auc_ci"][0] <= metadata["test_auc"] <= metadata["test_auc_ci"][1]


def test_pipeline_access_and_stability_tables(pipeline_artifacts) -> None:
    _, result = pipeline_artifacts
    fairness = result["fairness"]
    drift = result["psi"]
    segments = result["segments"]
    assert not fairness.empty
    assert {"segment", "min_group", "max_group", "disparate_impact_ratio"} <= set(fairness.columns)
    assert (fairness["disparate_impact_ratio"] >= 0).all()
    assert (fairness["disparate_impact_ratio"] <= 1).all()
    assert "model_score" in set(drift["feature"])
    assert set(drift["status"]) <= {"stable", "monitor", "shift"}
    assert set(segments["segment"]) == {"business_age", "sector", "region", "amount_band", "term_band"}


def test_pipeline_brief_is_deterministic(pipeline_artifacts) -> None:
    config, _ = pipeline_artifacts
    first = build_brief(config.reports_dir)
    second = build_brief(config.reports_dir)
    assert first == second
    assert "Approval target: 70%" in first
    assert "Gradient boosting" in first
    assert "Generated deterministically" in first
    assert "nan%" not in first.lower()
    assert " nan " not in first.lower()
