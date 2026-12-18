from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from riskbridge.config import Config, DataConfig, DecisionConfig, ModelConfig, PathsConfig
from riskbridge.data.load import CATEGORICAL_FEATURES, FEATURES


@pytest.fixture(scope="session")
def synthetic_panel() -> pd.DataFrame:
    """A small, realistic panel with the same contract as the SBA build."""
    rng = np.random.default_rng(7)
    n_train, n_validation, n_test = 3000, 1500, 4500
    n = n_train + n_validation + n_test

    approval_year = np.concatenate(
        [
            rng.integers(2010, 2014, n_train),
            np.full(n_validation, 2014),
            rng.integers(2015, 2017, n_test),
        ]
    )
    split = np.array(["train"] * n_train + ["validation"] * n_validation + ["test"] * n_test)

    term = rng.choice([24, 36, 48, 60, 84, 120, 180, 240], n, p=[0.1, 0.1, 0.15, 0.15, 0.15, 0.15, 0.1, 0.1])
    guarantee = rng.choice([0.5, 0.75, 0.85], n, p=[0.6, 0.3, 0.1])
    business_age = rng.choice(
        ["Startup", "2-3 years", "3-4 years", "4-5 years", "5+ years", "Unknown"],
        n,
        p=[0.22, 0.1, 0.08, 0.08, 0.45, 0.07],
    )
    business_type = rng.choice(["Corporation", "Individual", "Partnership"], n, p=[0.65, 0.25, 0.1])
    processing = rng.choice(
        ["SBA Express Program", "Preferred Lenders Program", "7a General", "Small Loan Advantage Initiative"],
        n,
        p=[0.4, 0.35, 0.2, 0.05],
    )
    sector = rng.choice(
        [
            "Agriculture",
            "Construction",
            "Manufacturing",
            "Retail trade",
            "Professional services",
            "Health care",
            "Accommodation and food",
            "Other services",
        ],
        n,
        p=[0.06, 0.12, 0.12, 0.2, 0.2, 0.12, 0.1, 0.08],
    )
    region = rng.choice(["Northeast", "Midwest", "South", "West", "Territories"], n, p=[0.2, 0.2, 0.3, 0.25, 0.05])

    logit = (
        -3.6
        + 1.8 * (term <= 36)
        + 0.9 * (business_age == "Startup")
        + 0.7 * (sector == "Agriculture")
        + 0.8 * (guarantee < 0.6)
        - 0.4 * rng.binomial(1, 0.5, n)
    )
    probability = 1.0 / (1.0 + np.exp(-logit))
    target = rng.binomial(1, probability).astype("int8")

    gross = np.exp(rng.normal(11.2, 0.75, n)).clip(5_000, 2_000_000)
    lgd = np.where(target == 1, rng.normal(0.69, 0.15, n).clip(0.0, 1.5), np.nan)

    frame = pd.DataFrame(
        {
            "loan_id": [f"RB-{index:07d}" for index in range(n)],
            "approval_year": approval_year.astype("int16"),
            "split": split,
            "target": target,
            "gross_approval": gross.astype("float64"),
            "term_months": term.astype("float64"),
            "initial_rate": (5.5 + 0.01 * term + rng.normal(0, 0.8, n)).clip(3.0, 15.0),
            "guarantee_ratio": guarantee.astype("float64"),
            "log_amount": np.log1p(gross),
            "jobs_per_100k": rng.gamma(2.0, 8.0, n).clip(0.0, 100.0),
            "fixed_rate": rng.binomial(1, 0.45, n).astype("int8"),
            "collateral": rng.binomial(1, 0.35, n).astype("int8"),
            "revolver": rng.binomial(1, 0.12, n).astype("int8"),
            "franchise": rng.binomial(1, 0.08, n).astype("int8"),
            "business_age": business_age,
            "business_type": business_type,
            "processing_method": processing,
            "sector": sector,
            "region": region,
            "lgd_observed": lgd,
        }
    )
    for column in CATEGORICAL_FEATURES:
        frame[column] = frame[column].astype("category")
    return frame[FEATURES + ["loan_id", "approval_year", "split", "target", "gross_approval", "lgd_observed"]]


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config(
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
        root=tmp_path,
    )
