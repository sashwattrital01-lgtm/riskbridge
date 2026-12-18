"""Validation checks for the cleaned loan panel."""

from __future__ import annotations

import pandas as pd

from riskbridge.config import Config
from riskbridge.data.load import CATEGORICAL_FEATURES, FEATURES, PII_COLUMNS


def validate_panel(panel: pd.DataFrame, config: Config) -> None:
    """Raise ValueError if the panel violates the modelling contract."""
    required = {
        "loan_id",
        "approval_year",
        "split",
        "target",
        "gross_approval",
        "term_months",
        "initial_rate",
        "guarantee_ratio",
        "lgd_observed",
        *FEATURES,
    }
    missing = required - set(panel.columns)
    if missing:
        raise ValueError(f"panel is missing columns: {sorted(missing)}")
    if len(panel) == 0:
        raise ValueError("panel is empty")
    if panel["loan_id"].duplicated().any():
        raise ValueError("duplicate loan_id values")
    if not panel["target"].isin([0, 1]).all():
        raise ValueError("target must be binary")
    if not set(panel["split"]).issubset({"train", "validation", "test"}):
        raise ValueError("unexpected split label")
    if PII_COLUMNS & set(panel.columns):
        raise ValueError("PII columns leaked into the modelling panel")

    for split, bounds in {
        "train": config.data.train_fy,
        "validation": config.data.validation_fy,
        "test": config.data.test_fy,
    }.items():
        part = panel[panel["split"] == split]
        if len(part) < 1000:
            raise ValueError(f"{split} split is too small: {len(part)} rows")
        if not part["approval_year"].between(*bounds).all():
            raise ValueError(f"{split} contains a fiscal year outside its bounds")
        if not part["target"].between(0, 1).all():
            raise ValueError(f"{split} has an invalid target")

    if not panel["gross_approval"].gt(0).all():
        raise ValueError("gross_approval must be positive")
    if not panel["term_months"].between(
        config.data.min_term_months, config.data.max_term_months
    ).all():
        raise ValueError("term_months outside configured bounds")
    if not panel["initial_rate"].between(0, config.data.max_rate).all():
        raise ValueError("initial_rate outside configured bounds")
    if not panel["guarantee_ratio"].between(0, 1).all():
        raise ValueError("guarantee_ratio must be in [0, 1]")
    if panel[FEATURES].isna().any().any():
        raise ValueError("features contain missing values")
    for column in CATEGORICAL_FEATURES:
        if (panel[column].astype("string") == "").any():
            raise ValueError(f"empty category in {column}")

    default_rate = float(panel["target"].mean())
    if not 0.02 <= default_rate <= 0.25:
        raise ValueError(f"implausible default rate: {default_rate:.3f}")

    defaults = panel[panel["target"] == 1]
    non_defaults = panel[panel["target"] == 0]
    if defaults["lgd_observed"].isna().any():
        raise ValueError("defaulted loans must have an observed LGD")
    if non_defaults["lgd_observed"].notna().any():
        raise ValueError("performing loans must not have an observed LGD")
