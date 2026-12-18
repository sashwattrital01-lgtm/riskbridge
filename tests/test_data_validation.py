from __future__ import annotations

import pandas as pd
import pytest

from riskbridge.config import Config
from riskbridge.data.validate import validate_panel


def test_valid_panel_passes(synthetic_panel: pd.DataFrame, config: Config) -> None:
    validate_panel(synthetic_panel, config)


def test_missing_feature_column_fails(synthetic_panel: pd.DataFrame, config: Config) -> None:
    panel = synthetic_panel.drop(columns=["sector"])
    with pytest.raises(ValueError, match="missing columns"):
        validate_panel(panel, config)


def test_duplicate_loan_id_fails(synthetic_panel: pd.DataFrame, config: Config) -> None:
    panel = synthetic_panel.copy()
    panel.loc[1, "loan_id"] = panel.loc[0, "loan_id"]
    with pytest.raises(ValueError, match="duplicate loan_id"):
        validate_panel(panel, config)


def test_pii_leak_fails(synthetic_panel: pd.DataFrame, config: Config) -> None:
    panel = synthetic_panel.copy()
    panel["BorrName"] = "redacted"
    with pytest.raises(ValueError, match="PII"):
        validate_panel(panel, config)


def test_non_binary_target_fails(synthetic_panel: pd.DataFrame, config: Config) -> None:
    panel = synthetic_panel.copy()
    panel.loc[0, "target"] = 2
    with pytest.raises(ValueError, match="binary"):
        validate_panel(panel, config)


def test_year_outside_split_bounds_fails(synthetic_panel: pd.DataFrame, config: Config) -> None:
    panel = synthetic_panel.copy()
    mask = panel["split"] == "validation"
    panel.loc[mask, "approval_year"] = 2013
    with pytest.raises(ValueError, match="fiscal year"):
        validate_panel(panel, config)


def test_implausible_default_rate_fails(synthetic_panel: pd.DataFrame, config: Config) -> None:
    panel = synthetic_panel.copy()
    panel["target"] = 0
    panel["lgd_observed"] = float("nan")
    with pytest.raises(ValueError, match="implausible default rate"):
        validate_panel(panel, config)


def test_default_must_have_lgd(synthetic_panel: pd.DataFrame, config: Config) -> None:
    panel = synthetic_panel.copy()
    default_index = panel.index[panel["target"] == 1][0]
    panel.loc[default_index, "lgd_observed"] = float("nan")
    with pytest.raises(ValueError, match="observed LGD"):
        validate_panel(panel, config)


def test_non_default_must_not_have_lgd(synthetic_panel: pd.DataFrame, config: Config) -> None:
    panel = synthetic_panel.copy()
    performing_index = panel.index[panel["target"] == 0][0]
    panel.loc[performing_index, "lgd_observed"] = 0.5
    with pytest.raises(ValueError, match="performing loans"):
        validate_panel(panel, config)


def test_guarantee_ratio_bounds(synthetic_panel: pd.DataFrame, config: Config) -> None:
    panel = synthetic_panel.copy()
    panel.loc[0, "guarantee_ratio"] = 1.2
    with pytest.raises(ValueError, match="guarantee_ratio"):
        validate_panel(panel, config)
