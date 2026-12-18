from __future__ import annotations

import numpy as np
import pandas as pd

from riskbridge.config import ModelConfig
from riskbridge.data.load import FEATURES
from riskbridge.features.woe import BinSpec, WoeEncoder
from riskbridge.models.scorecard import ScorecardModel


def _model_config() -> ModelConfig:
    return ModelConfig(
        random_state=42,
        scorecard_bins=5,
        scorecard_min_iv=0.0,
        scorecard_max_iv=10.0,
        scorecard_c=1.0,
    )


def test_open_ended_reason_does_not_claim_a_single_amount() -> None:
    spec = BinSpec(feature="log_amount", kind="numeric", edges=np.array([-np.inf, np.log1p(1000), np.inf]))
    assert WoeEncoder._numeric_label("log_amount", spec, 1) == "$1,000 and above"


def test_woe_fit_selects_features_and_stays_finite(synthetic_panel: pd.DataFrame) -> None:
    train = synthetic_panel[synthetic_panel["split"] == "train"]
    encoder = WoeEncoder(bins=5, min_iv=0.0).fit(train[FEATURES], train["target"])
    assert encoder.selected_
    encoded = encoder.transform(train.head(50))
    assert encoded.shape == (50, len(encoder.selected_))
    assert np.isfinite(encoded.to_numpy()).all()
    summary = encoder.summary()
    assert {"feature", "kind", "iv", "selected"}.issubset(summary.columns)
    assert summary["iv"].ge(0).all()


def test_woe_high_iv_floor_drops_everything(synthetic_panel: pd.DataFrame) -> None:
    train = synthetic_panel[synthetic_panel["split"] == "train"]
    encoder = WoeEncoder(bins=5, min_iv=100.0).fit(train[FEATURES], train["target"])
    assert encoder.selected_ == []
    assert encoder.transform(train.head(5)).shape == (5, 0)


def test_scorecard_probabilities_and_reason_codes(synthetic_panel: pd.DataFrame) -> None:
    train = synthetic_panel[synthetic_panel["split"] == "train"]
    model = ScorecardModel(_model_config()).fit(train[FEATURES], train["target"])
    scores = model.predict_proba(synthetic_panel[FEATURES].head(100))
    assert scores.shape == (100,)
    assert np.all((scores >= 0) & (scores <= 1))
    assert model.selected_features

    row = synthetic_panel[FEATURES].iloc[0]
    contributions = model.contributions(row)
    values = [float(item["contribution"]) for item in contributions]
    assert values == sorted(values, reverse=True)
    assert all({"feature", "label", "contribution"} <= set(item) for item in contributions)

    reasons = model.reason_codes(row, top_n=3)
    assert isinstance(reasons, list)
    assert len(reasons) <= 3
    assert all(isinstance(reason, str) for reason in reasons)
