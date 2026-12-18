"""Interpretable WOE logistic scorecard."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from riskbridge.config import ModelConfig
from riskbridge.features.woe import WoeEncoder


class ScorecardModel:
    """WOE-binned logistic regression with per-applicant reason codes."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.encoder = WoeEncoder(
            bins=config.scorecard_bins,
            min_iv=config.scorecard_min_iv,
            max_iv=config.scorecard_max_iv,
        )
        self.model = LogisticRegression(
            C=config.scorecard_c,
            max_iter=2000,
            solver="lbfgs",
            random_state=config.random_state,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> ScorecardModel:
        encoded = self.encoder.fit(X, y).transform(X)
        if encoded.shape[1] == 0:
            raise ValueError("no WOE features passed the IV filter")
        self.model.fit(encoded, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        encoded = self.encoder.transform(X)
        return self.model.predict_proba(encoded)[:, 1]

    def contributions(self, row: pd.Series) -> list[dict[str, object]]:
        """Return feature-level log-odds contributions for one applicant."""
        frame = row.to_frame().T
        encoded = self.encoder.transform(frame)
        labels = self.encoder.labels(frame)
        coefficients = self.model.coef_[0]
        items: list[dict[str, object]] = []
        for feature, coefficient in zip(self.encoder.selected_, coefficients, strict=True):
            woe = float(encoded.iloc[0][f"woe_{feature}"])
            items.append(
                {
                    "feature": feature,
                    "label": str(labels.iloc[0][feature]),
                    "contribution": float(coefficient * woe),
                }
            )
        return sorted(items, key=lambda item: float(item["contribution"]), reverse=True)

    def reason_codes(self, row: pd.Series, top_n: int = 3) -> list[str]:
        adverse = [item for item in self.contributions(row) if float(item["contribution"]) > 0]
        return [
            f"{item['feature']}: {item['label']} (+{float(item['contribution']):.2f} log-odds)"
            for item in adverse[:top_n]
        ]

    @property
    def selected_features(self) -> list[str]:
        return list(self.encoder.selected_)
