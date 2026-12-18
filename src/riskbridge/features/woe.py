"""Weight-of-evidence binning for an interpretable scorecard."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

UNIT_HINTS = {
    "log_amount": ("$", "expm1"),
    "term_months": ("months", None),
    "initial_rate": ("%", None),
    "guarantee_ratio": ("%", "pct"),
    "jobs_per_100k": ("jobs per $100k", None),
}


@dataclass
class BinSpec:
    feature: str
    kind: str
    edges: np.ndarray | None = None
    categories: list[str] = field(default_factory=list)
    woe: dict[object, float] = field(default_factory=dict)
    iv: float = 0.0


def _binary_label(feature: str, value: float) -> str:
    if feature in {"fixed_rate", "collateral", "revolver", "franchise"}:
        return "Yes" if value >= 0.5 else "No"
    return f"{value:g}"


class WoeEncoder:
    """Fit quantile/category WOE bins on training data only."""

    def __init__(
        self,
        bins: int = 10,
        min_iv: float = 0.02,
        max_iv: float = 5.0,
        min_category_count: int = 100,
    ) -> None:
        self.bins = bins
        self.min_iv = min_iv
        self.max_iv = max_iv
        self.min_category_count = min_category_count
        self.specs_: dict[str, BinSpec] = {}
        self.selected_: list[str] = []
        self.dropped_: dict[str, float] = {}

    def _numeric_spec(self, feature: str, values: pd.Series, y: pd.Series) -> BinSpec:
        clean = values.astype(float)
        quantiles = np.linspace(0.0, 1.0, self.bins + 1)
        edges = np.unique(np.quantile(clean.dropna(), quantiles))
        if len(edges) < 3:
            return self._categorical_spec(feature, clean.astype("string"), y)
        edges[0] = -np.inf
        edges[-1] = np.inf
        bin_idx = np.searchsorted(edges[1:-1], clean, side="right")
        spec = BinSpec(feature=feature, kind="numeric", edges=edges)
        spec.woe, spec.iv = self._woe_from_groups(bin_idx, y, len(edges) - 1)
        return spec

    def _categorical_spec(self, feature: str, values: pd.Series, y: pd.Series) -> BinSpec:
        labels = values.astype("string").fillna("Missing")
        if feature in {"fixed_rate", "collateral", "revolver", "franchise"}:
            labels = values.map({0: "No", 1: "Yes"}).astype("string").fillna("Missing")
        counts = labels.value_counts()
        keep = [label for label, count in counts.items() if count >= self.min_category_count]
        grouped = labels.where(labels.isin(keep), "Other")
        spec = BinSpec(feature=feature, kind="categorical", categories=sorted(grouped.unique()))
        spec.woe, spec.iv = self._woe_from_groups(grouped, y, len(spec.categories))
        return spec

    @staticmethod
    def _woe_from_groups(
        groups: pd.Series | np.ndarray, y: pd.Series, n_bins: int
    ) -> tuple[dict[object, float], float]:
        frame = pd.DataFrame({"group": groups, "target": y.to_numpy()})
        total_bad = max(int(frame["target"].sum()), 1)
        total_good = max(int(len(frame) - frame["target"].sum()), 1)
        table = frame.groupby("group", observed=True)["target"].agg(["size", "sum"])
        table["bad"] = table["sum"]
        table["good"] = table["size"] - table["bad"]
        # Laplace-style smoothing keeps a pure bin from producing an infinite WOE.
        table["bad_rate"] = (table["bad"] + 0.5) / (total_bad + 0.5 * n_bins)
        table["good_rate"] = (table["good"] + 0.5) / (total_good + 0.5 * n_bins)
        table["woe"] = np.log(table["bad_rate"] / table["good_rate"])
        table["iv"] = (table["bad_rate"] - table["good_rate"]) * table["woe"]
        return table["woe"].to_dict(), float(table["iv"].sum())

    def fit(self, X: pd.DataFrame, y: pd.Series) -> WoeEncoder:
        for feature in X.columns:
            values = X[feature]
            numeric = pd.api.types.is_numeric_dtype(values)
            if numeric and values.nunique(dropna=True) > 2:
                spec = self._numeric_spec(feature, values, y)
            else:
                spec = self._categorical_spec(feature, values, y)
            self.specs_[feature] = spec
            if spec.iv < self.min_iv:
                self.dropped_[feature] = "low_iv"
            elif spec.iv > self.max_iv:
                self.dropped_[feature] = "high_iv"
            else:
                self.selected_.append(feature)
        return self

    def _bin_index(self, spec: BinSpec, values: pd.Series) -> pd.Series:
        if spec.kind == "categorical":
            labels = values.astype("string").fillna("Missing")
            if spec.feature in {"fixed_rate", "collateral", "revolver", "franchise"}:
                labels = values.map({0: "No", 1: "Yes"}).astype("string").fillna("Missing")
            return labels.where(labels.isin(spec.categories), "Other")
        numeric = pd.to_numeric(values, errors="coerce")
        index = np.searchsorted(spec.edges[1:-1], numeric, side="right")
        return pd.Series(index, index=values.index).clip(0, len(spec.edges) - 2)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out: dict[str, pd.Series] = {}
        for feature in self.selected_:
            spec = self.specs_[feature]
            keys = self._bin_index(spec, X[feature])
            out[f"woe_{feature}"] = keys.map(spec.woe).astype(float).fillna(0.0)
        return pd.DataFrame(out, index=X.index)

    def labels(self, X: pd.DataFrame) -> pd.DataFrame:
        out: dict[str, pd.Series] = {}
        for feature in self.selected_:
            spec = self.specs_[feature]
            keys = self._bin_index(spec, X[feature])
            if spec.kind == "categorical":
                out[feature] = keys.astype(str)
            else:
                out[feature] = [self._numeric_label(feature, spec, key) for key in keys]
        return pd.DataFrame(out, index=X.index)

    @staticmethod
    def _numeric_label(feature: str, spec: BinSpec, index: int) -> str:
        low, high = spec.edges[index], spec.edges[index + 1]
        if feature in {"fixed_rate", "collateral", "revolver", "franchise"}:
            return _binary_label(feature, index)
        if np.isposinf(high):
            labels = {
                "log_amount": lambda: f"${np.expm1(low):,.0f} and above",
                "term_months": lambda: f"{low:g} months and above",
                "initial_rate": lambda: f"{low:g}% and above",
                "guarantee_ratio": lambda: f"{low:.1%} and above guaranteed",
                "jobs_per_100k": lambda: f"{low:g} or more jobs per $100k",
            }
            return labels.get(feature, lambda: f"{low:g} and above")()
        if feature == "log_amount":
            left = 0.0 if np.isneginf(low) else np.expm1(low)
            right = np.expm1(high)
            return f"${left:,.0f} to ${right:,.0f}"
        if feature == "term_months":
            left = 0 if np.isneginf(low) else low
            return f"{left:g} to under {high:g} months"
        if feature == "initial_rate":
            left = 0 if np.isneginf(low) else low
            return f"{left:g}% to under {high:g}%"
        if feature == "guarantee_ratio":
            left = 0 if np.isneginf(low) else low
            return f"{left:.1%} to under {high:.1%} guaranteed"
        if feature == "jobs_per_100k":
            left = 0 if np.isneginf(low) else low
            return f"{left:,.1f} to under {high:,.1f} jobs per $100k"
        left = low if np.isfinite(low) else spec.edges[1]
        right = high if np.isfinite(high) else spec.edges[-2]
        return f"{left:,.2f}-{right:,.2f}"

    def summary(self) -> pd.DataFrame:
        rows = []
        for feature, spec in self.specs_.items():
            rows.append(
                {
                    "feature": feature,
                    "kind": spec.kind,
                    "iv": spec.iv,
                    "selected": feature in self.selected_,
                    "reason": self.dropped_.get(feature, ""),
                }
            )
        return pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)
