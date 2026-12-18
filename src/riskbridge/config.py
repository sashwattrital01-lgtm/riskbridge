"""Configuration loading for RiskBridge."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PathsConfig:
    raw_data: Path = Path("data/raw/sba_7a_fy2010_2019.csv")
    processed_data: Path = Path("data/processed/loans.parquet")
    reports_dir: Path = Path("reports")


@dataclass
class DataConfig:
    source_url: str = "https://data.sba.gov/dataset/7a-504-foia"
    train_fy: tuple[int, int] = (2010, 2013)
    validation_fy: tuple[int, int] = (2014, 2014)
    test_fy: tuple[int, int] = (2015, 2016)
    min_term_months: int = 1
    max_term_months: int = 300
    min_amount: float = 1000.0
    max_amount: float = 5_000_000.0
    max_rate: float = 20.0


@dataclass
class ModelConfig:
    random_state: int = 42
    gbm_max_iter: int = 350
    gbm_learning_rate: float = 0.06
    gbm_max_leaf_nodes: int = 31
    gbm_min_samples_leaf: int = 40
    gbm_l2: float = 1.0
    scorecard_bins: int = 10
    scorecard_min_iv: float = 0.02
    scorecard_max_iv: float = 5.0
    scorecard_c: float = 1.0


@dataclass
class DecisionConfig:
    lgd: float = 0.70
    funding_rate: float = 0.04
    servicing_rate: float = 0.01
    origination_fee: float = 0.01
    fixed_cost: float = 500.0
    avg_balance_fraction: float = 0.55
    target_bad_rate: float = 0.05
    target_approval_rate: float = 0.70
    el_budget: float = 0.04


@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    root: Path = Path(".")

    @classmethod
    def load(cls, path: str | Path = "configs/base.yaml", root: str | Path | None = None) -> Config:
        config_path = Path(path).resolve()
        raw: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if root is None:
            root = config_path.parent.parent
        return cls.from_dict(raw, root=Path(root))

    @classmethod
    def from_dict(cls, raw: dict[str, Any], root: str | Path = ".") -> Config:
        paths = PathsConfig(**raw.get("paths", {}))
        data_raw = dict(raw.get("data", {}))
        for key in ("train_fy", "validation_fy", "test_fy"):
            if key in data_raw:
                data_raw[key] = tuple(data_raw[key])
        data = DataConfig(**data_raw)
        model = ModelConfig(**raw.get("model", {}))
        decision = DecisionConfig(**raw.get("decision", {}))
        return cls(
            paths=paths,
            data=data,
            model=model,
            decision=decision,
            root=Path(root),
        )

    @property
    def raw_data_path(self) -> Path:
        return self.root / self.paths.raw_data

    @property
    def processed_data_path(self) -> Path:
        return self.root / self.paths.processed_data

    @property
    def reports_dir(self) -> Path:
        return self.root / self.paths.reports_dir

    def ensure_directories(self) -> None:
        self.processed_data_path.parent.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
