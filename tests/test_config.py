from __future__ import annotations

from pathlib import Path

from riskbridge.config import Config, PathsConfig


def test_base_config_loads() -> None:
    config = Config.load("configs/base.yaml")
    assert config.data.train_fy == (2010, 2013)
    assert config.data.validation_fy == (2014, 2014)
    assert config.data.test_fy == (2015, 2016)
    assert config.decision.lgd == 0.70
    assert config.decision.target_approval_rate == 0.70
    assert config.reports_dir.name == "reports"


def test_from_dict_converts_year_lists() -> None:
    config = Config.from_dict(
        {
            "paths": {"reports_dir": "artifacts"},
            "data": {"train_fy": [2010, 2013], "validation_fy": [2014, 2014], "test_fy": [2015, 2016]},
        },
        root=".",
    )
    assert config.data.train_fy == (2010, 2013)
    assert config.data.validation_fy == (2014, 2014)
    assert config.data.test_fy == (2015, 2016)
    assert config.reports_dir == Path("artifacts")


def test_paths_resolve_under_root(tmp_path: Path) -> None:
    config = Config(paths=PathsConfig(raw_data=Path("raw.csv")), root=tmp_path)
    assert config.raw_data_path == tmp_path / "raw.csv"
    assert config.processed_data_path == tmp_path / "data" / "processed" / "loans.parquet"
