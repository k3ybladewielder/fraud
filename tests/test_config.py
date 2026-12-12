"""Property-based tests for YAML configuration loading and relative-path invariants."""

from dataclasses import FrozenInstanceError
from pathlib import Path

from hypothesis import given, settings, strategies as st
import pytest

from fraud_detection.domain.types import pipeline_config_from_dict
from fraud_detection.effects.config import load_pipeline_config


@settings(max_examples=25, deadline=None)
@given(
    n_splits=st.integers(min_value=2, max_value=12),
    iterations=st.integers(min_value=10, max_value=1000),
    learning_rate=st.floats(min_value=0.001, max_value=0.5, allow_nan=False, allow_infinity=False),
    depth=st.integers(min_value=2, max_value=10),
    contamination=st.floats(min_value=0.001, max_value=0.25, allow_nan=False, allow_infinity=False),
    censorship_days=st.integers(min_value=1, max_value=120),
)
def test_pipeline_config_from_dict_is_immutable_and_preserves_values(
    n_splits: int,
    iterations: int,
    learning_rate: float,
    depth: int,
    contamination: float,
    censorship_days: int,
) -> None:
    raw = {
        "eda": {"censorship_window_days": censorship_days},
        "model": {
            "n_splits": n_splits,
            "isolation_forest": {"contamination": contamination},
            "catboost": {
                "iterations": iterations,
                "learning_rate": learning_rate,
                "depth": depth,
            },
        },
    }
    cfg = pipeline_config_from_dict(raw)

    assert cfg.model.n_splits == n_splits
    assert cfg.model.catboost_iterations == iterations
    assert cfg.model.catboost_learning_rate == pytest.approx(learning_rate)
    assert cfg.model.catboost_depth == depth
    assert cfg.model.iso_contamination == pytest.approx(contamination)
    assert cfg.eda.censorship_window_days == censorship_days

    with pytest.raises(FrozenInstanceError):
        cfg.model.n_splits = 99  # type: ignore[misc]


def test_root_config_yaml_loads_and_contains_only_relative_paths() -> None:
    cfg = load_pipeline_config("config.yaml")

    assert cfg.paths.models_dir == "artefacts/models"
    assert cfg.paths.outputs_dir == "artefacts/outputs"

    path_values = (
        cfg.paths.train_csv,
        cfg.paths.test_csv,
        cfg.paths.predictions_csv,
        cfg.paths.models_dir,
        cfg.paths.outputs_dir,
        cfg.paths.artifacts_path,
        cfg.paths.plots_dir,
    )
    for rel_path in path_values:
        assert not Path(rel_path).is_absolute(), f"Expected relative path, got {rel_path}"
