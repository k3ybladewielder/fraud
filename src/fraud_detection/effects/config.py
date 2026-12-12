"""Side-effect loader for YAML pipeline configuration."""

from pathlib import Path
from typing import Any

import yaml

from fraud_detection.domain.constants import DEFAULT_CONFIG_PATH
from fraud_detection.domain.types import PipelineConfig, pipeline_config_from_dict


def load_pipeline_config(path: str | Path = DEFAULT_CONFIG_PATH) -> PipelineConfig:
    """Load YAML configuration from disk into an immutable PipelineConfig."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        parsed: Any = yaml.safe_load(handle)

    if parsed is None:
        parsed = {}

    if not isinstance(parsed, dict):
        raise ValueError(
            f"Configuration file '{config_path}' must contain a top-level YAML mapping."
        )

    return pipeline_config_from_dict(parsed, config_path=str(config_path))
