"""Explicit immutable schema contracts for Bronze, Silver, and Gold layers."""

from dataclasses import dataclass, field
from typing import Mapping

from fraud_detection.domain.constants import (
    COL_AMOUNT,
    COL_AMOUNT_CATEGORY,
    COL_CITY,
    COL_CITY_REGION,
    COL_CUSTOMER,
    COL_DEVICE_TYPE,
    COL_ESTABLISHMENT_NAME,
    COL_ESTABLISHMENT_TYPE,
    COL_INTERNAL_SCORE,
    COL_IS_NEW_DEVICE,
    COL_POSTAL_CODE,
    COL_SHIFT,
    COL_TARGET_BOOL,
    COL_TEMPERATURE,
    COL_TIMESTAMP,
    MODEL_FEATURES,
    PREDICTION_OUTPUT_COLUMNS,
    TARGET_COLUMN,
)


@dataclass(frozen=True)
class SchemaContract:
    """Declarative data contract validated at pipeline stage boundaries."""

    name: str
    description: str
    required_columns: tuple[str, ...]
    non_null_columns: tuple[str, ...] = ()
    numeric_bounds: Mapping[str, tuple[float | None, float | None]] = field(
        default_factory=dict
    )


_BASE_BRONZE_COLUMNS: tuple[str, ...] = (
    COL_TIMESTAMP,
    COL_ESTABLISHMENT_NAME,
    COL_ESTABLISHMENT_TYPE,
    COL_AMOUNT,
    COL_CUSTOMER,
    COL_CITY,
    COL_DEVICE_TYPE,
    COL_IS_NEW_DEVICE,
    COL_TEMPERATURE,
    COL_POSTAL_CODE,
    COL_INTERNAL_SCORE,
    COL_SHIFT,
    COL_AMOUNT_CATEGORY,
    COL_CITY_REGION,
)

BRONZE_RAW_SCHEMA = SchemaContract(
    name="bronze_raw_labeled",
    description="Raw historical transaction records including confirmed fraud labels.",
    required_columns=(*_BASE_BRONZE_COLUMNS, COL_TARGET_BOOL),
    non_null_columns=(COL_TIMESTAMP, COL_CUSTOMER, COL_AMOUNT, COL_TARGET_BOOL),
    numeric_bounds={
        COL_AMOUNT: (0.0, None),
    },
)

BRONZE_INFERENCE_SCHEMA = SchemaContract(
    name="bronze_raw_inference",
    description="Raw unlabeled transaction records for batch or real-time scoring.",
    required_columns=_BASE_BRONZE_COLUMNS,
    non_null_columns=(COL_TIMESTAMP, COL_CUSTOMER, COL_AMOUNT),
    numeric_bounds={
        COL_AMOUNT: (0.0, None),
    },
)

SILVER_FEATURE_SCHEMA = SchemaContract(
    name="silver_features",
    description="Cleaned and feature-engineered transaction table ready for preprocessing.",
    required_columns=(
        COL_TIMESTAMP,
        COL_CUSTOMER,
        *MODEL_FEATURES,
    ),
    non_null_columns=(COL_TIMESTAMP, COL_CUSTOMER, *MODEL_FEATURES),
    numeric_bounds={
        COL_AMOUNT: (0.0, None),
        "hour_sin": (-1.0001, 1.0001),
        "hour_cos": (-1.0001, 1.0001),
        "delta_t_min": (0.0, None),
        "tx_sequence_index": (1.0, None),
    },
)

SILVER_LABELED_FEATURE_SCHEMA = SchemaContract(
    name="silver_labeled_features",
    description="Silver feature-engineered table with integer target column.",
    required_columns=(
        *SILVER_FEATURE_SCHEMA.required_columns,
        TARGET_COLUMN,
    ),
    non_null_columns=(
        *SILVER_FEATURE_SCHEMA.non_null_columns,
        TARGET_COLUMN,
    ),
    numeric_bounds={
        **SILVER_FEATURE_SCHEMA.numeric_bounds,
        TARGET_COLUMN: (0.0, 1.0),
    },
)

GOLD_PREDICTION_SCHEMA = SchemaContract(
    name="gold_predictions",
    description="Final scoring output with fraud probabilities, binary flags, and labels.",
    required_columns=PREDICTION_OUTPUT_COLUMNS,
    non_null_columns=PREDICTION_OUTPUT_COLUMNS,
    numeric_bounds={
        COL_AMOUNT: (0.0, None),
        "pred_fraud_int": (0.0, 1.0),
        "fraud_probability": (0.0, 1.0),
    },
)
