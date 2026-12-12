"""Pure feature engineering transformations driven by EDA findings."""

import numpy as np
import pandas as pd

from fraud_detection.domain.constants import (
    COL_AMOUNT,
    COL_CUSTOMER,
    COL_IS_NEW_DEVICE,
    COL_SHIFT,
    COL_TIMESTAMP,
    TARGET_COLUMN,
)
from fraud_detection.domain.schema import (
    BRONZE_INFERENCE_SCHEMA,
    BRONZE_RAW_SCHEMA,
    SILVER_FEATURE_SCHEMA,
    SILVER_LABELED_FEATURE_SCHEMA,
)
from fraud_detection.domain.types import FeaturesConfig
from fraud_detection.transformations.cleaning import (
    sort_by_customer_and_time,
    sort_chronologically,
    standardize_transactions,
)
from fraud_detection.transformations.validation import (
    check_binary_target,
    validate_schema,
)


def add_temporal_and_cyclic_features(
    df: pd.DataFrame,
    hours_in_day: float = 24.0,
) -> pd.DataFrame:
    """Derive calendar features and trigonometric cyclical hour encodings."""
    timestamps = df[COL_TIMESTAMP]
    hour = timestamps.dt.hour
    angle = 2.0 * np.pi * hour / hours_in_day
    return df.assign(
        hour=hour,
        day_of_week=timestamps.dt.dayofweek,
        hour_sin=np.sin(angle),
        hour_cos=np.cos(angle),
    )


def add_critical_risk_flags(
    df: pd.DataFrame,
    peak_fraud_hour: int = 23,
    lunch_start_hour: int = 12,
    lunch_end_hour: int = 14,
) -> pd.DataFrame:
    """Add binary indicators for systemic intraday fraud concentration windows."""
    return df.assign(
        is_hour_23=(df["hour"] == peak_fraud_hour).astype(int),
        is_lunch_time=df["hour"].between(lunch_start_hour, lunch_end_hour).astype(int),
    )


def add_velocity_and_history_features(
    df: pd.DataFrame,
    default_delta_t_min: float = 999999.0,
    default_amount_ratio: float = 1.0,
    epsilon: float = 1e-5,
) -> pd.DataFrame:
    """Compute per-customer lag velocity, amount ratio, and account maturity proxy."""
    ordered = sort_by_customer_and_time(df)
    prev_time = ordered.groupby(COL_CUSTOMER)[COL_TIMESTAMP].shift(1)
    delta_t_min = (
        (ordered[COL_TIMESTAMP] - prev_time).dt.total_seconds() / 60.0
    ).fillna(default_delta_t_min)

    prev_amount = ordered.groupby(COL_CUSTOMER)[COL_AMOUNT].shift(1)
    amount_ratio = (
        ordered[COL_AMOUNT] / (prev_amount + epsilon)
    ).fillna(default_amount_ratio)

    tx_sequence_index = ordered.groupby(COL_CUSTOMER).cumcount() + 1

    return ordered.assign(
        prev_time=prev_time,
        delta_t_min=delta_t_min,
        prev_amount=prev_amount,
        amount_ratio=amount_ratio,
        tx_sequence_index=tx_sequence_index,
    )


def add_interaction_features(
    df: pd.DataFrame,
    night_shift_label: str = "noite",
) -> pd.DataFrame:
    """Combine behavioral and temporal risk vectors into high-signal interactions."""
    return df.assign(
        is_new_night_device=(
            df[COL_IS_NEW_DEVICE].astype(bool) & (df[COL_SHIFT] == night_shift_label)
        ).astype(int)
    )


def build_fraud_features(
    df: pd.DataFrame,
    has_target: bool = True,
    sort_output_chronologically: bool = False,
    feature_cfg: FeaturesConfig | None = None,
) -> pd.DataFrame:
    """Transform Bronze transaction records into validated Silver ML features.

    Contracts:
        - Input must satisfy BRONZE_RAW_SCHEMA (has_target=True) or
          BRONZE_INFERENCE_SCHEMA (has_target=False).
        - Output satisfies SILVER_LABELED_FEATURE_SCHEMA or SILVER_FEATURE_SCHEMA.
        - Never mutates the input DataFrame.
    """
    cfg = feature_cfg or FeaturesConfig()
    entry_schema = BRONZE_RAW_SCHEMA if has_target else BRONZE_INFERENCE_SCHEMA
    exit_schema = (
        SILVER_LABELED_FEATURE_SCHEMA if has_target else SILVER_FEATURE_SCHEMA
    )

    transformed = (
        df.copy()
        .pipe(validate_schema, schema=entry_schema)
        .pipe(standardize_transactions, has_target=has_target)
        .pipe(
            add_velocity_and_history_features,
            default_delta_t_min=cfg.default_delta_t_min,
            default_amount_ratio=cfg.default_amount_ratio,
            epsilon=cfg.epsilon,
        )
        .pipe(add_temporal_and_cyclic_features, hours_in_day=cfg.hours_in_day)
        .pipe(
            add_critical_risk_flags,
            peak_fraud_hour=cfg.peak_fraud_hour,
            lunch_start_hour=cfg.lunch_start_hour,
            lunch_end_hour=cfg.lunch_end_hour,
        )
        .pipe(add_interaction_features, night_shift_label=cfg.night_shift_label)
    )

    if sort_output_chronologically:
        transformed = sort_chronologically(transformed)

    transformed = validate_schema(transformed, schema=exit_schema)
    if has_target:
        transformed = check_binary_target(transformed, target_col=TARGET_COLUMN)

    return transformed


def extract_model_inputs(
    df: pd.DataFrame,
    has_target: bool = True,
    feature_cfg: FeaturesConfig | None = None,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Extract immutable feature matrix X and optional binary target vector y."""
    cfg = feature_cfg or FeaturesConfig()
    schema = SILVER_LABELED_FEATURE_SCHEMA if has_target else SILVER_FEATURE_SCHEMA
    validated = validate_schema(df, schema=schema)
    X = validated[list(cfg.all_model_features)].copy()
    y = validated[TARGET_COLUMN].copy() if has_target else None
    return X, y
