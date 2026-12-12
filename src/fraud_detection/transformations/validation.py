"""Pure schema and invariant validation functions."""

import pandas as pd

from fraud_detection.domain.constants import TARGET_COLUMN
from fraud_detection.domain.schema import SchemaContract


class SchemaValidationError(ValueError):
    """Raised when a DataFrame violates its declared SchemaContract."""


def check_non_empty(df: pd.DataFrame, stage_name: str = "dataset") -> pd.DataFrame:
    """Validate that a DataFrame contains at least one row without mutating it."""
    if df.empty:
        raise SchemaValidationError(
            f"Validation failed at '{stage_name}': DataFrame is empty."
        )
    return df


def validate_schema(
    df: pd.DataFrame,
    schema: SchemaContract,
    check_non_null: bool = True,
) -> pd.DataFrame:
    """Validate columns, nullability, and numeric bounds against a SchemaContract."""
    check_non_empty(df, stage_name=schema.name)

    missing_cols = [col for col in schema.required_columns if col not in df.columns]
    if missing_cols:
        raise SchemaValidationError(
            f"Schema '{schema.name}' missing required columns: {missing_cols}"
        )

    if check_non_null:
        null_violations = {
            col: int(df[col].isna().sum())
            for col in schema.non_null_columns
            if col in df.columns and df[col].isna().any()
        }
        if null_violations:
            raise SchemaValidationError(
                f"Schema '{schema.name}' found unexpected nulls: {null_violations}"
            )

    for col, (low, high) in schema.numeric_bounds.items():
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        if series.isna().any():
            raise SchemaValidationError(
                f"Schema '{schema.name}' column '{col}' contains non-numeric values."
            )
        if not series.map(lambda x: abs(float(x)) != float("inf")).all():
            raise SchemaValidationError(
                f"Schema '{schema.name}' column '{col}' contains non-finite values."
            )
        if low is not None and (series < low).any():
            raise SchemaValidationError(
                f"Schema '{schema.name}' column '{col}' has values below {low}."
            )
        if high is not None and (series > high).any():
            raise SchemaValidationError(
                f"Schema '{schema.name}' column '{col}' has values above {high}."
            )

    return df


def check_binary_target(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Ensure the integer target column contains only binary values {0, 1}."""
    if target_col not in df.columns:
        raise SchemaValidationError(f"Target column '{target_col}' not found.")
    unique_vals = set(df[target_col].dropna().unique().tolist())
    if not unique_vals.issubset({0, 1}):
        raise SchemaValidationError(
            f"Target column '{target_col}' must be binary {{0, 1}}, got {sorted(unique_vals)}."
        )
    return df
