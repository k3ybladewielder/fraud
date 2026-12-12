"""Pure data standardization and deterministic sorting transformations."""

import pandas as pd

from fraud_detection.domain.constants import (
    COL_CUSTOMER,
    COL_IS_NEW_DEVICE,
    COL_TARGET_BOOL,
    COL_TIMESTAMP,
    TARGET_COLUMN,
)


_TRUE_STRINGS = frozenset({"true", "1"})
_FALSE_STRINGS = frozenset({"false", "0"})


def _coerce_strict_bool_series(series: pd.Series, column_name: str) -> pd.Series:
    """Strictly parse a Series of booleans, {0, 1}, or {'true','false','1','0'} without NaN/string coercion."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)

    parsed: list[bool] = []
    for val in series.tolist():
        if pd.isna(val):
            raise ValueError(f"Column '{column_name}' contains null/NaN where boolean is required.")
        if isinstance(val, bool):
            parsed.append(val)
        elif isinstance(val, int) and val in (0, 1):
            parsed.append(bool(val))
        elif isinstance(val, float) and val in (0.0, 1.0):
            parsed.append(bool(int(val)))
        elif isinstance(val, str):
            norm = val.strip().lower()
            if norm in _TRUE_STRINGS:
                parsed.append(True)
            elif norm in _FALSE_STRINGS:
                parsed.append(False)
            else:
                raise ValueError(
                    f"Column '{column_name}' contains invalid boolean string: {val!r}"
                )
        else:
            raise ValueError(
                f"Column '{column_name}' contains invalid boolean value: {val!r}"
            )
    return pd.Series(parsed, index=series.index, dtype=bool)


def standardize_transactions(
    df: pd.DataFrame,
    has_target: bool = True,
) -> pd.DataFrame:
    """Return a copy with standardized timestamp, boolean device flag, and optional int target."""
    assignments: dict[str, object] = {
        COL_TIMESTAMP: pd.to_datetime(df[COL_TIMESTAMP]),
        COL_IS_NEW_DEVICE: _coerce_strict_bool_series(df[COL_IS_NEW_DEVICE], COL_IS_NEW_DEVICE),
    }
    if has_target and COL_TARGET_BOOL in df.columns:
        assignments[TARGET_COLUMN] = _coerce_strict_bool_series(
            df[COL_TARGET_BOOL], COL_TARGET_BOOL
        ).astype(int)
    return df.assign(**assignments)


def sort_by_customer_and_time(df: pd.DataFrame) -> pd.DataFrame:
    """Return a new DataFrame sorted deterministically by customer and transaction timestamp."""
    return df.sort_values(by=[COL_CUSTOMER, COL_TIMESTAMP]).reset_index(drop=True)


def sort_chronologically(df: pd.DataFrame) -> pd.DataFrame:
    """Return a new DataFrame sorted deterministically by transaction timestamp."""
    return df.sort_values(by=[COL_TIMESTAMP, COL_CUSTOMER]).reset_index(drop=True)


def add_transaction_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Return a new DataFrame enriched with calendar fields and composite transaction_id."""
    timestamps = pd.to_datetime(df[COL_TIMESTAMP])
    return df.assign(
        day=timestamps.dt.day,
        month=timestamps.dt.month,
        transaction_id=df[COL_CUSTOMER].astype(str) + "_" + timestamps.astype(str),
    )
