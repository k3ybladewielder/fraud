"""Property-based tests for declarative schema contracts and validation rules."""

from hypothesis import given, settings, strategies as st
import pytest

from fraud_detection.domain.schema import BRONZE_INFERENCE_SCHEMA, BRONZE_RAW_SCHEMA
from fraud_detection.transformations.validation import (
    SchemaValidationError,
    check_binary_target,
    validate_schema,
)
from tests.strategies import transaction_records


@settings(max_examples=25, deadline=None)
@given(df=transaction_records(min_rows=1, max_rows=30, include_target=True))
def test_valid_bronze_schema_always_passes(df) -> None:
    validated = validate_schema(df, BRONZE_RAW_SCHEMA)
    assert len(validated) == len(df)


@settings(max_examples=25, deadline=None)
@given(
    df=transaction_records(min_rows=1, max_rows=20, include_target=True),
    col_to_drop=st.sampled_from(BRONZE_RAW_SCHEMA.required_columns),
)
def test_dropping_any_required_column_raises_schema_error(df, col_to_drop: str) -> None:
    broken = df.drop(columns=[col_to_drop])
    with pytest.raises(SchemaValidationError):
        validate_schema(broken, BRONZE_RAW_SCHEMA)


@settings(max_examples=20, deadline=None)
@given(
    df=transaction_records(min_rows=1, max_rows=20, include_target=False),
    neg_amount=st.floats(min_value=-10000.0, max_value=-0.01, allow_nan=False, allow_infinity=False),
)
def test_negative_transaction_amount_always_rejected(df, neg_amount: float) -> None:
    broken = df.copy()
    broken.loc[0, "valor_transacao"] = neg_amount
    with pytest.raises(SchemaValidationError):
        validate_schema(broken, BRONZE_INFERENCE_SCHEMA)


@settings(max_examples=15, deadline=None)
@given(df=transaction_records(min_rows=1, max_rows=15, include_target=False))
def test_empty_slice_always_rejected(df) -> None:
    empty = df.iloc[0:0]
    with pytest.raises(SchemaValidationError):
        validate_schema(empty, BRONZE_INFERENCE_SCHEMA)


@settings(max_examples=15, deadline=None)
@given(
    df=transaction_records(min_rows=1, max_rows=15, include_target=True),
    invalid_label=st.integers().filter(lambda x: x not in (0, 1)),
)
def test_non_binary_target_always_rejected(df, invalid_label: int) -> None:
    broken = df.assign(fraude_int=invalid_label)
    with pytest.raises(SchemaValidationError):
        check_binary_target(broken)
