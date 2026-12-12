"""Property-based tests for pure feature engineering transformations."""

from hypothesis import given, settings, strategies as st
import numpy as np
import pandas as pd

from fraud_detection.domain.constants import MODEL_FEATURES, TARGET_COLUMN
from fraud_detection.transformations.cleaning import standardize_transactions
from fraud_detection.transformations.features import (
    build_fraud_features,
    extract_model_inputs,
)
from tests.strategies import transaction_records


@settings(max_examples=25, deadline=None)
@given(df=transaction_records(min_rows=1, max_rows=60, include_target=True))
def test_feature_engineering_immutability_and_invariants(df: pd.DataFrame) -> None:
    snapshot = df.copy(deep=True)
    silver = build_fraud_features(df, has_target=True)

    # Property 1: Immutability (input DataFrame is never modified)
    pd.testing.assert_frame_equal(df, snapshot)

    # Property 2: Row preservation
    assert len(silver) == len(df)

    # Property 3: Schema completeness & zero unexpected NaNs
    for col in (*MODEL_FEATURES, TARGET_COLUMN):
        assert col in silver.columns
        assert not silver[col].isna().any()

    # Property 4: Trigonometric unit-circle invariant
    unit_circle = silver["hour_sin"] ** 2 + silver["hour_cos"] ** 2
    np.testing.assert_allclose(unit_circle.values, 1.0, atol=1e-9)

    # Property 5: Behavioral & domain bounds
    assert (silver["delta_t_min"] >= 0.0).all()
    assert (silver["amount_ratio"] > 0.0).all()
    assert (silver["tx_sequence_index"] >= 1).all()
    assert set(silver[TARGET_COLUMN].unique()).issubset({0, 1})
    assert set(silver["is_hour_23"].unique()).issubset({0, 1})
    assert set(silver["is_lunch_time"].unique()).issubset({0, 1})
    assert set(silver["is_new_night_device"].unique()).issubset({0, 1})


@settings(max_examples=20, deadline=None)
@given(
    df=transaction_records(min_rows=2, max_rows=40, include_target=False),
    shuffle_seed=st.integers(min_value=0, max_value=10000),
)
def test_feature_engineering_is_permutation_invariant(
    df: pd.DataFrame,
    shuffle_seed: int,
) -> None:
    # Ensure distinct (nome_cliente, datahora_transacao) pairs so sort order is unique
    unique_df = df.drop_duplicates(subset=["nome_cliente", "datahora_transacao"]).reset_index(
        drop=True
    )
    shuffled = unique_df.sample(frac=1.0, random_state=shuffle_seed).reset_index(drop=True)

    out_a = build_fraud_features(unique_df, has_target=False)
    out_b = build_fraud_features(shuffled, has_target=False)

    X_a, y_a = extract_model_inputs(out_a, has_target=False)
    X_b, y_b = extract_model_inputs(out_b, has_target=False)

    assert y_a is None and y_b is None
    pd.testing.assert_frame_equal(X_a, X_b)


@settings(max_examples=20, deadline=None)
@given(df=transaction_records(min_rows=1, max_rows=40, include_target=True))
def test_standardization_is_idempotent(df: pd.DataFrame) -> None:
    once = standardize_transactions(df, has_target=True)
    twice = standardize_transactions(once, has_target=True)
    pd.testing.assert_frame_equal(once, twice)
