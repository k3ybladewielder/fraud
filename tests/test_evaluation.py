"""Property-based tests for anomaly normalization, threshold tuning, and routing."""

from hypothesis import given, settings, strategies as st
import numpy as np

from fraud_detection.domain.constants import PREDICTION_OUTPUT_COLUMNS
from fraud_detection.transformations.evaluation import (
    assign_decision_action,
    build_prediction_output,
    find_optimal_f1_threshold,
)
from fraud_detection.transformations.features import build_fraud_features
from fraud_detection.transformations.preprocessing import (
    normalize_anomaly_scores,
    stack_anomaly_feature,
)
from tests.strategies import score_arrays, transaction_records


@settings(max_examples=30, deadline=None)
@given(scores=score_arrays(min_size=2, max_size=80))
def test_anomaly_normalization_bounds_and_order_inversion(scores: np.ndarray) -> None:
    anom, s_min, s_max = normalize_anomaly_scores(scores)

    assert s_min <= s_max
    assert len(anom) == len(scores)
    assert np.all((anom >= 0.0) & (anom <= 1.0))

    # Lower decision_function must never produce a lower anomaly rate
    order = np.argsort(scores)
    sorted_anom = anom[order]
    assert np.all(np.diff(sorted_anom) <= 1e-12)

    dummy_features = np.zeros((len(scores), 4), dtype=float)
    stacked = stack_anomaly_feature(dummy_features, anom)
    assert stacked.shape == (len(scores), 5)


@settings(max_examples=25, deadline=None)
@given(
    y_true=st.lists(st.integers(min_value=0, max_value=1), min_size=10, max_size=60).filter(
        lambda lst: 0 in lst and 1 in lst
    ),
    probs=st.data(),
)
def test_threshold_optimization_and_decision_routing_invariants(
    y_true: list[int],
    probs: st.DataObject,
) -> None:
    y_prob = probs.draw(
        st.lists(
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
            min_size=len(y_true),
            max_size=len(y_true),
        )
    )
    res = find_optimal_f1_threshold(np.array(y_true), np.array(y_prob))

    assert 0.0 <= res.optimal_threshold <= 1.0
    assert 0.0 <= res.best_f1 <= 1.0
    assert 0.0 <= res.precision_at_threshold <= 1.0
    assert 0.0 <= res.recall_at_threshold <= 1.0

    for p in (0.0, 0.25, 0.55, 0.99, 1.0):
        action = assign_decision_action(p, res.optimal_threshold)
        assert action in ("APPROVE", "REVIEW", "DECLINE")


@settings(max_examples=15, deadline=None)
@given(
    df=transaction_records(min_rows=5, max_rows=30, include_target=False),
    threshold=st.floats(min_value=0.05, max_value=0.95, allow_nan=False, allow_infinity=False),
    data=st.data(),
)
def test_prediction_output_always_satisfies_gold_contract(
    df,
    threshold: float,
    data: st.DataObject,
) -> None:
    silver = build_fraud_features(df, has_target=False)
    probs = np.array(
        data.draw(
            st.lists(
                st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
                min_size=len(silver),
                max_size=len(silver),
            )
        )
    )
    out = build_prediction_output(silver, probs, threshold=threshold)

    assert tuple(out.columns) == PREDICTION_OUTPUT_COLUMNS
    assert len(out) == len(silver)
    assert ((out["fraud_probability"] >= threshold) == out["flag_fraude"]).all()
    assert (out["pred_fraud_int"] == out["flag_fraude"].astype(int)).all()
