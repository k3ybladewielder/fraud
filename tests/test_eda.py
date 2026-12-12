"""Property-based tests for pure EDA transformations."""

from hypothesis import given, settings
import pandas as pd

from fraud_detection.transformations.eda import (
    compute_24h_class_distribution,
    compute_censorship_zone_comparison,
    compute_daily_metrics,
    compute_dataset_overview,
    compute_fraud_rate_by_group,
    compute_hourly_acf,
    compute_hourly_heatmap_matrix,
    compute_impossible_travel_stats,
    compute_micro_to_macro_stats,
    compute_rolling_velocity_features,
    compute_stl_decomposition,
)
from tests.strategies import transaction_records


@settings(max_examples=15, deadline=None)
@given(df=transaction_records(min_rows=20, max_rows=80, include_target=True, min_positive_targets=2))
def test_eda_conservation_and_range_invariants(df: pd.DataFrame) -> None:
    snapshot = df.copy(deep=True)
    overview = compute_dataset_overview(df)

    # Input DataFrame untouched
    pd.testing.assert_frame_equal(df, snapshot)

    # Overview bounds & counts
    assert overview["total_transactions"] == len(df)
    assert 0.0 <= overview["overall_fraud_rate"] <= 1.0
    assert overview["amount_min"] <= overview["amount_mean"] <= overview["amount_max"]

    # Group aggregations conserve total transaction count
    by_city = compute_fraud_rate_by_group(df, "cidade")
    assert int(by_city["total_tx"].sum()) == len(df)
    assert ((by_city["fraud_rate"] >= 0.0) & (by_city["fraud_rate"] <= 1.0)).all()

    # Daily resampling conserves total transaction & fraud counts
    daily = compute_daily_metrics(df)
    assert int(daily["total_tx"].sum()) == len(df)
    assert int(daily["fraud_count"].sum()) == overview["total_frauds"]

    # STL decomposition preserves date count and output columns
    stl_df = compute_stl_decomposition(daily, period=7)
    assert set(stl_df.columns) == {"date", "Trend", "Seasonal", "Residual"}
    assert len(stl_df) == len(daily)

    # Heatmap always covers 7 weekdays
    heatmap = compute_hourly_heatmap_matrix(df)
    assert len(heatmap.index) == 7

    # Rolling velocity invariants: 24h count >= 1h count >= 1
    rolling = compute_rolling_velocity_features(df)
    assert len(rolling) == len(df)
    assert (rolling["tx_count_1h"] >= 1).all()
    assert (rolling["tx_count_24h"] >= rolling["tx_count_1h"]).all()

    # Class percentage sums to 100% per class
    dist_24h = compute_24h_class_distribution(rolling)
    for class_sum in dist_24h.groupby("flag_fraude")["percentage"].sum().values:
        assert abs(float(class_sum) - 100.0) < 1e-5

    # Diagnostic summary tables conserve total row count
    _, censor_summary = compute_censorship_zone_comparison(df)
    assert int(censor_summary["count"].sum()) == len(df)

    _, micro_summary = compute_micro_to_macro_stats(df)
    assert int(micro_summary["count"].sum()) == len(df)

    _, travel_summary = compute_impossible_travel_stats(df)
    assert int(travel_summary["count"].sum()) == len(df)

    # ACF lags bounded in [-1, 1] when series spans multiple non-constant hours
    acf_df = compute_hourly_acf(df, nlags=12)
    assert set(acf_df.columns) == {"lag_hours", "acf"}
    assert len(acf_df) <= 12
    if not acf_df.empty:
        assert ((acf_df["acf"].dropna() >= -1.0001) & (acf_df["acf"].dropna() <= 1.0001)).all()
