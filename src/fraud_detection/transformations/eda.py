"""Pure exploratory data analysis (EDA) transformations without I/O or plotting."""

from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf

from fraud_detection.domain.constants import (
    ACF_DEFAULT_LAGS,
    CENSORSHIP_WINDOW_DAYS,
    COL_AMOUNT,
    COL_CITY,
    COL_CUSTOMER,
    COL_ESTABLISHMENT_TYPE,
    COL_INTERNAL_SCORE,
    COL_TARGET_BOOL,
    COL_TIMESTAMP,
    DAYS_OF_WEEK_ORDER,
    IMPOSSIBLE_TRAVEL_MAX_MINUTES,
    MACRO_TX_MIN_AMOUNT,
    MICRO_TX_MAX_AMOUNT,
    STL_WEEKLY_PERIOD,
    TARGET_COLUMN,
)
from fraud_detection.domain.schema import BRONZE_RAW_SCHEMA
from fraud_detection.transformations.cleaning import (
    add_transaction_ids,
    sort_by_customer_and_time,
    sort_chronologically,
    standardize_transactions,
)
from fraud_detection.transformations.validation import validate_schema


def prepare_eda_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and standardize raw Bronze data for pure EDA transformations."""
    return (
        df.copy()
        .pipe(validate_schema, schema=BRONZE_RAW_SCHEMA)
        .pipe(standardize_transactions, has_target=True)
        .pipe(sort_chronologically)
        .pipe(add_transaction_ids)
    )


def compute_dataset_overview(df: pd.DataFrame) -> dict[str, Any]:
    """Compute high-level dataset volume, date span, monetary, and fraud summary."""
    prepared = prepare_eda_frame(df)
    frauds = prepared[prepared[COL_TARGET_BOOL] == True]
    legit = prepared[prepared[COL_TARGET_BOOL] == False]

    daily_counts = prepared.groupby("day")["transaction_id"].nunique()
    monthly_counts = prepared.groupby("month")["transaction_id"].nunique()

    return {
        "total_transactions": int(len(prepared)),
        "unique_customers": int(prepared[COL_CUSTOMER].nunique()),
        "unique_establishment_types": int(prepared[COL_ESTABLISHMENT_TYPE].nunique()),
        "unique_cities": int(prepared[COL_CITY].nunique()),
        "date_min": str(prepared[COL_TIMESTAMP].min()),
        "date_max": str(prepared[COL_TIMESTAMP].max()),
        "overall_fraud_rate": float(prepared[TARGET_COLUMN].mean()),
        "total_frauds": int(prepared[TARGET_COLUMN].sum()),
        "total_amount": float(prepared[COL_AMOUNT].sum()),
        "amount_mean": float(prepared[COL_AMOUNT].mean()),
        "amount_min": float(prepared[COL_AMOUNT].min()),
        "amount_max": float(prepared[COL_AMOUNT].max()),
        "amount_std": float(prepared[COL_AMOUNT].std()),
        "fraud_amount_mean": float(frauds[COL_AMOUNT].mean()) if not frauds.empty else 0.0,
        "fraud_amount_max": float(frauds[COL_AMOUNT].max()) if not frauds.empty else 0.0,
        "legit_amount_mean": float(legit[COL_AMOUNT].mean()) if not legit.empty else 0.0,
        "legit_amount_max": float(legit[COL_AMOUNT].max()) if not legit.empty else 0.0,
        "avg_tx_per_day_of_month": float(daily_counts.mean()),
        "avg_tx_per_month": float(monthly_counts.mean()),
    }


def compute_fraud_rate_by_group(
    df: pd.DataFrame,
    group_cols: str | list[str],
) -> pd.DataFrame:
    """Compute transaction count, fraud count, and fraud rate grouped by columns."""
    prepared = prepare_eda_frame(df)
    cols = [group_cols] if isinstance(group_cols, str) else list(group_cols)
    return (
        prepared.groupby(cols, observed=False)[TARGET_COLUMN]
        .agg(total_tx="count", fraud_count="sum", fraud_rate="mean")
        .reset_index()
        .assign(fraud_rate_pct=lambda d: d["fraud_rate"] * 100.0)
        .sort_values("fraud_rate", ascending=False)
        .reset_index(drop=True)
    )


def compute_daily_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Resample transactions to daily frequency with volume and fraud rate."""
    prepared = prepare_eda_frame(df)
    return (
        prepared.set_index(COL_TIMESTAMP)
        .resample("D")
        .agg(
            total_tx=(TARGET_COLUMN, "count"),
            fraud_count=(TARGET_COLUMN, "sum"),
            fraud_rate=(TARGET_COLUMN, "mean"),
        )
        .reset_index()
        .assign(fraud_rate_pct=lambda d: d["fraud_rate"] * 100.0)
    )


def compute_stl_decomposition(
    daily_df: pd.DataFrame,
    period: int = STL_WEEKLY_PERIOD,
) -> pd.DataFrame:
    """Decompose daily fraud rate into Trend, Seasonal, and Residual components via STL."""
    series = daily_df.set_index(COL_TIMESTAMP)["fraud_rate"].fillna(0.0)
    stl = STL(series, period=period).fit()
    return pd.DataFrame(
        {
            "date": daily_df[COL_TIMESTAMP].values,
            "Trend": stl.trend.values,
            "Seasonal": stl.seasonal.values,
            "Residual": stl.resid.values,
        }
    )


def compute_hourly_heatmap_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute fraud rate (%) matrix indexed by weekday and hour of day."""
    prepared = prepare_eda_frame(df).assign(
        hour=lambda d: d[COL_TIMESTAMP].dt.hour,
        day_of_week=lambda d: d[COL_TIMESTAMP].dt.day_name(),
    )
    return (
        prepared.pivot_table(
            index="day_of_week",
            columns="hour",
            values=TARGET_COLUMN,
            aggfunc="mean",
        )
        .reindex(list(DAYS_OF_WEEK_ORDER))
        * 100.0
    )


def compute_hourly_acf(
    df: pd.DataFrame,
    nlags: int = ACF_DEFAULT_LAGS,
) -> pd.DataFrame:
    """Compute hourly fraud rate autocorrelation (ACF) across specified hour lags."""
    prepared = prepare_eda_frame(df)
    hourly_rate = (
        prepared.set_index(COL_TIMESTAMP)[TARGET_COLUMN]
        .resample("1h")
        .mean()
        .fillna(0.0)
    )
    effective_lags = min(nlags, max(len(hourly_rate) - 1, 0))
    if effective_lags < 1 or float(hourly_rate.std()) == 0.0:
        return pd.DataFrame({"lag_hours": pd.Series(dtype=int), "acf": pd.Series(dtype=float)})

    acf_vals = acf(hourly_rate, nlags=effective_lags, fft=True)
    return pd.DataFrame(
        {
            "lag_hours": np.arange(1, len(acf_vals)),
            "acf": acf_vals[1:],
        }
    )


def compute_rolling_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-customer 1h and 24h rolling window counts and amount sums."""
    ordered = sort_by_customer_and_time(prepare_eda_frame(df))
    indexed = ordered.set_index(COL_TIMESTAMP)

    def _window_stats(window: str, count_col: str, sum_col: str) -> pd.DataFrame:
        grouped = indexed.groupby(COL_CUSTOMER)[COL_AMOUNT].rolling(window)
        counts = grouped.count().reset_index(name=count_col)
        sums = grouped.sum().reset_index(name=sum_col)
        return counts.assign(**{sum_col: sums[sum_col]})

    roll_1h = _window_stats("1h", "tx_count_1h", "sum_amount_1h")
    roll_24h = _window_stats("24h", "tx_count_24h", "sum_amount_24h")

    # Align positionally on the identical customer+time sort order to avoid duplicate joins
    return ordered.assign(
        tx_count_1h=roll_1h["tx_count_1h"].fillna(1).astype(int).values,
        sum_amount_1h=roll_1h["sum_amount_1h"].fillna(ordered[COL_AMOUNT]).values,
        tx_count_24h=roll_24h["tx_count_24h"].fillna(1).astype(int).values,
        sum_amount_24h=roll_24h["sum_amount_24h"].fillna(ordered[COL_AMOUNT]).values,
    )


def compute_24h_class_distribution(df_rolling: pd.DataFrame) -> pd.DataFrame:
    """Compute percentage distribution of 24-hour transaction counts within each fraud class."""
    dist = (
        df_rolling.groupby([COL_TARGET_BOOL, "tx_count_24h"])
        .size()
        .reset_index(name="count")
    )
    return dist.assign(
        percentage=dist.groupby(COL_TARGET_BOOL)["count"].transform(
            lambda s: (s / s.sum()) * 100.0
        )
    )


def compute_amount_ratio_quantiles(df: pd.DataFrame, q: int = 5) -> pd.DataFrame:
    """Compute fraud rate across quantile bins of current-to-previous transaction amount ratio."""
    ordered = sort_by_customer_and_time(prepare_eda_frame(df))
    prev_amount = ordered.groupby(COL_CUSTOMER)[COL_AMOUNT].shift(1)
    amount_ratio = ordered[COL_AMOUNT] / (prev_amount + 0.01)
    labels = [
        "Very Low Change",
        "Low Change",
        "Moderate Change",
        "High Change",
        "Extreme Change",
    ]
    bins = pd.qcut(
        amount_ratio.fillna(1.0),
        q=q,
        labels=labels[:q] if q <= len(labels) else None,
        duplicates="drop",
    )
    return (
        ordered.assign(amount_ratio_bin=bins)
        .groupby("amount_ratio_bin", observed=False)[TARGET_COLUMN]
        .agg(count="count", fraud_rate="mean")
        .reset_index()
    )


def compute_censorship_zone_comparison(
    df: pd.DataFrame,
    window_days: int = CENSORSHIP_WINDOW_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare observed fraud rate between mature history and recent censorship window."""
    prepared = prepare_eda_frame(df)
    cutoff_date = prepared[COL_TIMESTAMP].max() - pd.Timedelta(days=window_days)
    tagged = prepared.assign(
        is_censorship_zone=prepared[COL_TIMESTAMP] >= cutoff_date
    )
    summary = (
        tagged.groupby("is_censorship_zone")[TARGET_COLUMN]
        .agg(count="count", fraud_rate="mean")
        .reset_index()
    )
    return tagged, summary


def compute_micro_to_macro_stats(
    df: pd.DataFrame,
    micro_max: float = MICRO_TX_MAX_AMOUNT,
    macro_min: float = MACRO_TX_MIN_AMOUNT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Identify sequential micro-to-macro card testing candidates and fraud rates."""
    ordered = sort_by_customer_and_time(prepare_eda_frame(df))
    next_amount = ordered.groupby(COL_CUSTOMER)[COL_AMOUNT].shift(-1)
    pattern = (ordered[COL_AMOUNT] <= micro_max) & (next_amount >= macro_min)
    tagged = ordered.assign(
        next_amount=next_amount,
        micro_to_macro_pattern=pattern,
    )
    summary = (
        tagged.groupby("micro_to_macro_pattern")[TARGET_COLUMN]
        .agg(count="count", fraud_rate="mean")
        .reset_index()
    )
    return tagged, summary


def compute_impossible_travel_stats(
    df: pd.DataFrame,
    max_minutes: float = IMPOSSIBLE_TRAVEL_MAX_MINUTES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Detect rapid cross-city transactions within max_minutes and summarize fraud rates."""
    ordered = sort_by_customer_and_time(prepare_eda_frame(df))
    prev_city = ordered.groupby(COL_CUSTOMER)[COL_CITY].shift(1)
    prev_time = ordered.groupby(COL_CUSTOMER)[COL_TIMESTAMP].shift(1)
    delta_t_min = (ordered[COL_TIMESTAMP] - prev_time).dt.total_seconds() / 60.0
    city_changed = (ordered[COL_CITY] != prev_city) & prev_city.notna()
    impossible_travel = city_changed & (delta_t_min <= max_minutes)

    tagged = ordered.assign(
        prev_city=prev_city,
        delta_t_min=delta_t_min,
        city_changed=city_changed,
        impossible_travel=impossible_travel,
    )
    summary = (
        tagged.groupby("impossible_travel")[TARGET_COLUMN]
        .agg(count="count", fraud_rate="mean")
        .reset_index()
    )
    return tagged, summary


def compute_monthly_internal_score_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly mean and std of legacy score_interno by fraud class."""
    prepared = prepare_eda_frame(df).assign(
        month=lambda d: d[COL_TIMESTAMP].dt.strftime("%Y-%m")
    )
    return (
        prepared.groupby(["month", COL_TARGET_BOOL])[COL_INTERNAL_SCORE]
        .agg(mean_score="mean", std_score="std", count="count")
        .reset_index()
    )


def compute_leakage_correlations(df: pd.DataFrame) -> pd.Series:
    """Compute numeric feature correlations against fraude_int to audit target leakage."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    return df[numeric_cols].corr()[TARGET_COLUMN].sort_values(ascending=False)
