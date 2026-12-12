"""Pure preprocessing builders and anomaly score normalization transforms."""

from typing import Sequence

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder

from fraud_detection.domain.constants import DEFAULT_RANDOM_STATE, EPSILON
from fraud_detection.domain.types import FeaturesConfig


def create_preprocessor(
    random_state: int = DEFAULT_RANDOM_STATE,
    numeric_features: Sequence[str] | None = None,
    binary_features: Sequence[str] | None = None,
    categorical_features: Sequence[str] | None = None,
) -> ColumnTransformer:
    """Construct an unfitted ColumnTransformer with median imputation and TargetEncoder."""
    defaults = FeaturesConfig()
    num_cols = list(numeric_features) if numeric_features is not None else list(defaults.numeric)
    bin_cols = list(binary_features) if binary_features is not None else list(defaults.binary)
    cat_cols = (
        list(categorical_features)
        if categorical_features is not None
        else list(defaults.categorical)
    )

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            (
                "target_enc",
                TargetEncoder(
                    smooth="auto",
                    target_type="binary",
                    random_state=random_state,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols + bin_cols),
            ("cat", categorical_transformer, cat_cols),
        ]
    )


def normalize_anomaly_scores(
    scores: np.ndarray,
    s_min: float | None = None,
    s_max: float | None = None,
    epsilon: float = EPSILON,
) -> tuple[np.ndarray, float, float]:
    """Convert Isolation Forest decision_function scores into [0, 1] anomaly rates.

    Lower decision_function values correspond to stronger anomalies, so the min-max
    scaling is inverted (`1 - scaled`) to map higher values to higher anomaly risk.
    """
    raw_scores = np.asarray(scores, dtype=float)
    min_val = float(raw_scores.min()) if s_min is None else float(s_min)
    max_val = float(raw_scores.max()) if s_max is None else float(s_max)

    scaled = (raw_scores - min_val) / (max_val - min_val + epsilon)
    anomaly_rate = 1.0 - np.clip(scaled, 0.0, 1.0)
    return anomaly_rate, min_val, max_val


def stack_anomaly_feature(
    X_processed: np.ndarray,
    anomaly_rate: np.ndarray,
) -> np.ndarray:
    """Append the normalized anomaly rate as the final feature column."""
    return np.column_stack((X_processed, anomaly_rate))
