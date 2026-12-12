"""Immutable data types, configuration contracts, and pure dict-to-config builders."""

from dataclasses import dataclass, field
import math
from typing import Any, Literal, Mapping, TypedDict

from fraud_detection.domain.constants import (
    ACF_DEFAULT_LAGS,
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    CENSORSHIP_WINDOW_DAYS,
    DEFAULT_AMOUNT_RATIO,
    DEFAULT_ARTIFACTS_PATH,
    DEFAULT_CATBOOST_DEPTH,
    DEFAULT_CATBOOST_ITERATIONS,
    DEFAULT_CATBOOST_LEARNING_RATE,
    DEFAULT_CONFIG_PATH,
    DEFAULT_DELTA_T_MIN,
    DEFAULT_ISO_CONTAMINATION,
    DEFAULT_ISO_ESTIMATORS,
    DEFAULT_MODELS_DIR,
    DEFAULT_N_SPLITS,
    DEFAULT_OUTPUTS_DIR,
    DEFAULT_PLOTS_DIR,
    DEFAULT_PREDICTIONS_CSV,
    DEFAULT_RANDOM_STATE,
    DEFAULT_TEST_CSV,
    DEFAULT_TRAIN_CSV,
    EPSILON,
    HOURS_IN_DAY,
    IMPOSSIBLE_TRAVEL_MAX_MINUTES,
    INTERNAL_SCORE_THRESHOLD,
    LUNCH_END_HOUR,
    LUNCH_START_HOUR,
    MACRO_TX_MIN_AMOUNT,
    MICRO_TX_MAX_AMOUNT,
    NIGHT_SHIFT_LABEL,
    NUMERIC_FEATURES,
    PEAK_FRAUD_HOUR,
    REVIEW_PROB_HIGH,
    REVIEW_PROB_LOW,
    STL_WEEKLY_PERIOD,
)

DecisionAction = Literal["APPROVE", "REVIEW", "DECLINE"]


@dataclass(frozen=True)
class PathsConfig:
    """Immutable relative filesystem paths for datasets, artefacts, and plots."""

    train_csv: str = DEFAULT_TRAIN_CSV
    test_csv: str = DEFAULT_TEST_CSV
    predictions_csv: str = DEFAULT_PREDICTIONS_CSV
    models_dir: str = DEFAULT_MODELS_DIR
    outputs_dir: str = DEFAULT_OUTPUTS_DIR
    artifacts_path: str = DEFAULT_ARTIFACTS_PATH
    plots_dir: str = DEFAULT_PLOTS_DIR


@dataclass(frozen=True)
class FeaturesConfig:
    """Immutable configuration for feature engineering columns and parameters."""

    numeric: tuple[str, ...] = NUMERIC_FEATURES
    binary: tuple[str, ...] = BINARY_FEATURES
    categorical: tuple[str, ...] = CATEGORICAL_FEATURES
    hours_in_day: float = HOURS_IN_DAY
    peak_fraud_hour: int = PEAK_FRAUD_HOUR
    lunch_start_hour: int = LUNCH_START_HOUR
    lunch_end_hour: int = LUNCH_END_HOUR
    night_shift_label: str = NIGHT_SHIFT_LABEL
    default_delta_t_min: float = DEFAULT_DELTA_T_MIN
    default_amount_ratio: float = DEFAULT_AMOUNT_RATIO
    epsilon: float = EPSILON

    @property
    def all_model_features(self) -> tuple[str, ...]:
        """Return ordered tuple of all features consumed by the preprocessor."""
        return (*self.numeric, *self.binary, *self.categorical)


@dataclass(frozen=True)
class EdaConfig:
    """Immutable thresholds and windows used by diagnostic EDA transformations."""

    censorship_window_days: int = CENSORSHIP_WINDOW_DAYS
    stl_weekly_period: int = STL_WEEKLY_PERIOD
    acf_default_lags: int = ACF_DEFAULT_LAGS
    micro_tx_max_amount: float = MICRO_TX_MAX_AMOUNT
    macro_tx_min_amount: float = MACRO_TX_MIN_AMOUNT
    impossible_travel_max_minutes: float = IMPOSSIBLE_TRAVEL_MAX_MINUTES


def _parse_strict_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Field '{field_name}' must be a boolean, got {type(value).__name__}.")
    return value


def _validate_unit_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Field '{field_name}' must be a float in [0.0, 1.0].")
    num = float(value)
    if not math.isfinite(num) or not (0.0 <= num <= 1.0):
        raise ValueError(f"Field '{field_name}' must be finite and in [0.0, 1.0], got {num}.")
    return num


@dataclass(frozen=True)
class DecisionConfig:
    """Immutable thresholds governing legacy score comparison and routing."""

    internal_score_threshold: float = INTERNAL_SCORE_THRESHOLD
    review_prob_low: float = REVIEW_PROB_LOW
    review_prob_high: float = REVIEW_PROB_HIGH

    def __post_init__(self) -> None:
        _validate_unit_float(self.internal_score_threshold, "internal_score_threshold")
        low = _validate_unit_float(self.review_prob_low, "review_prob_low")
        high = _validate_unit_float(self.review_prob_high, "review_prob_high")
        if low > high:
            raise ValueError(
                f"review_prob_low ({low}) must be <= review_prob_high ({high})."
            )


@dataclass(frozen=True)
class ModelConfig:
    """Immutable configuration for cross-validation and two-stage model training."""

    n_splits: int = DEFAULT_N_SPLITS
    iso_estimators_cv: int = DEFAULT_ISO_ESTIMATORS
    iso_estimators_final: int = DEFAULT_ISO_ESTIMATORS
    iso_contamination: float = DEFAULT_ISO_CONTAMINATION
    catboost_iterations: int = DEFAULT_CATBOOST_ITERATIONS
    catboost_learning_rate: float = DEFAULT_CATBOOST_LEARNING_RATE
    catboost_depth: int = DEFAULT_CATBOOST_DEPTH
    catboost_loss_function: str = "Logloss"
    catboost_auto_class_weights: str = "Balanced"
    random_state: int = DEFAULT_RANDOM_STATE
    chronological_cv: bool = True
    verbose: int = 100


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level immutable configuration bundle loaded from YAML."""

    paths: PathsConfig = field(default_factory=PathsConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    eda: EdaConfig = field(default_factory=EdaConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    config_path: str = DEFAULT_CONFIG_PATH


def pipeline_config_from_dict(
    raw: Mapping[str, Any],
    config_path: str = DEFAULT_CONFIG_PATH,
) -> PipelineConfig:
    """Purely construct an immutable PipelineConfig from a raw parsed mapping."""
    paths_raw = raw.get("paths") or {}
    features_raw = raw.get("features") or {}
    eda_raw = raw.get("eda") or {}
    model_raw = raw.get("model") or {}
    iso_raw = model_raw.get("isolation_forest") or {}
    cb_raw = model_raw.get("catboost") or {}
    decision_raw = raw.get("decision") or {}

    paths = PathsConfig(
        train_csv=str(paths_raw.get("train_csv", DEFAULT_TRAIN_CSV)),
        test_csv=str(paths_raw.get("test_csv", DEFAULT_TEST_CSV)),
        predictions_csv=str(paths_raw.get("predictions_csv", DEFAULT_PREDICTIONS_CSV)),
        models_dir=str(paths_raw.get("models_dir", DEFAULT_MODELS_DIR)),
        outputs_dir=str(paths_raw.get("outputs_dir", DEFAULT_OUTPUTS_DIR)),
        artifacts_path=str(
            paths_raw.get("artifacts_path", paths_raw.get("models_dir", DEFAULT_MODELS_DIR))
        ),
        plots_dir=str(paths_raw.get("plots_dir", DEFAULT_PLOTS_DIR)),
    )

    features = FeaturesConfig(
        numeric=tuple(features_raw.get("numeric", NUMERIC_FEATURES)),
        binary=tuple(features_raw.get("binary", BINARY_FEATURES)),
        categorical=tuple(features_raw.get("categorical", CATEGORICAL_FEATURES)),
        hours_in_day=float(features_raw.get("hours_in_day", HOURS_IN_DAY)),
        peak_fraud_hour=int(features_raw.get("peak_fraud_hour", PEAK_FRAUD_HOUR)),
        lunch_start_hour=int(features_raw.get("lunch_start_hour", LUNCH_START_HOUR)),
        lunch_end_hour=int(features_raw.get("lunch_end_hour", LUNCH_END_HOUR)),
        night_shift_label=str(features_raw.get("night_shift_label", NIGHT_SHIFT_LABEL)),
        default_delta_t_min=float(features_raw.get("default_delta_t_min", DEFAULT_DELTA_T_MIN)),
        default_amount_ratio=float(features_raw.get("default_amount_ratio", DEFAULT_AMOUNT_RATIO)),
        epsilon=float(features_raw.get("epsilon", EPSILON)),
    )

    eda = EdaConfig(
        censorship_window_days=int(eda_raw.get("censorship_window_days", CENSORSHIP_WINDOW_DAYS)),
        stl_weekly_period=int(eda_raw.get("stl_weekly_period", STL_WEEKLY_PERIOD)),
        acf_default_lags=int(eda_raw.get("acf_default_lags", ACF_DEFAULT_LAGS)),
        micro_tx_max_amount=float(eda_raw.get("micro_tx_max_amount", MICRO_TX_MAX_AMOUNT)),
        macro_tx_min_amount=float(eda_raw.get("macro_tx_min_amount", MACRO_TX_MIN_AMOUNT)),
        impossible_travel_max_minutes=float(
            eda_raw.get("impossible_travel_max_minutes", IMPOSSIBLE_TRAVEL_MAX_MINUTES)
        ),
    )

    model = ModelConfig(
        n_splits=int(model_raw.get("n_splits", DEFAULT_N_SPLITS)),
        iso_estimators_cv=int(iso_raw.get("n_estimators_cv", DEFAULT_ISO_ESTIMATORS)),
        iso_estimators_final=int(iso_raw.get("n_estimators_final", DEFAULT_ISO_ESTIMATORS)),
        iso_contamination=float(iso_raw.get("contamination", DEFAULT_ISO_CONTAMINATION)),
        catboost_iterations=int(cb_raw.get("iterations", DEFAULT_CATBOOST_ITERATIONS)),
        catboost_learning_rate=float(cb_raw.get("learning_rate", DEFAULT_CATBOOST_LEARNING_RATE)),
        catboost_depth=int(cb_raw.get("depth", DEFAULT_CATBOOST_DEPTH)),
        catboost_loss_function=str(cb_raw.get("loss_function", "Logloss")),
        catboost_auto_class_weights=str(cb_raw.get("auto_class_weights", "Balanced")),
        random_state=int(model_raw.get("random_state", DEFAULT_RANDOM_STATE)),
        chronological_cv=_parse_strict_bool(
            model_raw.get("chronological_cv", True),
            "model.chronological_cv",
        ),
        verbose=int(cb_raw.get("verbose", 100)),
    )

    decision = DecisionConfig(
        internal_score_threshold=float(
            decision_raw.get("internal_score_threshold", INTERNAL_SCORE_THRESHOLD)
        ),
        review_prob_low=float(decision_raw.get("review_prob_low", REVIEW_PROB_LOW)),
        review_prob_high=float(decision_raw.get("review_prob_high", REVIEW_PROB_HIGH)),
    )

    return PipelineConfig(
        paths=paths,
        features=features,
        eda=eda,
        model=model,
        decision=decision,
        config_path=config_path,
    )


@dataclass(frozen=True)
class FoldEvaluation:
    """Validation metrics produced for a single temporal fold."""

    fold: int
    train_size: int
    val_size: int
    roc_auc: float
    pr_auc: float


@dataclass(frozen=True)
class ThresholdResult:
    """Result of precision-recall F1 threshold optimization."""

    optimal_threshold: float
    best_f1: float
    precision_at_threshold: float
    recall_at_threshold: float


class ArtifactBundle(TypedDict, total=False):
    """Serialized dictionary containing fitted preprocessing and stacked models."""

    preprocessor: Any
    isolation_forest: Any
    catboost_model: Any
    anomaly_min: float
    anomaly_max: float
    optimal_threshold: float
    feature_columns: list[str]
    cv_summary: dict[str, Any]
