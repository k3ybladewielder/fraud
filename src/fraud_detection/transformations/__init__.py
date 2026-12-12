"""Pure transformation layer (side-effect-free, immutable DataFrame operations)."""

from fraud_detection.transformations.cleaning import (
    add_transaction_ids,
    sort_by_customer_and_time,
    sort_chronologically,
    standardize_transactions,
)
from fraud_detection.transformations.evaluation import (
    assign_decision_action,
    build_monthly_comparison_report,
    build_prediction_output,
    build_validation_report_payload,
    build_versioned_filename,
    compute_pr_curve_summary,
    find_optimal_f1_threshold,
    normalize_internal_score,
    summarize_monthly_gains,
)
from fraud_detection.transformations.features import (
    build_fraud_features,
    extract_model_inputs,
)
from fraud_detection.transformations.preprocessing import (
    create_preprocessor,
    normalize_anomaly_scores,
    stack_anomaly_feature,
)
from fraud_detection.transformations.validation import (
    SchemaValidationError,
    check_binary_target,
    check_non_empty,
    validate_schema,
)

__all__ = [
    "SchemaValidationError",
    "add_transaction_ids",
    "assign_decision_action",
    "build_fraud_features",
    "build_monthly_comparison_report",
    "build_prediction_output",
    "build_validation_report_payload",
    "build_versioned_filename",
    "check_binary_target",
    "check_non_empty",
    "compute_pr_curve_summary",
    "create_preprocessor",
    "extract_model_inputs",
    "find_optimal_f1_threshold",
    "normalize_anomaly_scores",
    "normalize_internal_score",
    "sort_by_customer_and_time",
    "sort_chronologically",
    "stack_anomaly_feature",
    "standardize_transactions",
    "summarize_monthly_gains",
    "validate_schema",
]
