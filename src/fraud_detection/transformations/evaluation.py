"""Pure evaluation, threshold optimization, decision routing, and ROI reporting."""

from dataclasses import asdict
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import auc, classification_report, precision_recall_curve

from fraud_detection.domain.constants import (
    COL_AMOUNT,
    COL_CUSTOMER,
    COL_INTERNAL_SCORE,
    COL_TIMESTAMP,
    EPSILON,
    INTERNAL_SCORE_THRESHOLD,
    REVIEW_PROB_HIGH,
    REVIEW_PROB_LOW,
)
from fraud_detection.domain.schema import GOLD_PREDICTION_SCHEMA
from fraud_detection.domain.types import DecisionAction, ThresholdResult
from fraud_detection.transformations.validation import validate_schema


def find_optimal_f1_threshold(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
) -> ThresholdResult:
    """Find the probability threshold on the PR curve that maximizes F1-score."""
    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.asarray(y_prob)

    precisions, recalls, thresholds = precision_recall_curve(y_true_arr, y_prob_arr)
    if len(thresholds) == 0:
        return ThresholdResult(
            optimal_threshold=0.5,
            best_f1=0.0,
            precision_at_threshold=0.0,
            recall_at_threshold=0.0,
        )

    f1_scores = (
        2.0 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + EPSILON)
    )
    best_idx = int(np.argmax(f1_scores))

    return ThresholdResult(
        optimal_threshold=float(thresholds[best_idx]),
        best_f1=float(f1_scores[best_idx]),
        precision_at_threshold=float(precisions[best_idx]),
        recall_at_threshold=float(recalls[best_idx]),
    )


def compute_pr_curve_summary(
    validation_df: pd.DataFrame,
    true_col: str = "true_label",
    prob_col: str = "fraud_probability",
    n_grid: int = 100,
) -> dict[str, Any]:
    """Aggregate interpolated Precision-Recall curves and PR-AUC across CV folds."""
    mean_recall = np.linspace(0.0, 1.0, n_grid)
    precisions: list[np.ndarray] = []
    pr_aucs: list[float] = []

    for _, group in validation_df.groupby("fold"):
        y_true = group[true_col].values
        y_scores = group[prob_col].values
        precision, recall, _ = precision_recall_curve(y_true, y_scores)
        pr_aucs.append(float(auc(recall, precision)))
        interp_precision = np.interp(mean_recall, recall[::-1], precision[::-1])
        precisions.append(interp_precision)

    precision_matrix = np.vstack(precisions)
    mean_precision = np.mean(precision_matrix, axis=0)
    std_precision = np.std(precision_matrix, axis=0)

    total_positives = float(validation_df[true_col].sum())
    total_samples = float(len(validation_df))
    no_skill_baseline = total_positives / total_samples if total_samples > 0 else 0.0

    return {
        "mean_recall": mean_recall,
        "mean_precision": mean_precision,
        "std_precision": std_precision,
        "precision_upper": np.minimum(mean_precision + std_precision, 1.0),
        "precision_lower": np.maximum(mean_precision - std_precision, 0.0),
        "mean_pr_auc": float(np.mean(pr_aucs)),
        "std_pr_auc": float(np.std(pr_aucs)),
        "no_skill_baseline": no_skill_baseline,
    }


def normalize_internal_score(scores: pd.Series | np.ndarray) -> np.ndarray:
    """Min-max normalize the legacy internal score to [0, 1]."""
    arr = np.asarray(scores, dtype=float)
    s_min = float(arr.min())
    s_max = float(arr.max())
    return (arr - s_min) / (s_max - s_min + EPSILON)


def build_monthly_comparison_report(
    validation_df: pd.DataFrame,
    internal_threshold: float = INTERNAL_SCORE_THRESHOLD,
) -> pd.DataFrame:
    """Compare monthly fraud capture and avoided financial loss vs. legacy internal score."""
    work = validation_df.copy()
    score_norm = normalize_internal_score(work[COL_INTERNAL_SCORE])
    work = work.assign(
        score_interno_norm=score_norm,
        pred_internal_score=score_norm >= internal_threshold,
        mes=pd.to_datetime(work[COL_TIMESTAMP]).dt.to_period("M"),
    )

    rows: list[dict[str, Any]] = []
    for mes, group in work.groupby("mes"):
        total_tx = int(len(group))
        real_frauds = int(group["true_label"].sum())

        stacked_caught = int((group["true_label"].astype(bool) & group["pred_eval"].astype(bool)).sum())
        stacked_pct = (stacked_caught / real_frauds * 100.0) if real_frauds > 0 else 0.0

        internal_caught = int(
            (group["true_label"].astype(bool) & group["pred_internal_score"].astype(bool)).sum()
        )
        internal_pct = (internal_caught / real_frauds * 100.0) if real_frauds > 0 else 0.0

        exclusive_mask = (
            (group["true_label"] == 1)
            & (group["pred_eval"] == True)
            & (group["pred_internal_score"] == False)
        )
        avoided_loss = float(group.loc[exclusive_mask, COL_AMOUNT].sum())

        rows.append(
            {
                "Month": str(mes),
                "Total Transactions": total_tx,
                "Real Frauds": real_frauds,
                "Stacked (Abs)": stacked_caught,
                "Stacked (%)": round(stacked_pct, 2),
                "Internal Score (Abs)": internal_caught,
                "Internal Score (%)": round(internal_pct, 2),
                "Diff Abs": stacked_caught - internal_caught,
                "Diff Pct (%)": round(stacked_pct - internal_pct, 2),
                "Avoided Fraud ($)": round(avoided_loss, 2),
            }
        )

    return pd.DataFrame(rows)


def summarize_monthly_gains(monthly_report: pd.DataFrame) -> dict[str, float]:
    """Summarize detection percentage point gains and avoided financial losses."""
    if monthly_report.empty:
        return {
            "diff_pct_mean": 0.0,
            "diff_pct_min": 0.0,
            "diff_pct_max": 0.0,
            "avoided_fraud_mean": 0.0,
            "avoided_fraud_min": 0.0,
            "avoided_fraud_max": 0.0,
            "avoided_fraud_total": 0.0,
        }

    return {
        "diff_pct_mean": float(monthly_report["Diff Pct (%)"].mean()),
        "diff_pct_min": float(monthly_report["Diff Pct (%)"].min()),
        "diff_pct_max": float(monthly_report["Diff Pct (%)"].max()),
        "avoided_fraud_mean": float(monthly_report["Avoided Fraud ($)"].mean()),
        "avoided_fraud_min": float(monthly_report["Avoided Fraud ($)"].min()),
        "avoided_fraud_max": float(monthly_report["Avoided Fraud ($)"].max()),
        "avoided_fraud_total": float(monthly_report["Avoided Fraud ($)"].sum()),
    }


def assign_decision_action(
    fraud_probability: float,
    optimal_threshold: float,
    review_low: float = REVIEW_PROB_LOW,
    review_high: float = REVIEW_PROB_HIGH,
) -> DecisionAction:
    """Route a transaction probability into APPROVE, REVIEW, or DECLINE."""
    if fraud_probability >= optimal_threshold:
        return "DECLINE"
    if review_low <= fraud_probability < max(review_high, optimal_threshold):
        return "REVIEW"
    return "APPROVE"


def build_prediction_output(
    df_features: pd.DataFrame,
    fraud_probabilities: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    """Build and validate the Gold prediction DataFrame without mutating inputs."""
    probs = np.asarray(fraud_probabilities, dtype=float)
    pred_int = (probs >= threshold).astype(int)
    pred_bool = (pred_int == 1).astype(bool)

    result = pd.DataFrame(
        {
            COL_TIMESTAMP: df_features[COL_TIMESTAMP].values,
            COL_CUSTOMER: df_features[COL_CUSTOMER].values,
            COL_AMOUNT: df_features[COL_AMOUNT].values,
            "flag_fraude": pred_bool,
            "pred_fraud_int": pred_int,
            "fraud_probability": probs,
        }
    )
    return validate_schema(result, schema=GOLD_PREDICTION_SCHEMA)


def build_versioned_filename(prefix: str, extension: str, timestamp_tag: str) -> str:
    """Build a deterministic timestamped filename for versioned artefacts."""
    clean_ext = extension.lstrip(".")
    return f"{prefix}_{timestamp_tag}.{clean_ext}"


def build_validation_report_payload(
    cv_out: Mapping[str, Any],
    timestamp_tag: str,
    model_path: str | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a JSON-serializable report dict from temporal CV outputs."""
    val_df = cv_out["validation_df"]
    cls_report = classification_report(
        val_df["true_label"],
        val_df["pred_eval"].astype(int),
        output_dict=True,
    )
    folds = [asdict(f) for f in cv_out["fold_evaluations"]]
    threshold_res = asdict(cv_out["threshold_result"])

    payload: dict[str, Any] = {
        "timestamp": timestamp_tag,
        "mean_roc_auc": float(cv_out["mean_roc_auc"]),
        "mean_pr_auc": float(cv_out["mean_pr_auc"]),
        "std_pr_auc": float(cv_out["std_pr_auc"]),
        "threshold_optimization": threshold_res,
        "fold_evaluations": folds,
        "classification_report": cls_report,
        "gains_summary": dict(cv_out["gains_summary"]),
        "monthly_comparison": cv_out["monthly_report"].to_dict(orient="records"),
    }
    if model_path is not None:
        payload["model_path"] = model_path
    if extra_metadata:
        payload["metadata"] = dict(extra_metadata)
    return payload
