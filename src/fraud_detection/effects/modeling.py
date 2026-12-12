"""Stateful ML training, temporal cross-validation, and inference effects."""

import gc
from typing import Any

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from fraud_detection.domain.constants import (
    COL_AMOUNT,
    COL_INTERNAL_SCORE,
    COL_TIMESTAMP,
)
from fraud_detection.domain.types import (
    ArtifactBundle,
    DecisionConfig,
    FeaturesConfig,
    FoldEvaluation,
    ModelConfig,
)
from fraud_detection.transformations.cleaning import sort_chronologically
from fraud_detection.transformations.evaluation import (
    build_monthly_comparison_report,
    build_prediction_output,
    find_optimal_f1_threshold,
    summarize_monthly_gains,
)
from fraud_detection.transformations.features import extract_model_inputs
from fraud_detection.transformations.preprocessing import (
    create_preprocessor,
    normalize_anomaly_scores,
    stack_anomaly_feature,
)


def run_temporal_cv(
    df_features: pd.DataFrame,
    config: ModelConfig | None = None,
    feature_cfg: FeaturesConfig | None = None,
    decision_cfg: DecisionConfig | None = None,
) -> dict[str, Any]:
    """Run leak-free TimeSeriesSplit CV with fold-isolated preprocessing and stacking."""
    cfg = config or ModelConfig()
    f_cfg = feature_cfg or FeaturesConfig()
    d_cfg = decision_cfg or DecisionConfig()

    cv_frame = (
        sort_chronologically(df_features)
        if cfg.chronological_cv
        else df_features.reset_index(drop=True)
    )
    X_all, y_all = extract_model_inputs(cv_frame, has_target=True, feature_cfg=f_cfg)
    assert y_all is not None

    tscv = TimeSeriesSplit(n_splits=cfg.n_splits)
    fold_evaluations: list[FoldEvaluation] = []
    validation_frames: list[pd.DataFrame] = []

    for fold_idx, (train_idx, val_idx) in enumerate(tscv.split(X_all), start=1):
        X_tr_raw = X_all.iloc[train_idx]
        X_val_raw = X_all.iloc[val_idx]
        y_tr = y_all.iloc[train_idx]
        y_val = y_all.iloc[val_idx]

        fold_preprocessor = create_preprocessor(
            random_state=cfg.random_state,
            numeric_features=f_cfg.numeric,
            binary_features=f_cfg.binary,
            categorical_features=f_cfg.categorical,
        )
        X_tr_proc = fold_preprocessor.fit_transform(X_tr_raw, y_tr)
        X_val_proc = fold_preprocessor.transform(X_val_raw)

        fold_iso = IsolationForest(
            n_estimators=cfg.iso_estimators_cv,
            contamination=cfg.iso_contamination,
            random_state=cfg.random_state,
            n_jobs=-1,
        )
        fold_iso.fit(X_tr_proc)

        tr_scores = fold_iso.decision_function(X_tr_proc)
        val_scores = fold_iso.decision_function(X_val_proc)
        tr_anom, s_min, s_max = normalize_anomaly_scores(
            tr_scores, epsilon=f_cfg.epsilon
        )
        val_anom, _, _ = normalize_anomaly_scores(
            val_scores, s_min=s_min, s_max=s_max, epsilon=f_cfg.epsilon
        )

        X_tr_cb = stack_anomaly_feature(X_tr_proc, tr_anom)
        X_val_cb = stack_anomaly_feature(X_val_proc, val_anom)

        fold_model = CatBoostClassifier(
            iterations=cfg.catboost_iterations,
            learning_rate=cfg.catboost_learning_rate,
            depth=cfg.catboost_depth,
            loss_function=cfg.catboost_loss_function,
            auto_class_weights=cfg.catboost_auto_class_weights,
            random_seed=cfg.random_state,
            verbose=0,
        )
        fold_model.fit(X_tr_cb, y_tr)

        val_probs = fold_model.predict_proba(X_val_cb)[:, 1]
        roc_auc = float(roc_auc_score(y_val, val_probs))
        precision, recall, _ = precision_recall_curve(y_val, val_probs)
        pr_auc = float(auc(recall, precision))

        fold_evaluations.append(
            FoldEvaluation(
                fold=fold_idx,
                train_size=int(len(X_tr_proc)),
                val_size=int(len(X_val_proc)),
                roc_auc=roc_auc,
                pr_auc=pr_auc,
            )
        )

        # Preserve aligned validation metadata directly from cv_frame.iloc[val_idx]
        val_meta = cv_frame.iloc[val_idx][
            [COL_TIMESTAMP, COL_AMOUNT, COL_INTERNAL_SCORE]
        ].reset_index(drop=True)
        fold_df = val_meta.assign(
            fold=fold_idx,
            true_label=y_val.values,
            fraud_probability=val_probs,
        )
        validation_frames.append(fold_df)

        del X_tr_proc, X_val_proc, X_tr_cb, X_val_cb
        gc.collect()

    all_validations = pd.concat(validation_frames, ignore_index=True)
    threshold_result = find_optimal_f1_threshold(
        all_validations["true_label"].values,
        all_validations["fraud_probability"].values,
    )
    all_validations = all_validations.assign(
        pred_eval=(
            all_validations["fraud_probability"] >= threshold_result.optimal_threshold
        ).astype(bool)
    )

    monthly_report = build_monthly_comparison_report(
        all_validations,
        internal_threshold=d_cfg.internal_score_threshold,
    )
    gains_summary = summarize_monthly_gains(monthly_report)

    return {
        "fold_evaluations": fold_evaluations,
        "mean_roc_auc": float(np.mean([f.roc_auc for f in fold_evaluations])),
        "mean_pr_auc": float(np.mean([f.pr_auc for f in fold_evaluations])),
        "std_pr_auc": float(np.std([f.pr_auc for f in fold_evaluations])),
        "threshold_result": threshold_result,
        "validation_df": all_validations,
        "monthly_report": monthly_report,
        "gains_summary": gains_summary,
    }


def train_final_pipeline(
    df_features: pd.DataFrame,
    optimal_threshold: float,
    config: ModelConfig | None = None,
    feature_cfg: FeaturesConfig | None = None,
    cv_summary: dict[str, Any] | None = None,
) -> ArtifactBundle:
    """Fit preprocessor, Isolation Forest, and CatBoost on 100% of labeled training data."""
    cfg = config or ModelConfig()
    f_cfg = feature_cfg or FeaturesConfig()
    X_train, y_train = extract_model_inputs(df_features, has_target=True, feature_cfg=f_cfg)
    assert y_train is not None

    preprocessor = create_preprocessor(
        random_state=cfg.random_state,
        numeric_features=f_cfg.numeric,
        binary_features=f_cfg.binary,
        categorical_features=f_cfg.categorical,
    )
    X_train_proc = preprocessor.fit_transform(X_train, y_train)

    iso_forest = IsolationForest(
        n_estimators=cfg.iso_estimators_final,
        contamination=cfg.iso_contamination,
        random_state=cfg.random_state,
        n_jobs=-1,
    )
    iso_forest.fit(X_train_proc)

    train_scores = iso_forest.decision_function(X_train_proc)
    train_anom, s_min, s_max = normalize_anomaly_scores(
        train_scores, epsilon=f_cfg.epsilon
    )
    X_train_cb = stack_anomaly_feature(X_train_proc, train_anom)

    catboost_model = CatBoostClassifier(
        iterations=cfg.catboost_iterations,
        learning_rate=cfg.catboost_learning_rate,
        depth=cfg.catboost_depth,
        loss_function=cfg.catboost_loss_function,
        auto_class_weights=cfg.catboost_auto_class_weights,
        random_seed=cfg.random_state,
        verbose=cfg.verbose,
    )
    catboost_model.fit(X_train_cb, y_train)

    del X_train_proc, X_train_cb
    gc.collect()

    return ArtifactBundle(
        preprocessor=preprocessor,
        isolation_forest=iso_forest,
        catboost_model=catboost_model,
        anomaly_min=s_min,
        anomaly_max=s_max,
        optimal_threshold=float(optimal_threshold),
        feature_columns=list(f_cfg.all_model_features),
        cv_summary=cv_summary or {},
    )


def predict_with_artifacts(
    df_features: pd.DataFrame,
    artifacts: ArtifactBundle,
    threshold_override: float | None = None,
    feature_cfg: FeaturesConfig | None = None,
) -> pd.DataFrame:
    """Score Silver feature DataFrame using a serialized ArtifactBundle."""
    f_cfg = feature_cfg or FeaturesConfig()
    X_test, _ = extract_model_inputs(df_features, has_target=False, feature_cfg=f_cfg)

    preprocessor = artifacts["preprocessor"]
    iso_forest = artifacts["isolation_forest"]
    catboost_model = artifacts["catboost_model"]

    X_test_proc = preprocessor.transform(X_test)
    raw_scores = iso_forest.decision_function(X_test_proc)

    s_min = artifacts.get("anomaly_min")
    s_max = artifacts.get("anomaly_max")
    test_anom, _, _ = normalize_anomaly_scores(
        raw_scores, s_min=s_min, s_max=s_max, epsilon=f_cfg.epsilon
    )
    X_test_cb = stack_anomaly_feature(X_test_proc, test_anom)

    probs = catboost_model.predict_proba(X_test_cb)[:, 1]
    threshold = (
        float(threshold_override)
        if threshold_override is not None
        else float(artifacts.get("optimal_threshold", 0.5))
    )
    return build_prediction_output(df_features, probs, threshold=threshold)
