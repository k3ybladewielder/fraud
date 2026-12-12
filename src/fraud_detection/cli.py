"""Modular CLI orchestrating EDA, temporal validation, training, and inference."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
from typing import Sequence

from sklearn.metrics import classification_report

from fraud_detection.domain.constants import DEFAULT_CONFIG_PATH
from fraud_detection.domain.types import ModelConfig, PipelineConfig
from fraud_detection.effects.config import load_pipeline_config
from fraud_detection.effects.io import (
    current_timestamp_tag,
    load_artifacts,
    read_transactions_csv,
    resolve_latest_model_path,
    save_artifacts,
    save_training_outputs,
    save_versioned_model,
    write_csv,
)
from fraud_detection.effects.modeling import (
    predict_with_artifacts,
    run_temporal_cv,
    train_final_pipeline,
)
from fraud_detection.effects.plots import generate_eda_plots, save_mean_pr_curve_plot
from fraud_detection.transformations.eda import (
    compute_amount_ratio_quantiles,
    compute_censorship_zone_comparison,
    compute_dataset_overview,
    compute_fraud_rate_by_group,
    compute_hourly_acf,
    compute_impossible_travel_stats,
    compute_leakage_correlations,
    compute_micro_to_macro_stats,
    prepare_eda_frame,
)
from fraud_detection.transformations.evaluation import (
    assign_decision_action,
    build_validation_report_payload,
)
from fraud_detection.transformations.features import build_fraud_features


def _resolve_pipeline_config(args: argparse.Namespace) -> PipelineConfig:
    config_arg = getattr(args, "config", None)
    if config_arg is None:
        default_path = Path(DEFAULT_CONFIG_PATH)
        if default_path.exists():
            return load_pipeline_config(default_path)
        return PipelineConfig()
    return load_pipeline_config(Path(config_arg))


def _validate_threshold_arg(value: float | None) -> float | None:
    if value is None:
        return None
    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValueError(f"--threshold must be finite and in [0.0, 1.0], got {value}.")
    return float(value)


def _apply_model_overrides(cfg: ModelConfig, args: argparse.Namespace) -> ModelConfig:
    updates: dict[str, object] = {}
    for attr, arg_name in (
        ("n_splits", "n_splits"),
        ("iso_estimators_cv", "iso_estimators"),
        ("iso_estimators_final", "iso_estimators"),
        ("iso_contamination", "iso_contamination"),
        ("catboost_iterations", "iterations"),
        ("catboost_learning_rate", "learning_rate"),
        ("catboost_depth", "depth"),
        ("random_state", "random_state"),
        ("verbose", "verbose"),
    ):
        val = getattr(args, arg_name, None)
        if val is not None:
            updates[attr] = val
    if getattr(args, "no_chronological_cv", False):
        updates["chronological_cv"] = False
    return replace(cfg, **updates) if updates else cfg


def cmd_eda(args: argparse.Namespace) -> int:
    """Execute pure EDA transformations and optionally regenerate PNG plots."""
    cfg = _resolve_pipeline_config(args)
    input_csv = args.input_csv or cfg.paths.train_csv
    plots_dir = args.plots_dir or cfg.paths.plots_dir

    df_raw = read_transactions_csv(input_csv)
    overview = compute_dataset_overview(df_raw)
    print("=== Dataset Overview ===")
    print(json.dumps(overview, indent=2))

    print("\n=== Fraud Rate by Establishment Type ===")
    print(compute_fraud_rate_by_group(df_raw, "tipo_estabelecimento").to_string(index=False))

    print("\n=== Fraud Rate by City ===")
    print(compute_fraud_rate_by_group(df_raw, "cidade").to_string(index=False))

    acf_df = compute_hourly_acf(df_raw, nlags=cfg.eda.acf_default_lags)
    print("\n=== Key Autocorrelation Lags (1h, 24h, 48h) ===")
    print(acf_df[acf_df["lag_hours"].isin([1, 24, 48])].to_string(index=False))

    print("\n=== Amount Ratio Quantiles ===")
    print(compute_amount_ratio_quantiles(df_raw).to_string(index=False))

    _, censor_summary = compute_censorship_zone_comparison(
        df_raw, window_days=cfg.eda.censorship_window_days
    )
    print(f"\n=== Censorship Zone (Last {cfg.eda.censorship_window_days} Days) ===")
    print(censor_summary.to_string(index=False))

    _, micro_summary = compute_micro_to_macro_stats(
        df_raw,
        micro_max=cfg.eda.micro_tx_max_amount,
        macro_min=cfg.eda.macro_tx_min_amount,
    )
    print("\n=== Micro-to-Macro Pattern ===")
    print(micro_summary.to_string(index=False))

    _, travel_summary = compute_impossible_travel_stats(
        df_raw, max_minutes=cfg.eda.impossible_travel_max_minutes
    )
    print(f"\n=== Impossible Travel (<{cfg.eda.impossible_travel_max_minutes:.0f} min) ===")
    print(travel_summary.to_string(index=False))

    prepared = prepare_eda_frame(df_raw)
    print("\n=== Data Leakage Correlation Audit ===")
    print(compute_leakage_correlations(prepared).to_string())

    if args.generate_plots:
        saved_paths = generate_eda_plots(df_raw, plots_dir=plots_dir)
        print(f"\nGenerated {len(saved_paths)} EDA plots in '{plots_dir}'.")

    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """Run temporal cross-validation, threshold optimization, and save versioned metrics."""
    cfg = _resolve_pipeline_config(args)
    train_csv = args.train_csv or cfg.paths.train_csv
    outputs_dir = args.outputs_dir or cfg.paths.outputs_dir
    plots_dir = args.plots_dir or cfg.paths.plots_dir
    model_cfg = _apply_model_overrides(cfg.model, args)
    timestamp_tag = current_timestamp_tag()

    df_raw = read_transactions_csv(train_csv)
    df_features = build_fraud_features(df_raw, has_target=True, feature_cfg=cfg.features)

    cv_out = run_temporal_cv(
        df_features,
        config=model_cfg,
        feature_cfg=cfg.features,
        decision_cfg=cfg.decision,
    )
    print("=== Temporal Cross-Validation Folds ===")
    for fold_eval in cv_out["fold_evaluations"]:
        print(
            f"Fold {fold_eval.fold} | Train: {fold_eval.train_size} | "
            f"Val: {fold_eval.val_size} | ROC-AUC: {fold_eval.roc_auc:.4f} | "
            f"PR-AUC: {fold_eval.pr_auc:.4f}"
        )

    th = cv_out["threshold_result"]
    print(
        f"\nMean ROC-AUC: {cv_out['mean_roc_auc']:.4f} | "
        f"Mean PR-AUC: {cv_out['mean_pr_auc']:.4f} +/- {cv_out['std_pr_auc']:.3f}"
    )
    print(
        f"Optimal F1 Threshold: {th.optimal_threshold:.4f} "
        f"(F1={th.best_f1:.4f}, Precision={th.precision_at_threshold:.4f}, "
        f"Recall={th.recall_at_threshold:.4f})"
    )

    val_df = cv_out["validation_df"]
    print("\n=== Classification Report (Out-of-Fold Validation) ===")
    print(classification_report(val_df["true_label"], val_df["pred_eval"].astype(int)))

    print("=== Monthly Comparison vs. Legacy Internal Score ===")
    print(cv_out["monthly_report"].to_string(index=False))
    print("\n=== Financial & Detection Gains Summary ===")
    print(json.dumps(cv_out["gains_summary"], indent=2))

    report_payload = build_validation_report_payload(
        cv_out,
        timestamp_tag=timestamp_tag,
        extra_metadata={"train_csv": train_csv, "config_path": cfg.config_path},
    )
    saved_outputs = save_training_outputs(
        report_payload=report_payload,
        monthly_df=cv_out["monthly_report"],
        outputs_dir=outputs_dir,
        timestamp_tag=timestamp_tag,
        metrics_prefix="validation_metrics",
    )
    print(f"\nSaved versioned validation outputs:")
    for key, out_path in saved_outputs.items():
        print(f"  - {key}: {out_path}")

    if args.save_pr_plot:
        pr_path = Path(plots_dir) / "mean_precision_recall_curve.png"
        save_mean_pr_curve_plot(val_df, pr_path)
        print(f"Saved PR curve plot to '{pr_path}'.")

    return 0


def cmd_train(args: argparse.Namespace) -> int:
    """Train the two-stage stacked model and save versioned model + training outputs."""
    cfg = _resolve_pipeline_config(args)
    train_csv = args.train_csv or cfg.paths.train_csv
    models_dir = args.models_dir or cfg.paths.models_dir
    outputs_dir = args.outputs_dir or cfg.paths.outputs_dir
    model_cfg = _apply_model_overrides(cfg.model, args)
    timestamp_tag = current_timestamp_tag()

    df_raw = read_transactions_csv(train_csv)
    df_features = build_fraud_features(df_raw, has_target=True, feature_cfg=cfg.features)

    cv_summary: dict = {}
    cv_out: dict | None = None
    if args.threshold is not None:
        optimal_threshold = _validate_threshold_arg(args.threshold)
        assert optimal_threshold is not None
        print(f"Using provided threshold: {optimal_threshold:.4f} (skipping CV)")
    else:
        print("Running temporal CV to calibrate optimal decision threshold...")
        cv_out = run_temporal_cv(
            df_features,
            config=model_cfg,
            feature_cfg=cfg.features,
            decision_cfg=cfg.decision,
        )
        optimal_threshold = cv_out["threshold_result"].optimal_threshold
        cv_summary = {
            "mean_roc_auc": cv_out["mean_roc_auc"],
            "mean_pr_auc": cv_out["mean_pr_auc"],
            "std_pr_auc": cv_out["std_pr_auc"],
            "optimal_threshold": optimal_threshold,
            "gains_summary": cv_out["gains_summary"],
        }
        print(
            f"CV Complete | Mean ROC-AUC: {cv_out['mean_roc_auc']:.4f} | "
            f"Mean PR-AUC: {cv_out['mean_pr_auc']:.4f} | "
            f"Optimal Threshold: {optimal_threshold:.4f}"
        )

    print("Training final stacked model on 100% of training data...")
    artifacts = train_final_pipeline(
        df_features=df_features,
        optimal_threshold=optimal_threshold,
        config=model_cfg,
        feature_cfg=cfg.features,
        cv_summary=cv_summary,
    )

    if args.artifacts_path is not None:
        saved_model_path = save_artifacts(artifacts, args.artifacts_path)
    else:
        saved_model_path = save_versioned_model(
            artifacts,
            models_dir=models_dir,
            timestamp_tag=timestamp_tag,
        )

    if cv_out is not None:
        report_payload = build_validation_report_payload(
            cv_out,
            timestamp_tag=timestamp_tag,
            model_path=str(saved_model_path),
            extra_metadata={
                "train_csv": train_csv,
                "training_rows": int(len(df_features)),
                "config_path": cfg.config_path,
            },
        )
        monthly_df = cv_out["monthly_report"]
    else:
        report_payload = {
            "timestamp": timestamp_tag,
            "model_path": str(saved_model_path),
            "optimal_threshold": optimal_threshold,
            "training_rows": int(len(df_features)),
            "train_csv": train_csv,
            "cv_skipped": True,
        }
        monthly_df = None

    saved_outputs = save_training_outputs(
        report_payload=report_payload,
        monthly_df=monthly_df,
        outputs_dir=outputs_dir,
        timestamp_tag=timestamp_tag,
        metrics_prefix="training_metrics",
    )

    print(f"Model saved successfully to '{saved_model_path}'.")
    for key, out_path in saved_outputs.items():
        print(f"Training output ({key}) saved to '{out_path}'.")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    """Load saved artifacts (explicit or latest versioned) and score new transactions."""
    cfg = _resolve_pipeline_config(args)
    input_csv = args.input_csv or cfg.paths.test_csv
    artifact_target = args.artifacts_path or cfg.paths.models_dir
    output_csv = args.output_csv or cfg.paths.predictions_csv

    resolved_model_path = resolve_latest_model_path(artifact_target)
    artifacts = load_artifacts(resolved_model_path)
    df_raw = read_transactions_csv(input_csv)
    df_features = build_fraud_features(df_raw, has_target=False, feature_cfg=cfg.features)

    threshold_override = _validate_threshold_arg(args.threshold)
    predictions = predict_with_artifacts(
        df_features,
        artifacts=artifacts,
        threshold_override=threshold_override,
        feature_cfg=cfg.features,
    )
    threshold_used = (
        threshold_override
        if threshold_override is not None
        else float(artifacts.get("optimal_threshold", 0.5))
    )

    actions = predictions["fraud_probability"].apply(
        lambda p: assign_decision_action(
            float(p),
            optimal_threshold=threshold_used,
            review_low=cfg.decision.review_prob_low,
            review_high=cfg.decision.review_prob_high,
        )
    )
    action_counts = actions.value_counts().to_dict()

    out_path = write_csv(predictions, output_csv)
    total = len(predictions)
    flagged = int(predictions["pred_fraud_int"].sum())
    print("=== Inference Summary ===")
    print(f"Model loaded: {resolved_model_path}")
    print(f"Threshold used: {threshold_used:.4f}")
    print(f"Total transactions analyzed: {total}")
    print(f"Potential frauds flagged: {flagged} ({(flagged / total * 100):.2f}%)")
    print(f"Decision routing breakdown: {action_counts}")
    print(f"Predictions written to '{out_path}'.")
    return 0


def cmd_run_all(args: argparse.Namespace) -> int:
    """Run full pipeline end-to-end: EDA -> Validation -> Train -> Predict."""
    cfg = _resolve_pipeline_config(args)
    train_csv = args.train_csv or cfg.paths.train_csv
    test_csv = args.test_csv or cfg.paths.test_csv
    models_dir = args.models_dir or cfg.paths.models_dir
    outputs_dir = args.outputs_dir or cfg.paths.outputs_dir
    output_csv = args.output_csv or cfg.paths.predictions_csv
    plots_dir = args.plots_dir or cfg.paths.plots_dir
    model_cfg = _apply_model_overrides(cfg.model, args)
    timestamp_tag = current_timestamp_tag()

    cmd_eda(
        argparse.Namespace(
            config=args.config,
            input_csv=train_csv,
            plots_dir=plots_dir,
            generate_plots=args.generate_plots,
        )
    )

    df_train_raw = read_transactions_csv(train_csv)
    df_train_features = build_fraud_features(
        df_train_raw, has_target=True, feature_cfg=cfg.features
    )

    cv_out = run_temporal_cv(
        df_train_features,
        config=model_cfg,
        feature_cfg=cfg.features,
        decision_cfg=cfg.decision,
    )
    optimal_threshold = cv_out["threshold_result"].optimal_threshold
    print(
        f"\n[Pipeline] CV ROC-AUC={cv_out['mean_roc_auc']:.4f} | "
        f"PR-AUC={cv_out['mean_pr_auc']:.4f} | Optimal Threshold={optimal_threshold:.4f}"
    )

    if args.generate_plots:
        save_mean_pr_curve_plot(
            cv_out["validation_df"],
            Path(plots_dir) / "mean_precision_recall_curve.png",
        )

    artifacts = train_final_pipeline(
        df_features=df_train_features,
        optimal_threshold=optimal_threshold,
        config=model_cfg,
        feature_cfg=cfg.features,
        cv_summary={
            "mean_roc_auc": cv_out["mean_roc_auc"],
            "mean_pr_auc": cv_out["mean_pr_auc"],
            "std_pr_auc": cv_out["std_pr_auc"],
            "gains_summary": cv_out["gains_summary"],
        },
    )
    if args.artifacts_path is not None:
        saved_model_path = save_artifacts(artifacts, args.artifacts_path)
    else:
        saved_model_path = save_versioned_model(
            artifacts,
            models_dir=models_dir,
            timestamp_tag=timestamp_tag,
        )

    report_payload = build_validation_report_payload(
        cv_out,
        timestamp_tag=timestamp_tag,
        model_path=str(saved_model_path),
        extra_metadata={
            "train_csv": train_csv,
            "test_csv": test_csv,
            "training_rows": int(len(df_train_features)),
            "config_path": cfg.config_path,
        },
    )
    saved_outputs = save_training_outputs(
        report_payload=report_payload,
        monthly_df=cv_out["monthly_report"],
        outputs_dir=outputs_dir,
        timestamp_tag=timestamp_tag,
        metrics_prefix="training_metrics",
    )

    df_test_raw = read_transactions_csv(test_csv)
    df_test_features = build_fraud_features(
        df_test_raw, has_target=False, feature_cfg=cfg.features
    )
    predictions = predict_with_artifacts(
        df_test_features, artifacts=artifacts, feature_cfg=cfg.features
    )
    out_path = write_csv(predictions, output_csv)
    print(
        f"[Pipeline] Scored {len(predictions)} test rows -> {int(predictions['pred_fraud_int'].sum())} flagged.\n"
        f"  - Predictions: {out_path}\n"
        f"  - Model: {saved_model_path}\n"
        f"  - Outputs: {', '.join(str(p) for p in saved_outputs.values())}"
    )
    return 0


def _add_config_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        default=None,
        help=f"Path to YAML configuration file (default: {DEFAULT_CONFIG_PATH} if present).",
    )


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--n-splits", type=int, default=None)
    parser.add_argument("--iso-estimators", type=int, default=None)
    parser.add_argument("--iso-contamination", type=float, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--random-state", type=int, default=None)
    parser.add_argument("--no-chronological-cv", action="store_true")
    parser.add_argument("--verbose", type=int, default=None)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for all pipeline subcommands."""
    parser = argparse.ArgumentParser(
        prog="fraud-pipeline",
        description="Data-Oriented Fraud Detection Pipeline (Isolation Forest + CatBoost).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # eda
    eda_p = subparsers.add_parser("eda", help="Run diagnostic EDA metrics and optional plots.")
    _add_config_arg(eda_p)
    eda_p.add_argument("--input-csv", default=None)
    eda_p.add_argument("--plots-dir", default=None)
    eda_p.add_argument("--generate-plots", action="store_true")
    eda_p.set_defaults(func=cmd_eda)

    # validate
    val_p = subparsers.add_parser("validate", help="Run TimeSeriesSplit CV and save metrics.")
    _add_config_arg(val_p)
    val_p.add_argument("--train-csv", default=None)
    val_p.add_argument("--outputs-dir", default=None)
    val_p.add_argument("--plots-dir", default=None)
    val_p.add_argument("--save-pr-plot", action="store_true")
    _add_model_args(val_p)
    val_p.set_defaults(func=cmd_validate)

    # train
    train_p = subparsers.add_parser("train", help="Train final stacked pipeline and version outputs.")
    _add_config_arg(train_p)
    train_p.add_argument("--train-csv", default=None)
    train_p.add_argument("--models-dir", default=None)
    train_p.add_argument("--outputs-dir", default=None)
    train_p.add_argument(
        "--artifacts-path",
        default=None,
        help="Optional explicit .pkl file path overriding versioned models_dir output.",
    )
    train_p.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional pre-calibrated threshold to skip CV and train directly.",
    )
    _add_model_args(train_p)
    train_p.set_defaults(func=cmd_train)

    # predict
    pred_p = subparsers.add_parser("predict", help="Score new transactions with saved artifacts.")
    _add_config_arg(pred_p)
    pred_p.add_argument("--input-csv", default=None)
    pred_p.add_argument(
        "--artifacts-path",
        default=None,
        help="Explicit .pkl file or directory containing versioned models (default: config models_dir).",
    )
    pred_p.add_argument("--output-csv", default=None)
    pred_p.add_argument("--threshold", type=float, default=None)
    pred_p.set_defaults(func=cmd_predict)

    # run-all
    all_p = subparsers.add_parser("run-all", help="Execute EDA, CV, training, and inference.")
    _add_config_arg(all_p)
    all_p.add_argument("--train-csv", default=None)
    all_p.add_argument("--test-csv", default=None)
    all_p.add_argument("--models-dir", default=None)
    all_p.add_argument("--outputs-dir", default=None)
    all_p.add_argument("--artifacts-path", default=None)
    all_p.add_argument("--output-csv", default=None)
    all_p.add_argument("--plots-dir", default=None)
    all_p.add_argument("--generate-plots", action="store_true")
    _add_model_args(all_p)
    all_p.set_defaults(func=cmd_run_all)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
