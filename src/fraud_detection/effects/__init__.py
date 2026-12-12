"""Side-effect layer: config loading, disk I/O, model fitting, and plot rendering."""

from fraud_detection.effects.config import load_pipeline_config
from fraud_detection.effects.io import (
    current_timestamp_tag,
    ensure_dir,
    load_artifacts,
    read_transactions_csv,
    resolve_latest_model_path,
    save_artifacts,
    save_training_outputs,
    save_versioned_model,
    write_csv,
    write_json,
)
from fraud_detection.effects.modeling import (
    predict_with_artifacts,
    run_temporal_cv,
    train_final_pipeline,
)
from fraud_detection.effects.plots import generate_eda_plots, save_mean_pr_curve_plot

__all__ = [
    "current_timestamp_tag",
    "ensure_dir",
    "generate_eda_plots",
    "load_artifacts",
    "load_pipeline_config",
    "predict_with_artifacts",
    "read_transactions_csv",
    "resolve_latest_model_path",
    "run_temporal_cv",
    "save_artifacts",
    "save_training_outputs",
    "save_versioned_model",
    "save_mean_pr_curve_plot",
    "train_final_pipeline",
    "write_csv",
    "write_json",
]
