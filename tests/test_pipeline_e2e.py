"""Property-based end-to-end test: CV -> Train -> Versioned Artefacts -> Reload -> Predict."""

import json
from pathlib import Path
import tempfile

from hypothesis import given, settings
import pandas as pd

from fraud_detection.domain.constants import PREDICTION_OUTPUT_COLUMNS
from fraud_detection.domain.types import ModelConfig
from fraud_detection.effects.io import (
    load_artifacts,
    resolve_latest_model_path,
    save_training_outputs,
    save_versioned_model,
)
from fraud_detection.effects.modeling import (
    predict_with_artifacts,
    run_temporal_cv,
    train_final_pipeline,
)
from fraud_detection.transformations.evaluation import build_validation_report_payload
from fraud_detection.transformations.features import build_fraud_features
from tests.strategies import transaction_records


@settings(max_examples=3, deadline=None)
@given(
    train_raw=transaction_records(min_rows=80, max_rows=100, include_target=True, min_positive_targets=16),
    test_raw=transaction_records(min_rows=10, max_rows=25, include_target=False),
)
def test_end_to_end_pipeline_contract_and_roundtrip(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
) -> None:
    # Ensure both classes exist in each temporal split window for synthetic inputs
    sorted_idx = pd.to_datetime(train_raw["datahora_transacao"]).sort_values().index
    train_balanced = train_raw.loc[sorted_idx].reset_index(drop=True)
    for pos in range(0, len(train_balanced), 8):
        train_balanced.loc[pos, "flag_fraude"] = True
        if pos + 1 < len(train_balanced):
            train_balanced.loc[pos + 1, "flag_fraude"] = False

    train_silver = build_fraud_features(train_balanced, has_target=True)
    test_silver = build_fraud_features(test_raw, has_target=False)

    cfg = ModelConfig(
        n_splits=3,
        iso_estimators_cv=10,
        iso_estimators_final=10,
        catboost_iterations=10,
        verbose=0,
    )

    cv_out = run_temporal_cv(train_silver, config=cfg)
    assert len(cv_out["fold_evaluations"]) == 3
    assert 0.0 <= cv_out["mean_roc_auc"] <= 1.0
    assert 0.0 <= cv_out["mean_pr_auc"] <= 1.0

    threshold = cv_out["threshold_result"].optimal_threshold
    artifacts = train_final_pipeline(train_silver, optimal_threshold=threshold, config=cfg)

    with tempfile.TemporaryDirectory() as tmpdir:
        models_dir = Path(tmpdir) / "artefacts" / "models"
        outputs_dir = Path(tmpdir) / "artefacts" / "outputs"
        tag = "20261212_112000"

        saved_model = save_versioned_model(artifacts, models_dir=models_dir, timestamp_tag=tag)
        assert saved_model.name == f"fraud_model_{tag}.pkl"
        assert resolve_latest_model_path(models_dir) == saved_model

        report_payload = build_validation_report_payload(
            cv_out, timestamp_tag=tag, model_path=str(saved_model)
        )
        saved_outputs = save_training_outputs(
            report_payload=report_payload,
            monthly_df=cv_out["monthly_report"],
            outputs_dir=outputs_dir,
            timestamp_tag=tag,
        )
        assert saved_outputs["metrics_json"].name == f"training_metrics_{tag}.json"
        loaded_json = json.loads(saved_outputs["metrics_json"].read_text(encoding="utf-8"))
        assert loaded_json["timestamp"] == tag

        loaded = load_artifacts(models_dir)
        preds = predict_with_artifacts(test_silver, artifacts=loaded)
        assert len(preds) == len(test_raw)
        assert tuple(preds.columns) == PREDICTION_OUTPUT_COLUMNS
        assert ((preds["fraud_probability"] >= 0.0) & (preds["fraud_probability"] <= 1.0)).all()
        assert set(preds["pred_fraud_int"].unique()).issubset({0, 1})
