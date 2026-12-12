"""Disk I/O and versioned serialization effects for datasets, models, and metrics."""

from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import pickle
import re
from typing import Any, Mapping

import pandas as pd

from fraud_detection.domain.types import ArtifactBundle
from fraud_detection.transformations.evaluation import build_versioned_filename

_VERSIONED_MODEL_PATTERN = re.compile(r"^fraud_model_\d{8}_\d{6}\.pkl$")
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_ALLOWED_PICKLE_GLOBALS: frozenset[tuple[str, str]] = frozenset(
    {
        ("builtins", "slice"),
        ("catboost.core", "CatBoostClassifier"),
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("sklearn.compose._column_transformer", "ColumnTransformer"),
        ("sklearn.ensemble._iforest", "IsolationForest"),
        ("sklearn.impute._base", "SimpleImputer"),
        ("sklearn.pipeline", "Pipeline"),
        ("sklearn.preprocessing._target_encoder", "TargetEncoder"),
        ("sklearn.tree._classes", "ExtraTreeRegressor"),
        ("sklearn.tree._tree", "Tree"),
    }
)


class RestrictedUnpickler(pickle.Unpickler):
    """Unpickler restricted to allowlisted CatBoost/scikit-learn/NumPy globals."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _ALLOWED_PICKLE_GLOBALS:
            raise pickle.UnpicklingError(
                f"Disallowed pickle global: {module}.{name}"
            )
        return super().find_class(module, name)


def _compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checksum_sidecar(path: Path) -> Path:
    return Path(f"{path}.sha256")


def _sanitize_csv_cell(value: object) -> object:
    if not isinstance(value, str) or not value:
        return value
    stripped = value.lstrip(" \t\r\n")
    if value.startswith(_CSV_FORMULA_PREFIXES) or stripped.startswith(("=", "+", "-", "@")):
        return f"'{value}"
    return value


def sanitize_csv_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with spreadsheet formula prefixes neutralized."""
    sanitized = df.copy()
    for col in sanitized.columns:
        if pd.api.types.is_object_dtype(sanitized[col]) or pd.api.types.is_string_dtype(
            sanitized[col]
        ):
            sanitized[col] = sanitized[col].map(_sanitize_csv_cell)
    return sanitized


def current_timestamp_tag() -> str:
    """Return a local timestamp string suitable for versioned artefact filenames."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if it does not exist and return its Path."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def read_transactions_csv(path: str | Path) -> pd.DataFrame:
    """Load raw transaction CSV from disk."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Transaction CSV not found: {csv_path}")
    return pd.read_csv(csv_path)


def write_csv(df: pd.DataFrame, path: str | Path) -> Path:
    """Persist a DataFrame to CSV on disk, neutralizing formula prefixes."""
    out_path = Path(path)
    ensure_dir(out_path.parent)
    sanitize_csv_dataframe(df).to_csv(out_path, index=False)
    return out_path


def write_json(payload: Mapping[str, Any], path: str | Path) -> Path:
    """Persist a JSON-serializable mapping to disk with readable indentation."""
    out_path = Path(path)
    ensure_dir(out_path.parent)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(dict(payload), handle, indent=2, ensure_ascii=False)
    return out_path


def save_artifacts(artifacts: ArtifactBundle, path: str | Path) -> Path:
    """Serialize fitted preprocessor, Isolation Forest, CatBoost, metadata, and SHA-256 sidecar."""
    out_path = Path(path)
    ensure_dir(out_path.parent)
    with out_path.open("wb") as handle:
        pickle.dump(dict(artifacts), handle)
    checksum = _compute_sha256(out_path)
    _checksum_sidecar(out_path).write_text(
        f"{checksum}  {out_path.name}\n", encoding="utf-8"
    )
    return out_path


def save_versioned_model(
    artifacts: ArtifactBundle,
    models_dir: str | Path,
    timestamp_tag: str | None = None,
    prefix: str = "fraud_model",
) -> Path:
    """Serialize model bundle into `models_dir/<prefix>_<YYYYMMDD_HHMMSS>.pkl`."""
    tag = timestamp_tag or current_timestamp_tag()
    filename = build_versioned_filename(prefix=prefix, extension="pkl", timestamp_tag=tag)
    target = ensure_dir(models_dir) / filename
    return save_artifacts(artifacts, target)


def resolve_latest_model_path(path_or_dir: str | Path) -> Path:
    """Resolve an explicit `.pkl` path or pick the latest versioned `.pkl` inside a directory."""
    candidate = Path(path_or_dir)
    if candidate.is_symlink():
        raise ValueError(f"Refusing to load symlinked model path: {candidate}")
    if candidate.is_file():
        return candidate
    if candidate.is_dir():
        pkl_files = [
            entry
            for entry in sorted(candidate.iterdir())
            if not entry.is_symlink()
            and entry.is_file()
            and _VERSIONED_MODEL_PATTERN.match(entry.name)
        ]
        if not pkl_files:
            raise FileNotFoundError(
                f"No serialized model (fraud_model_*.pkl) found inside directory: {candidate}"
            )
        return pkl_files[-1]
    raise FileNotFoundError(f"Model artifact path or directory not found: {candidate}")


def load_artifacts(path_or_dir: str | Path) -> ArtifactBundle:
    """Load serialized pipeline artifacts using RestrictedUnpickler and optional SHA-256 verification."""
    artifact_path = resolve_latest_model_path(path_or_dir)
    sidecar = _checksum_sidecar(artifact_path)
    if sidecar.exists():
        expected_tokens = sidecar.read_text(encoding="utf-8").strip().split()
        if not expected_tokens:
            raise ValueError(f"Malformed SHA-256 sidecar file: {sidecar}")
        expected_hash = expected_tokens[0].lower()
        actual_hash = _compute_sha256(artifact_path).lower()
        if actual_hash != expected_hash:
            raise ValueError(
                f"SHA-256 integrity check failed for {artifact_path}: "
                f"expected {expected_hash}, got {actual_hash}"
            )

    raw_bytes = artifact_path.read_bytes()
    loaded = RestrictedUnpickler(io.BytesIO(raw_bytes)).load()
    if not isinstance(loaded, dict):
        raise ValueError("Artifact bundle must deserialize to a dict.")

    required_keys = {"preprocessor", "isolation_forest", "catboost_model"}
    missing = required_keys.difference(loaded.keys())
    if missing:
        raise ValueError(f"Artifact bundle missing required keys: {sorted(missing)}")
    return loaded


def save_training_outputs(
    report_payload: Mapping[str, Any],
    monthly_df: pd.DataFrame | None,
    outputs_dir: str | Path,
    timestamp_tag: str | None = None,
    metrics_prefix: str = "training_metrics",
) -> dict[str, Path]:
    """Save timestamped validation/training metrics JSON and optional monthly comparison CSV."""
    tag = timestamp_tag or current_timestamp_tag()
    out_dir = ensure_dir(outputs_dir)
    saved: dict[str, Path] = {}

    metrics_path = out_dir / build_versioned_filename(
        prefix=metrics_prefix, extension="json", timestamp_tag=tag
    )
    saved["metrics_json"] = write_json(report_payload, metrics_path)

    if monthly_df is not None and not monthly_df.empty:
        monthly_path = out_dir / build_versioned_filename(
            prefix="monthly_comparison", extension="csv", timestamp_tag=tag
        )
        saved["monthly_csv"] = write_csv(monthly_df, monthly_path)

    return saved
