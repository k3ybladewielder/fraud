"""Property-based security regression tests for I/O, config, and validation."""

import io
import math
from pathlib import Path
import pickle
import tempfile

from hypothesis import given, settings, strategies as st
import numpy as np
import pandas as pd
import pytest

from fraud_detection.domain.types import DecisionConfig
from tests.strategies import transaction_records
from fraud_detection.effects.config import load_pipeline_config
from fraud_detection.effects.io import (
    RestrictedUnpickler,
    load_artifacts,
    resolve_latest_model_path,
    sanitize_csv_dataframe,
    save_artifacts,
    write_csv,
)
from fraud_detection.transformations.cleaning import standardize_transactions
from fraud_detection.transformations.validation import (
    SchemaValidationError,
    validate_schema,
)


class _MaliciousPayload:
    def __reduce__(self) -> tuple[object, tuple[str]]:
        import os

        return (os.system, ("echo pwned",))


@given(prefix=st.sampled_from(["=", "+", "-", "@", "\t", "\r"]), rest=st.text(max_size=20))
def test_csv_formula_prefixes_always_neutralized(prefix: str, rest: str) -> None:
    """Any string beginning with a spreadsheet formula trigger is escaped with a leading quote."""
    cell = f"{prefix}{rest}"
    df = pd.DataFrame({"nome_cliente": [cell], "valor_transacao": [10.0]})
    sanitized = sanitize_csv_dataframe(df)
    out = sanitized["nome_cliente"].iloc[0]
    assert isinstance(out, str)
    assert out.startswith("'")
    assert out[1:] == cell


@given(spaces=st.text(alphabet=" ", min_size=1, max_size=4), prefix=st.sampled_from(["=", "+", "-", "@"]))
def test_csv_formula_after_leading_spaces_neutralized(spaces: str, prefix: str) -> None:
    """Formulas preceded by ASCII spaces are also neutralized."""
    cell = f"{spaces}{prefix}SUM(A1:A2)"
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "out.csv"
        write_csv(pd.DataFrame({"nome_cliente": [cell]}), out_path)
        read_back = pd.read_csv(out_path)["nome_cliente"].iloc[0]
        assert str(read_back).startswith("'")


def test_restricted_unpickler_blocks_arbitrary_globals() -> None:
    """RestrictedUnpickler rejects non-allowlisted classes such as os.system."""
    payload = pickle.dumps(_MaliciousPayload())
    with pytest.raises(pickle.UnpicklingError, match="Disallowed pickle global"):
        RestrictedUnpickler(io.BytesIO(payload)).load()


def test_sha256_sidecar_detects_tampering() -> None:
    """Modifying a saved artifact invalidates its .sha256 sidecar and fails closed."""
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "fraud_model_20261212_000000.pkl"
        bundle = {
            "preprocessor": None,
            "isolation_forest": None,
            "catboost_model": None,
            "optimal_threshold": 0.5,
        }
        save_artifacts(bundle, model_path)  # type: ignore[arg-type]
        assert Path(f"{model_path}.sha256").exists()
        loaded = load_artifacts(model_path)
        assert loaded["optimal_threshold"] == 0.5

        # Tamper with artifact bytes
        model_path.write_bytes(model_path.read_bytes() + b"\x00")
        with pytest.raises(ValueError, match="SHA-256 integrity check failed"):
            load_artifacts(model_path)


def test_resolve_latest_model_path_rejects_symlinks_and_unversioned_files() -> None:
    """Directory scanning ignores unversioned .pkl files and rejects symlinks."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "evil.pkl").write_bytes(b"not-a-model")
        with pytest.raises(FileNotFoundError, match="No serialized model"):
            resolve_latest_model_path(root)

        target = root / "fraud_model_20261212_010101.pkl"
        target.write_bytes(b"ok")
        link = root / "fraud_model_20261212_999999.pkl"
        link.symlink_to(target)

        resolved = resolve_latest_model_path(root)
        assert resolved == target

        with pytest.raises(ValueError, match="symlinked"):
            resolve_latest_model_path(link)


@given(yaml_body=st.sampled_from(["[]", "false", "0", '"just-a-string"']))
def test_non_mapping_yaml_rejected(yaml_body: str) -> None:
    """Non-mapping top-level YAML documents are rejected rather than coerced to {}."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg_path = Path(tmpdir) / "bad.yaml"
        cfg_path.write_text(yaml_body, encoding="utf-8")
        with pytest.raises(ValueError, match="top-level YAML mapping"):
            load_pipeline_config(cfg_path)


@given(bad_prob=st.sampled_from([-0.1, 1.1, math.nan, math.inf, -math.inf]))
def test_decision_config_rejects_out_of_range_or_non_finite(bad_prob: float) -> None:
    """DecisionConfig rejects non-finite or out-of-[0,1] thresholds."""
    with pytest.raises(ValueError):
        DecisionConfig(internal_score_threshold=bad_prob)


@settings(max_examples=10, deadline=None)
@given(
    df=transaction_records(min_rows=1, max_rows=5, include_target=True),
    non_finite=st.sampled_from([np.inf, -np.inf]),
)
def test_numeric_bounds_rejects_non_finite_values(
    df: pd.DataFrame, non_finite: float
) -> None:
    """Schema validation rejects +inf/-inf in bounded numeric columns."""
    from fraud_detection.domain.schema import BRONZE_RAW_SCHEMA

    bad_df = df.copy()
    bad_df.loc[bad_df.index[0], "valor_transacao"] = non_finite
    with pytest.raises(SchemaValidationError, match="non-finite"):
        validate_schema(bad_df, BRONZE_RAW_SCHEMA)


@settings(max_examples=10, deadline=None)
@given(
    df=transaction_records(min_rows=1, max_rows=5, include_target=True),
    bad_bool=st.sampled_from(["maybe", "2", None, np.nan, 0.5]),
)
def test_standardize_transactions_rejects_invalid_booleans(
    df: pd.DataFrame, bad_bool: object
) -> None:
    """Invalid or null boolean flags raise ValueError instead of silent True coercion."""
    bad_df = df.copy()
    bad_df["is_new_device"] = bad_df["is_new_device"].astype(object)
    bad_df.loc[bad_df.index[0], "is_new_device"] = bad_bool
    with pytest.raises(ValueError):
        standardize_transactions(bad_df, has_target=True)
