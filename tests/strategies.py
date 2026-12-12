"""Custom Hypothesis strategies for property-based testing of the fraud pipeline."""

from hypothesis import strategies as st
import numpy as np
import pandas as pd

ESTABLISHMENT_TYPES = (
    "Pharmacy",
    "Supermarket",
    "Food & Beverage",
    "Fuel",
    "E-commerce",
    "Retail",
)
CITIES = (
    "Recife",
    "Salvador",
    "Rio de Janeiro",
    "Curitiba",
    "São Paulo",
    "Porto Alegre",
    "Belo Horizonte",
)
DEVICE_TYPES = ("mobile", "desktop", "tablet")
SHIFTS = ("madrugada", "manha", "tarde", "noite")
VALUE_CATEGORIES = ("baixo", "medio", "alto")
REGIONS = ("Nordeste", "Sudeste", "Sul")


@st.composite
def transaction_records(
    draw: st.DrawFn,
    min_rows: int = 1,
    max_rows: int = 80,
    include_target: bool = True,
    min_positive_targets: int = 0,
) -> pd.DataFrame:
    """Generate realistic, schema-valid Bronze transaction DataFrames."""
    n_rows = draw(st.integers(min_value=max(min_rows, min_positive_targets), max_value=max_rows))
    n_customers = draw(st.integers(min_value=1, max_value=min(12, n_rows)))

    base_ts = pd.Timestamp("2025-01-01 00:00:00")
    minute_offsets = draw(
        st.lists(
            st.integers(min_value=0, max_value=60 * 24 * 60),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    customer_ids = draw(
        st.lists(
            st.integers(min_value=1, max_value=n_customers),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    amounts = draw(
        st.lists(
            st.floats(min_value=0.5, max_value=1500.0, allow_nan=False, allow_infinity=False),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    temps = draw(
        st.lists(
            st.floats(min_value=5.0, max_value=42.0, allow_nan=False, allow_infinity=False),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    scores = draw(
        st.lists(
            st.integers(min_value=0, max_value=1000),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    est_types = draw(
        st.lists(st.sampled_from(ESTABLISHMENT_TYPES), min_size=n_rows, max_size=n_rows)
    )
    cities = draw(st.lists(st.sampled_from(CITIES), min_size=n_rows, max_size=n_rows))
    devices = draw(st.lists(st.sampled_from(DEVICE_TYPES), min_size=n_rows, max_size=n_rows))
    is_new_devices = draw(st.lists(st.booleans(), min_size=n_rows, max_size=n_rows))
    shifts = draw(st.lists(st.sampled_from(SHIFTS), min_size=n_rows, max_size=n_rows))
    val_cats = draw(st.lists(st.sampled_from(VALUE_CATEGORIES), min_size=n_rows, max_size=n_rows))
    regions = draw(st.lists(st.sampled_from(REGIONS), min_size=n_rows, max_size=n_rows))

    data: dict[str, object] = {
        "datahora_transacao": [
            (base_ts + pd.Timedelta(minutes=m)).strftime("%Y-%m-%d %H:%M:%S")
            for m in minute_offsets
        ],
        "nome_estabelecimento": [f"Store_{i % 5}" for i in range(n_rows)],
        "tipo_estabelecimento": est_types,
        "valor_transacao": [round(a, 2) for a in amounts],
        "nome_cliente": [f"Cliente_{cid}" for cid in customer_ids],
        "cidade": cities,
        "device_type": devices,
        "is_new_device": is_new_devices,
        "temperatura_celsius": [round(t, 1) for t in temps],
        "codigo_postal": [f"{10000 + (i * 37) % 89999}-100" for i in range(n_rows)],
        "score_interno": scores,
        "turno": shifts,
        "valor_categoria": val_cats,
        "cidade_regiao": regions,
    }

    if include_target:
        flags = draw(st.lists(st.booleans(), min_size=n_rows, max_size=n_rows))
        if min_positive_targets > 0:
            true_count = sum(1 for f in flags if f)
            for idx in range(n_rows):
                if true_count >= min_positive_targets:
                    break
                if not flags[idx]:
                    flags[idx] = True
                    true_count += 1
            # Ensure at least one negative sample as well when n_rows > min_positive_targets
            if all(flags) and n_rows > min_positive_targets:
                flags[-1] = False
        data["flag_fraude"] = flags

    return pd.DataFrame(data)


@st.composite
def score_arrays(draw: st.DrawFn, min_size: int = 2, max_size: int = 100) -> np.ndarray:
    """Generate finite numeric arrays representing raw anomaly decision scores."""
    vals = draw(
        st.lists(
            st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
            min_size=min_size,
            max_size=max_size,
        )
    )
    return np.asarray(vals, dtype=float)
