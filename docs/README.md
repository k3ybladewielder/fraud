> **Language / Idioma / 语言:** **English (Official)** | [Português (PT-BR)](README.pt-BR.md) | [简体中文 (ZH-CN)](README.zh-CN.md)

# Scalable Fraud Detection ML Pipeline with Stacked Architecture & Data-Oriented Programming

An end-to-end Machine Learning system for transactional fraud detection, engineered as decoupled modules following **Data-Oriented Programming (DOP)** principles — cleanly separating immutable data contracts (`domain/`), pure functional transformations (`transformations/`), and side-effectful I/O, model training, and visualization (`effects/`).

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Summary of Key Findings](#2-summary-of-key-findings)
3. [Proposed Solution](#3-proposed-solution)
4. [Key Gains & Outcomes](#4-key-gains--outcomes)
5. [Software Architecture (DOP)](#5-software-architecture-dop)
6. [Production System Design (Sub-100ms)](#6-production-system-design-sub-100ms)
7. [How to Run the Pipeline with `uv`](#7-how-to-run-the-pipeline-with-uv)
8. [Loading and Using the Saved Model in Python](#8-loading-and-using-the-saved-model-in-python)
9. [Property-Based Testing](#9-property-based-testing)

---

## 1. Problem Statement

The Fraud Prevention team at a financial institution relied on a well-established process to review suspicious transactions. However, rapid growth in transaction volume rendered this predominantly manual triage inefficient, slow, and unscalable.

This operational bottleneck creates a **dual business impact**:
- **Direct Financial Losses:** Undetected fraud translates directly into monetary losses and chargeback costs.
- **Legitimate Customer Friction:** False positives wrongly block valid purchases, harming customer trust and conversion.

Furthermore, diagnostic auditing revealed that the **legacy internal risk score (`score_interno`)** suffered from severe concept drift and virtually zero linear correlation (`-0.000723`) with actual fraud, calling for an automated ML solution capable of capturing non-linear patterns, resisting adversarial drift, and prioritizing human review queues under strict latency constraints.

---

## 2. Summary of Key Findings

Exploratory analysis across **523,525 transactions in 2025** (`26,214` unique customers, `3.91%` overall fraud prevalence) uncovered key behavioral and structural signals:

- **Sectoral & Regional Risk Pockets:** `Fuel` (`7.5%`) and `Food & Beverage` (`6.6%`) lead fraud incidence; in Rio de Janeiro and São Paulo, `Fuel` surges to **`~20%`** of transactions.
- **Q4 Structural Break (*Adversarial Drift*):** STL decomposition confirms a trend jump from `3.5%–4.5%` (Jan–Oct) to `5%–6%` (Nov–Dec) with daily peaks up to `7%`, despite flat daily transaction volume (`1,427–1,439` TPD).
- **End-of-Day Automation:** A systematic daily spike **above `30%`** occurs between `23:00` and `23:59`, backed by massive hourly autocorrelation at **Lag 24 (`0.9228`)** and **Lag 48 (`0.9232`)**.
- **Nighttime New-Device Anomaly:** Transactions with `is_new_device=True` during the night shift surge past **`34%` fraud on mobile** (and `> 20%` on desktop).
- **Legacy Score Breakdown:** `score_interno` exhibits overlapping uniform distributions (`0–1000`) across both classes with no consistent discriminatory power.

> **Full diagnostic report with all 15 plots:** see [EDA Key Findings (EN-US)](FINDINGS.md).

---

## 3. Proposed Solution

### 3.1 EDA-Driven Feature Engineering

The pure function `build_fraud_features()` transforms raw *Bronze* records into validated *Silver* behavioral features across four pillars:
1. **Temporal & Cyclical Encodings:** `hour`, `day_of_week`, `hour_sin`, and `hour_cos` (preserving circular continuity from hour 23 to hour 0).
2. **Systemic Risk Flags:** `is_hour_23` and `is_lunch_time` (`12:00–14:00`).
3. **Per-Customer Velocity & History:** deterministic per-customer chronological sorting to compute `delta_t_min`, `amount_ratio`, and `tx_sequence_index` (account maturity proxy).
4. **High-Risk Interaction:** `is_new_night_device` (`is_new_device & (turno == 'noite')`).

### 3.2 Leak-Free Preprocessing

Encapsulated inside a Scikit-Learn `ColumnTransformer`:
- **Numeric & Binary Features:** `SimpleImputer(strategy="median")`.
- **Categorical Features:** `SimpleImputer(strategy="constant", fill_value="missing")` followed by Bayesian-smoothed `TargetEncoder(smooth="auto", target_type="binary")`.

### 3.3 Two-Stage Stacked Modeling Architecture

1. **Stage 1 — Unsupervised Anomaly Extraction (`IsolationForest`):** Generates a continuous normalized anomaly rate in `[0, 1]` to capture structural deviations and zero-day attack patterns as a meta-feature.
2. **Stage 2 — Supervised Classification (`CatBoostClassifier`):** Uses **Ordered Boosting** (preventing statistical target leak and overfitting under severe class imbalance) and **symmetric (*oblivious*) trees** for microsecond-scale inference (`iterations=300`, `learning_rate=0.05`, `depth=6`, `auto_class_weights="Balanced"`).

### 3.4 Temporal Validation & Threshold Calibration

- **`TimeSeriesSplit` (6 folds):** Preprocessor and `IsolationForest` are fitted strictly inside each training fold with zero future leakage.
- **Threshold Optimization:** `optimal_threshold` is calibrated on out-of-fold Precision-Recall curves by maximizing F1-Score.
- **Operational Routing:** Maps probabilities to `APPROVE`, `REVIEW` (prioritized analyst queue for borderline scores), and `DECLINE`.

---

## 4. Key Gains & Outcomes

<p align="center">
  <img src="../plots/mean_precision_recall_curve.png" alt="Time Series Split - Mean Precision-Recall Curve Across Folds" width="520" />
</p>

| Metric | Outcome | Notes |
| :--- | :--- | :--- |
| **PR-AUC (Temporal CV)** | **`0.6559 ± 0.013`** (`0.6567 ± 0.012` aggregated curve) | **~17× higher** than the No-Skill Baseline (`0.0393`); sustains `> 0.75` precision up to `40%–50%` recall |
| **Mean ROC-AUC (6 Folds)** | **`0.9828`** | Strong class separation with tight cross-fold stability |
| **Detection Lift vs. Internal Score** | **`+18.27 p.p.` average** | Monthly gain ranging from **`+16.96 p.p.`** (min) to **`+19.83 p.p.`** (max) |
| **Direct Financial Savings** | **`R$ 14,983.00/month` average** | Monthly avoided fraud between **`R$ 13,588.44`** (min) and **`R$ 16,078.08`** (max) |
| **Estimated Minimum Annual Impact** | **`R$ 179,796.00/year`** | Direct chargeback loss reduction over the legacy score |
| **Jan 2026 Batch Inference** | **`44,451` transactions in `< 1s`** | `1,961` potential frauds flagged (`4.41%`) and `95.59%` legitimate (`577 ms` notebook wall time) |

---

## 5. Software Architecture (DOP)

```text
cases/fraud/
├── config.yaml                      # Central YAML configuration (relative paths & hyperparameters)
├── pyproject.toml                   # Dependencies, CLI script, and pytest/setuptools config
├── main.py                          # Direct wrapper delegating to fraud_detection.cli
├── artefacts/
│   ├── models/                      # Versioned trained models (fraud_model_<YYYYMMDD_HHMMSS>.pkl)
│   └── outputs/                     # Versioned CV/training metrics JSON & monthly comparison CSV
├── docs/                            # Documentation (EN-US official, PT-BR, ZH-CN) + FINDINGS
├── plots/                           # EDA and evaluation PNG charts
├── src/fraud_detection/
│   ├── cli.py                       # Subcommands: eda, validate, train, predict, run-all
│   ├── domain/                      # PURE DATA: constants.py, schema.py, types.py
│   ├── transformations/             # PURE LOGIC: validation.py, cleaning.py, features.py, eda.py, preprocessing.py, evaluation.py
│   └── effects/                     # SIDE EFFECTS: config.py, io.py, modeling.py, plots.py
└── tests/                           # Property-based tests (Hypothesis + pytest)
```

- `domain/` and `transformations/` **never perform I/O** and **never mutate DataFrames** (`.copy()`, `.assign()`, `.pipe()`).
- Declarative contracts (`BRONZE_RAW_SCHEMA`, `BRONZE_INFERENCE_SCHEMA`, `SILVER_FEATURE_SCHEMA`, `GOLD_PREDICTION_SCHEMA`) are enforced at stage boundaries.

**Why DOP in this pipeline:**
- **Reproducibility & Determinism:** Pure functions guarantee identical outputs for identical inputs with zero hidden global state.
- **No Side-Effect Bugs:** Immutable transformations eliminate silent in-place DataFrame mutations across notebook cells or pipeline steps.
- **High Testability:** Separating pure logic from I/O lets property-based tests (`Hypothesis`) validate invariants across thousands of synthetic inputs in seconds without mocking disks or models.
- **Fail-Fast Data Contracts:** Explicit Bronze/Silver/Gold schemas catch missing columns, unexpected nulls, or out-of-range values before training or inference.
- **Easy Evolution:** Swapping storage, adding features, or exposing a new serving layer (CLI, batch, or API) only touches `effects/` without rewriting business logic.

---

## 6. Production System Design (Sub-100ms)

Designed to serve the critical payment authorization path (`~16,887` TPD / `0.20` avg TPS, `4–20` peak TPS, `R$ 43.96` avg ticket):
- **Latency & Availability:** `p99 < 85 ms` (`35 ms` per-attempt timeout accommodating up to 2 retries inside a `100 ms` SLA) and `99.99%` availability.
- **Synchronous Path:** `Load Balancer` (mTLS) $\rightarrow$ stateless `API Servers` (local JWT validation) $\rightarrow$ **Redis Cluster** (`~2–5 ms`, 30-day hot cache fits in `~87 MB` RAM) $\rightarrow$ embedded **ONNX Runtime** (`~5–10 ms`) $\rightarrow$ `APPROVE` / `REVIEW` / `DECLINE`.
- **Asynchronous Path:** **Kafka** decouples decision logging to **PostgreSQL (Leader-Follower)** and atomic Redis counter updates; versioned binaries stored in Object Storage + MLflow.
- **Resilience (CAP AP):** Static rule-engine fallback if Redis times out (`< 10 ms`), in-memory ring buffer if Kafka is unavailable, and automatic `REVIEW` escalation after 2 consecutive ML timeouts.

---

## 7. How to Run the Pipeline with `uv`

Run all commands from `cases/fraud/`:

```bash
cd cases/fraud
uv sync
```

> **Central Configuration (`config.yaml`), Local Data (`.data/`), & Versioned Artefacts (`artefacts/`):** All default relative paths and pipeline hyperparameters are centralized in [`config.yaml`](../config.yaml). Commands use `--config config.yaml` by default and can override any flag via CLI. Trained models are automatically versioned by timestamp under `artefacts/models/` (`fraud_model_<YYYYMMDD_HHMMSS>.pkl`), and validation/training metrics are stored under `artefacts/outputs/` (`validation_metrics_<YYYYMMDD_HHMMSS>.json` / `training_metrics_<YYYYMMDD_HHMMSS>.json` and `monthly_comparison_<YYYYMMDD_HHMMSS>.csv`). Per `.gitignore`, `.data/` is excluded from Git commits.

### 7.1 Exploratory Data Analysis (EDA) & Plots
```bash
uv run fraud-pipeline eda --input-csv .data/transacoes_historico_2025.csv
# To regenerate all PNG charts in plots/:
uv run fraud-pipeline eda --input-csv .data/transacoes_historico_2025.csv --generate-plots --plots-dir plots
```

### 7.2 Temporal Cross-Validation & ROI Comparison
Saves timestamped CV indicators (`validation_metrics_<YYYYMMDD_HHMMSS>.json` and `monthly_comparison_<YYYYMMDD_HHMMSS>.csv`) to `artefacts/outputs/`:
```bash
uv run fraud-pipeline validate --train-csv .data/transacoes_historico_2025.csv --save-pr-plot --plots-dir plots
```
*(Pass `--iso-estimators 1000` to match the 1,000-tree CV setting from the original notebook; default is `200`.)*

### 7.3 Train from Scratch & Version Model + Training Outputs
```bash
# Calibrate threshold via temporal CV, train on 100% of 2025 data, and save versioned artefacts:
uv run fraud-pipeline train \
  --train-csv .data/transacoes_historico_2025.csv \
  --models-dir artefacts/models \
  --outputs-dir artefacts/outputs

# Or supply a known threshold directly (skips CV):
uv run fraud-pipeline train \
  --train-csv .data/transacoes_historico_2025.csv \
  --threshold 0.9067 \
  --models-dir artefacts/models \
  --outputs-dir artefacts/outputs
```

### 7.4 Load Saved Model for Inference
Loads either the latest versioned `.pkl` inside `artefacts/models/` or an explicit `.pkl` path:
```bash
uv run fraud-pipeline predict \
  --input-csv .data/transacoes_jan2026.csv \
  --artifacts-path artefacts/models \
  --output-csv .data/transacoes_jan2026_com_predicoes.csv
```

### 7.5 Run Full End-to-End Pipeline
```bash
uv run fraud-pipeline run-all \
  --train-csv .data/transacoes_historico_2025.csv \
  --test-csv .data/transacoes_jan2026.csv \
  --models-dir artefacts/models \
  --outputs-dir artefacts/outputs \
  --output-csv .data/transacoes_jan2026_com_predicoes.csv
```
*(All subcommands also work via `uv run main.py <subcommand>` or `uv run python -m fraud_detection.cli <subcommand>`.)*

---

## 8. Loading and Using the Saved Model in Python

```python
from fraud_detection.effects.io import load_artifacts, read_transactions_csv, write_csv
from fraud_detection.effects.modeling import predict_with_artifacts
from fraud_detection.transformations.evaluation import assign_decision_action
from fraud_detection.transformations.features import build_fraud_features

# Loads the latest versioned .pkl from artefacts/models (or pass a specific .pkl file path)
artifacts = load_artifacts("artefacts/models")
df_raw = read_transactions_csv(".data/transacoes_jan2026.csv")
df_features = build_fraud_features(df_raw, has_target=False)

df_predictions = predict_with_artifacts(df_features, artifacts=artifacts)
threshold = artifacts["optimal_threshold"]
df_predictions = df_predictions.assign(
    decision=df_predictions["fraud_probability"].apply(
        lambda p: assign_decision_action(float(p), optimal_threshold=threshold)
    )
)
write_csv(df_predictions, ".data/transacoes_jan2026_com_predicoes.csv")
```

---

## 9. Property-Based Testing

```bash
uv run pytest -v
```

Validates immutability, idempotency, permutation invariance, count conservation, and Bronze/Silver/Gold schema contracts using `Hypothesis`.

---

## Reference

- Guimarães, Alysson (Nov, 2026). *Design de Uma Arquitetura de Um Sistema de Machine Learning para Detecção de Fraudes Altamente Escalável*. https://k3ybladewielder.medium.com/p-6cb7053de282
