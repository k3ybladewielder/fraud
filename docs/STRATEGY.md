> **Language / Idioma / 语言:** **English (Official)** | [Português (PT-BR)](STRATEGY.pt-BR.md) | [简体中文 (ZH-CN)](STRATEGY.zh-CN.md) — [Back to README](README.md) | [EDA Findings](FINDINGS.md)

# Implementation Strategy & Technical Walkthrough

This document traces the end-to-end engineering of the Fraud Detection ML Pipeline—starting from a high-level architectural overview and narrowing down step-by-step into the exact data contracts, pure transformations, two-stage stacking mechanics, temporal validation, and security-hardened I/O implemented under `cases/fraud/`.

---

## Table of Contents

1. [High-Level Overview & Architectural Pillars](#1-high-level-overview--architectural-pillars)
2. [End-to-End Execution Flow](#2-end-to-end-execution-flow)
3. [Step 1 — Configuration & Medallion Data Contracts (`domain/` & `effects/config.py`)](#3-step-1--configuration--medallion-data-contracts-domain--effectsconfigpy)
4. [Step 2 — Standardization & EDA-Driven Feature Engineering (`cleaning.py` & `features.py`)](#4-step-2--standardization--eda-driven-feature-engineering-cleaningpy--featurespy)
5. [Step 3 — Leak-Free Preprocessing (`transformations/preprocessing.py`)](#5-step-3--leak-free-preprocessing-transformationspreprocessingpy)
6. [Step 4 — Two-Stage Stacked Modeling (`effects/modeling.py`)](#6-step-4--two-stage-stacked-modeling-effectsmodelingpy)
7. [Step 5 — Temporal Cross-Validation, Threshold Calibration & ROI](#7-step-5--temporal-cross-validation-threshold-calibration--roi)
8. [Step 6 — Security-Hardened Serialization, Inference & Routing (`effects/io.py` & `cli.py`)](#8-step-6--security-hardened-serialization-inference--routing-effectsiopy--clipy)
9. [Step 7 — Property-Based Verification & Quality Gates (`tests/`)](#9-step-7--property-based-verification--quality-gates-tests)

---

## 1. High-Level Overview & Architectural Pillars

The implementation solves three simultaneous challenges uncovered during Exploratory Data Analysis on **523,525 historical transactions** (`3.91%` fraud prevalence):
1. **Severe Non-Stationarity (Q4 Adversarial Drift):** Fraud rates jump from `3.5%–4.5%` (Jan–Oct) to `5%–7%` (Nov–Dec), while the legacy `score_interno` shows near-zero linear correlation (`-0.000723`) with confirmed fraud.
2. **Non-Linear Behavioral & Temporal Signals:** Intraday spikes at `23:00–23:59` (`> 30%` fraud, ACF Lag 24 = `0.9228`), `is_new_device` during the night shift (`> 34%` on mobile), and localized `Fuel` anomalies (`~20%` in RJ and SP).
3. **Production Reliability & Reproducibility:** Every transformation must be deterministic, leak-free across time, schema-validated at boundaries, and safe to serialize and serve.

To meet these constraints, the codebase combines **three structural pillars**:

| Pillar | Implementation Choice | Modules Involved |
| :--- | :--- | :--- |
| **Data-Oriented Programming (DOP)** | Strict separation between immutable data contracts, pure DataFrame transformations (no I/O, no in-place mutation), and side-effectful orchestration. | `domain/` → `transformations/` → `effects/` |
| **Medallion Schema Contracts** | Fail-fast validation of column presence, non-nullability, and numeric bounds at Bronze, Silver, and Gold boundaries. | `domain/schema.py`, `transformations/validation.py` |
| **Two-Stage Stacked ML** | Unsupervised `IsolationForest` anomaly score stacked onto preprocessed features and consumed by `CatBoostClassifier` (*Ordered Boosting* + oblivious trees). | `transformations/preprocessing.py`, `effects/modeling.py` |

---

## 2. End-to-End Execution Flow

At the macro level, every CLI command (`eda`, `validate`, `train`, `predict`, `run-all` in `src/fraud_detection/cli.py`) flows from disk configuration and raw CSVs through pure transformations into versioned artefacts.

```mermaid
flowchart TD
    CFG["config.yaml + CLI Overrides"] --> LOAD_CFG["load_pipeline_config() -> PipelineConfig"]
    RAW_TR["Raw Historical CSV (Bronze)"] --> VAL_B1["validate_schema(BRONZE_RAW_SCHEMA)"]
    VAL_B1 --> FE_TR["build_fraud_features(has_target=True)"]
    FE_TR --> VAL_S1["validate_schema(SILVER_LABELED_FEATURE_SCHEMA)"]

    VAL_S1 --> CV["run_temporal_cv() - 6-Fold TimeSeriesSplit"]
    CV --> TH["find_optimal_f1_threshold() on OOF Predictions"]
    CV --> ROI["build_monthly_comparison_report() vs. score_interno"]

    VAL_S1 --> FINAL_FIT["train_final_pipeline() on 100% of Data"]
    TH --> FINAL_FIT
    FINAL_FIT --> BUNDLE["ArtifactBundle (Preprocessor + IsoForest + CatBoost + Bounds + Threshold)"]
    BUNDLE --> SAVE["save_versioned_model() + .sha256 Sidecar + Metrics JSON/CSV"]

    RAW_INF["New Transactions CSV (Bronze Inference)"] --> VAL_B2["validate_schema(BRONZE_INFERENCE_SCHEMA)"]
    VAL_B2 --> FE_INF["build_fraud_features(has_target=False)"]
    FE_INF --> VAL_S2["validate_schema(SILVER_FEATURE_SCHEMA)"]
    SAVE --> LOAD_ART["load_artifacts() - SHA-256 + RestrictedUnpickler"]
    LOAD_ART --> SCORE["predict_with_artifacts()"]
    VAL_S2 --> SCORE
    SCORE --> GOLD["validate_schema(GOLD_PREDICTION_SCHEMA) -> APPROVE / REVIEW / DECLINE"]
```

---

## 3. Step 1 — Configuration & Medallion Data Contracts (`domain/` & `effects/config.py`)

Before touching any rows, the pipeline establishes **immutable configuration** and **declarative schema contracts**.

### 3.1 Configuration Loading
1. `load_pipeline_config()` (`effects/config.py`) reads `config.yaml` via `yaml.safe_load()` and delegates to the pure builder `pipeline_config_from_dict()` (`domain/types.py`).
2. Every configuration group is materialized as a `@dataclass(frozen=True)`:
   - `PathsConfig`: relative paths (`train_csv`, `test_csv`, `predictions_csv`, `models_dir`, `outputs_dir`, `artifacts_path`, `plots_dir`).
   - `FeaturesConfig`: feature column lists (`numeric`, `binary`, `categorical`) and engineering constants (`hours_in_day=24.0`, `peak_fraud_hour=23`, `lunch_start_hour=12`, `lunch_end_hour=14`, `night_shift_label="noite"`, `default_delta_t_min=999999.0`, `default_amount_ratio=1.0`, `epsilon=1e-5`).
   - `EdaConfig`: diagnostic parameters (`censorship_window_days=45`, `stl_weekly_period=7`, `acf_default_lags=48`, `micro_tx_max_amount=31.0`, `macro_tx_min_amount=300.0`, `impossible_travel_max_minutes=60.0`).
   - `ModelConfig`: CV and model hyperparameters (`n_splits=6`, `chronological_cv=True`, `random_state=42`, `IsolationForest`, and `CatBoostClassifier`).
   - `DecisionConfig`: validates unit-interval bounds `[0.0, 1.0]` and `review_prob_low <= review_prob_high` in `__post_init__()`.
3. CLI flags override `ModelConfig` immutably via `dataclasses.replace()` in `_apply_model_overrides()`.

### 3.2 Medallion Schema Contracts (`domain/schema.py` & `transformations/validation.py`)
`validate_schema(df, schema)` enforces four checks without mutating `df`:
- `check_non_empty`: rejects empty DataFrames.
- `required_columns`: ensures all expected columns exist.
- `non_null_columns`: rejects unexpected `NaN`/`None` values in critical keys and engineered outputs.
- `numeric_bounds`: coerces numeric fields, verifies finiteness (no `±inf`), and enforces `(low, high)` bounds.

| Layer | Contract Name | Required Columns & Key Invariants |
| :--- | :--- | :--- |
| **Bronze (Train)** | `BRONZE_RAW_SCHEMA` | 14 base raw columns + `flag_fraude`; non-null `datahora_transacao`, `nome_cliente`, `valor_transacao`, `flag_fraude`; `valor_transacao >= 0.0`. |
| **Bronze (Score)** | `BRONZE_INFERENCE_SCHEMA` | 14 base raw columns (no target required); non-null `datahora_transacao`, `nome_cliente`, `valor_transacao`; `valor_transacao >= 0.0`. |
| **Silver (Score)** | `SILVER_FEATURE_SCHEMA` | `datahora_transacao`, `nome_cliente`, + 16 `MODEL_FEATURES`; all non-null; `hour_sin`/`hour_cos` in `[-1.0001, 1.0001]`; `delta_t_min >= 0.0`; `tx_sequence_index >= 1.0`. |
| **Silver (Train)** | `SILVER_LABELED_FEATURE_SCHEMA` | `SILVER_FEATURE_SCHEMA` + `fraude_int` constrained to `{0, 1}` via `check_binary_target()`. |
| **Gold (Output)** | `GOLD_PREDICTION_SCHEMA` | `datahora_transacao`, `nome_cliente`, `valor_transacao`, `flag_fraude`, `pred_fraud_int` in `[0, 1]`, `fraud_probability` in `[0.0, 1.0]`. |

---

## 4. Step 2 — Standardization & EDA-Driven Feature Engineering (`cleaning.py` & `features.py`)

The entry point for feature creation is `build_fraud_features(df, has_target, sort_output_chronologically, feature_cfg)`. It starts with `df.copy()` and chains pure `.pipe()` transformations so the input DataFrame is never mutated.

```mermaid
flowchart LR
    IN["Input DataFrame"] --> COPY["df.copy()"]
    COPY --> V_IN["validate_schema(Bronze)"]
    V_IN --> STD["standardize_transactions()"]
    STD --> VEL["add_velocity_and_history_features()"]
    VEL --> CYC["add_temporal_and_cyclic_features()"]
    CYC --> FLG["add_critical_risk_flags()"]
    FLG --> INT["add_interaction_features()"]
    INT --> SORT{"sort_output_chronologically?"}
    SORT -->|Yes| CHRON["sort_chronologically()"]
    SORT -->|No| V_OUT
    CHRON --> V_OUT["validate_schema(Silver) + check_binary_target()"]
```

### Detailed Transformation Mechanics
1. **Strict Type Standardization (`standardize_transactions`):**
   - Parses `datahora_transacao` with `pd.to_datetime()`.
   - Parses `is_new_device` (and `flag_fraude` when `has_target=True`) using `_coerce_strict_bool_series()`, which explicitly accepts only Python `bool`, `{0, 1}`, `{0.0, 1.0}`, or `{"true", "false", "1", "0"}`—failing immediately on `NaN` or arbitrary strings instead of silently coercing them.
   - Creates integer target `fraude_int`.
2. **Per-Customer Velocity & History (`add_velocity_and_history_features`):**
   - Calls `sort_by_customer_and_time(df)` (`[nome_cliente, datahora_transacao]`) so row order in the input CSV never alters customer lag features (guaranteeing permutation invariance).
   - Computes `delta_t_min`: elapsed minutes since the customer's previous transaction (`groupby("nome_cliente")["datahora_transacao"].shift(1)`), filled with `999999.0` on a customer's first transaction.
   - Computes `amount_ratio`: `valor_transacao / (prev_amount + 1e-5)`, filled with `1.0` on first transaction.
   - Computes `tx_sequence_index`: `groupby("nome_cliente").cumcount() + 1` as an account maturity proxy.
3. **Temporal & Cyclical Encodings (`add_temporal_and_cyclic_features`):**
   - Extracts `hour` and `day_of_week`.
   - Encodes hour on the unit circle (`angle = 2 * pi * hour / 24.0`) into `hour_sin` and `hour_cos`, preserving adjacency between `23:00` and `00:00`.
4. **Systemic Risk Flags & Interactions (`add_critical_risk_flags`, `add_interaction_features`):**
   - `is_hour_23`: `1` when `hour == 23`, capturing the automated end-of-day attack window (`> 30%` fraud rate).
   - `is_lunch_time`: `1` when `12 <= hour <= 14`, capturing the secondary intraday window (`10%–15%` fraud rate).
   - `is_new_night_device`: `1` when `is_new_device & (turno == "noite")`, capturing the `> 34%` mobile nighttime anomaly.

---

## 5. Step 3 — Leak-Free Preprocessing (`transformations/preprocessing.py`)

`extract_model_inputs()` extracts exactly the **16 `MODEL_FEATURES`** from the validated Silver DataFrame:
- **7 Numeric Features:** `valor_transacao`, `temperatura_celsius`, `hour_sin`, `hour_cos`, `delta_t_min`, `amount_ratio`, `tx_sequence_index`.
- **4 Binary Features:** `is_new_device`, `is_hour_23`, `is_lunch_time`, `is_new_night_device`.
- **5 Categorical Features:** `tipo_estabelecimento`, `turno`, `valor_categoria`, `cidade_regiao`, `device_type`.

`create_preprocessor()` builds an unfitted scikit-learn `ColumnTransformer` with two branches:
1. **`"num"` (11 numeric + binary columns):** `SimpleImputer(strategy="median")`.
2. **`"cat"` (5 categorical columns):** `SimpleImputer(strategy="constant", fill_value="missing")` $\rightarrow$ `TargetEncoder(smooth="auto", target_type="binary", random_state=42)`.

> **Why Bayesian-Smoothed `TargetEncoder`:** High-risk pockets like `Fuel` in RJ/SP require encoding categorical risk without exploding dimensionality (one-hot) or leaking rare category counts. `smooth="auto"` shrinks sparse categories toward the global fraud prior, and fitting the `ColumnTransformer` strictly inside each CV fold ensures zero target leakage from validation into training.

---

## 6. Step 4 — Two-Stage Stacked Modeling (`effects/modeling.py`)

Rather than feeding raw preprocessed features directly to a single classifier, the pipeline stacks an **unsupervised anomaly signal** onto the **supervised gradient booster**:

```mermaid
flowchart LR
    X_RAW["16 Silver Features"] --> PREP["ColumnTransformer (Fit on Train Only)"]
    PREP --> X_PROC["16 Preprocessed Numeric Features"]
    X_PROC --> ISO["Stage 1: IsolationForest (n_estimators=200, contamination=0.04)"]
    ISO --> DEC["decision_function(X_proc)"]
    DEC --> NORM["normalize_anomaly_scores() using Train s_min, s_max"]
    X_PROC --> STACK["stack_anomaly_feature() -> 17-Feature Matrix"]
    NORM --> STACK
    STACK --> CB["Stage 2: CatBoostClassifier (iterations=300, lr=0.05, depth=6, Balanced)"]
    CB --> PROB["fraud_probability in [0, 1]"]
```

### Mechanics of Both Stages
1. **Stage 1 — `IsolationForest` (`n_estimators=200`, `contamination=0.04`, `random_state=42`, `n_jobs=-1`):**
   - Fitted purely on `X_train_proc` (no target labels).
   - `decision_function()` assigns lower values to isolated/anomalous points.
   - `normalize_anomaly_scores()` maps raw scores to `[0, 1]` using the training-set bounds `(s_min, s_max)`:
     $$\text{anomaly\_rate} = 1.0 - \text{clip}\!\left(\frac{\text{score} - s_{\min}}{s_{\max} - s_{\min} + \varepsilon},\; 0.0,\; 1.0\right)$$
     storing `s_min` and `s_max` inside `ArtifactBundle` (or fold state) so validation/test rows are scaled strictly against training statistics without leakage.
   - `stack_anomaly_feature()` appends `anomaly_rate` as the **17th column** via `np.column_stack()`.
2. **Stage 2 — `CatBoostClassifier` (`iterations=300`, `learning_rate=0.05`, `depth=6`, `loss_function="Logloss"`, `auto_class_weights="Balanced"`):**
   - **Ordered Boosting:** mitigates prediction shift and statistical target leakage when combining engineered history features with target-encoded categories under `3.91%` class imbalance.
   - **Balanced Class Weights:** automatically upweights minority fraud examples inversely proportional to class frequency.
   - **Symmetric (Oblivious) Trees:** every node at a given depth evaluates the same feature split, producing compact, regularised trees with predictable microsecond-scale CPU inference.

---

## 7. Step 5 — Temporal Cross-Validation, Threshold Calibration & ROI

Because fraud exhibits strong temporal drift (especially Q4), random K-Fold CV would leak future attack patterns into past training folds. `run_temporal_cv()` enforces strict chronological evaluation across `6` expanding windows (`TimeSeriesSplit(n_splits=6)`).

```mermaid
sequenceDiagram
    autonumber
    participant CLI as CLI (cmd_validate / cmd_train)
    participant FE as build_fraud_features()
    participant CV as run_temporal_cv()
    participant Fold as Fold Loop (1..6 via TimeSeriesSplit)
    participant Eval as evaluation.py

    CLI->>FE: Transform raw CSV (Bronze -> Silver)
    FE-->>CLI: Validated Silver DataFrame
    CLI->>CV: Pass Silver DataFrame + ModelConfig
    CV->>CV: sort_chronologically() + extract_model_inputs()

    loop For each fold k in 1..6
        CV->>Fold: Split (train_idx, val_idx) preserving time order
        Fold->>Fold: Fit ColumnTransformer on train_idx, transform train & val
        Fold->>Fold: Fit IsolationForest on X_tr_proc; capture train (s_min, s_max)
        Fold->>Fold: Normalize anomaly scores & stack 17th feature
        Fold->>Fold: Fit CatBoostClassifier on X_tr_cb, predict_proba on X_val_cb
        Fold-->>CV: FoldEvaluation (ROC-AUC, PR-AUC) + val predictions
    end

    CV->>Eval: find_optimal_f1_threshold(all OOF y_true, y_prob)
    Eval-->>CV: optimal_threshold (max F1 on PR curve)
    CV->>Eval: build_monthly_comparison_report() vs. score_interno
    Eval-->>CV: Monthly capture lift + Avoided Fraud ($)
    CV-->>CLI: CV summary, optimal_threshold, monthly_report
```

### Key Evaluation Details
- **Fold Isolation:** Notice inside the loop (`effects/modeling.py`), `fold_preprocessor`, `fold_iso`, `(s_min, s_max)`, and `fold_model` are instantiated and fitted **from scratch** per fold, followed by explicit `gc.collect()` cleanup.
- **Threshold Optimization (`find_optimal_f1_threshold`):** Concatenates all 6 out-of-fold validation sets (`all_validations`) and sweeps `precision_recall_curve()` to select `optimal_threshold` maximizing F1:
  $$F_1 = \frac{2 \cdot P \cdot R}{P + R + \varepsilon}$$
- **Business ROI Benchmark (`build_monthly_comparison_report`):** Min-max normalizes legacy `score_interno` to `[0, 1]`, flags predictions `>= 0.5`, and computes month-by-month detection lift (`Diff Pct (%)`) plus **Avoided Fraud ($)**—summing `valor_transacao` exclusively on true frauds caught by the stacked pipeline (`pred_eval == True`) that the legacy score missed (`pred_internal_score == False`).
- **Final Training (`train_final_pipeline`):** Using the calibrated `optimal_threshold`, refits `preprocessor`, `IsolationForest`, and `CatBoostClassifier` on **100% of labeled 2025 data** and packs them with `anomaly_min`, `anomaly_max`, `feature_columns`, and `cv_summary` into an `ArtifactBundle`.

---

## 8. Step 6 — Security-Hardened Serialization, Inference & Routing (`effects/io.py` & `cli.py`)

Training outputs and inference execution are separated into deterministic, integrity-checked I/O operations.

```mermaid
sequenceDiagram
    autonumber
    participant User as CLI User / Batch Job
    participant CLI as cli.py (cmd_train / cmd_predict)
    participant IO as effects/io.py
    participant Model as effects/modeling.py
    participant Eval as transformations/evaluation.py

    Note over User,IO: Training & Versioning (cmd_train)
    CLI->>IO: save_versioned_model(artifacts, models_dir, timestamp_tag)
    IO->>IO: Write fraud_model_<YYYYMMDD_HHMMSS>.pkl
    IO->>IO: Compute SHA-256 & write .pkl.sha256 sidecar
    CLI->>IO: save_training_outputs(JSON metrics + CSV monthly comparison)

    Note over User,Eval: Inference & Routing (cmd_predict)
    User->>CLI: fraud-pipeline predict --input-csv ... --artifacts-path ...
    CLI->>IO: load_artifacts(artifacts_path)
    IO->>IO: resolve_latest_model_path() (reject symlinks, match regex)
    IO->>IO: Verify SHA-256 against .sha256 sidecar
    IO->>IO: Deserialize via RestrictedUnpickler (allowlisted classes only)
    IO-->>CLI: Verified ArtifactBundle
    CLI->>Model: build_fraud_features(has_target=False) -> predict_with_artifacts()
    Model->>Eval: build_prediction_output() + validate_schema(GOLD_PREDICTION_SCHEMA)
    CLI->>Eval: assign_decision_action(prob, optimal_threshold, 0.50, 0.75)
    CLI->>IO: write_csv() via sanitize_csv_dataframe() (neutralize =,+,-,@)
```

### Security & Operational Safeguards
1. **Integrity & Symlink Protection (`resolve_latest_model_path`, `load_artifacts`):**
   - Refuses symlinked `.pkl` files or directories.
   - When given a directory, selects the latest file matching `^fraud_model_\d{8}_\d{6}\.pkl$`.
   - Verifies the `.pkl` byte stream against its `.pkl.sha256` sidecar before deserializing.
2. **Restricted Deserialization (`RestrictedUnpickler`):**
   - Overrides `pickle.Unpickler.find_class()` with `_ALLOWED_PICKLE_GLOBALS`, permitting only known `catboost.core`, `numpy`, `sklearn`, and `builtins.slice` classes—preventing arbitrary code execution from tampered pickles.
3. **CSV Formula Injection Neutralization (`sanitize_csv_dataframe`):**
   - Every string cell written by `write_csv()` starting with `=`, `+`, `-`, `@`, `\t`, or `\r` (including after leading whitespace) is prefixed with `'` so spreadsheet tools cannot execute embedded formulas.
4. **3-Tier Operational Decision Routing (`assign_decision_action`):**
   Maps each transaction's `fraud_probability` ($p$) to an operational `DecisionAction`:

   | Probability Condition | Action | Operational Meaning |
   | :--- | :--- | :--- |
   | $p \ge \text{optimal\_threshold}$ | `DECLINE` | High-confidence fraud; block automatically. |
   | $\text{review\_prob\_low} \le p < \max(\text{review\_prob\_high},\, \text{optimal\_threshold})$ | `REVIEW` | Borderline score (`0.50` default lower bound); route to prioritized analyst queue. |
   | Otherwise | `APPROVE` | Low fraud risk; authorize immediately. |

---

## 9. Step 7 — Property-Based Verification & Quality Gates (`tests/`)

Instead of relying solely on static fixture tests, the project pairs unit/end-to-end tests with **property-based testing (`Hypothesis` + `pytest`)** across `tests/`:

- **Pipeline Invariants (`test_features.py`, `test_eda.py`):**
  - *Immutability:* `build_fraud_features()` never mutates the caller's DataFrame.
  - *Row Conservation:* output row count always equals input row count.
  - *Permutation Invariance:* shuffling raw input rows yields identical engineered feature rows once sorted by customer/time.
  - *Idempotency & Bounds:* `hour_sin`/`hour_cos` always remain in `[-1, 1]`; `tx_sequence_index >= 1`; `delta_t_min >= 0`.
- **Contract Enforcement (`test_validation.py`, `test_config.py`):**
  - Verifies `SchemaValidationError` on missing columns, unexpected nulls, out-of-bound values, `NaN`/`inf`, and invalid `DecisionConfig` or `ModelConfig` parameters.
- **Security Invariants (`test_security_properties.py`):**
  - Verifies `RestrictedUnpickler` rejects disallowed globals, `load_artifacts()` detects SHA-256 tampering and refuses symlinks, and `sanitize_csv_dataframe()` neutralizes formula prefixes.
- **End-to-End Integration (`test_pipeline_e2e.py`):**
  - Exercises the full `build_fraud_features` $\rightarrow$ `run_temporal_cv` $\rightarrow$ `train_final_pipeline` $\rightarrow$ `save_versioned_model` $\rightarrow$ `load_artifacts` $\rightarrow$ `predict_with_artifacts` flow on synthetic datasets.
