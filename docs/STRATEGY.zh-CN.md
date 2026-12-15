> **语言 / Language / Idioma:** [English (Official)](STRATEGY.md) | [Português (PT-BR)](STRATEGY.pt-BR.md) | **简体中文 (ZH-CN)** — [返回 README](README.zh-CN.md) | [EDA 核心发现](FINDINGS.zh-CN.md)

# 实现策略与技术架构深度解析

本文档自顶向下追踪欺诈检测机器学习流水线的完整工程实现——从宏观架构概览出发，逐步深入到 `cases/fraud/` 中落地的不可变数据契约、纯函数式特征转换、两阶段堆叠建模、时间序列交叉验证及安全加固 I/O 机制。

---

## 目录

1. [宏观概览与核心架构支柱](#1-宏观概览与核心架构支柱)
2. [端到端执行流程](#2-端到端执行流程)
3. [步骤 1 — 声明式配置与 Medallion 数据契约（`domain/` 与 `effects/config.py`）](#3-步骤-1--声明式配置与-medallion-数据契约domain-与-effectsconfigpy)
4. [步骤 2 — 数据标准化与 EDA 驱动的特征工程（`cleaning.py` 与 `features.py`）](#4-步骤-2--数据标准化与-eda-驱动的特征工程cleaningpy-与-featurespy)
5. [步骤 3 — 无泄露预处理（`transformations/preprocessing.py`）](#5-步骤-3--无泄露预处理transformationspreprocessingpy)
6. [步骤 4 — 两阶段堆叠建模架构（`effects/modeling.py`）](#6-步骤-4--两阶段堆叠建模架构effectsmodelingpy)
7. [步骤 5 — 时间序列交叉验证、阈值校准与业务 ROI](#7-步骤-5--时间序列交叉验证阈值校准与业务-roi)
8. [步骤 6 — 安全加固的序列化、推理与决策路由（`effects/io.py` 与 `cli.py`）](#8-步骤-6--安全加固的序列化推理与决策路由effectsiopy-与-clipy)
9. [步骤 7 — 基于属性的测试与质量门禁（`tests/`）](#9-步骤-7--基于属性的测试与质量门禁tests)

---

## 1. 宏观概览与核心架构支柱

该实现旨在同时应对 **523,525 条历史交易记录**（欺诈率 `3.91%`）探索性数据分析所揭示的三项核心挑战：
1. **严重的非平稳性（Q4 对抗性概念漂移）：** 欺诈率从 1–10 月的 `3.5%–4.5%` 骤升至 11–12 月的 `5%–7%`，而历史内部评分 `score_interno` 与真实欺诈之间的线性相关性几乎为零（`-0.000723`）。
2. **非线性行为与时间模式：** 每日 `23:00–23:59` 的自动化脚本高峰（欺诈率 `> 30%`，ACF Lag 24 = `0.9228`）、夜间新设备异常（移动端 `> 34%`）以及里约/圣保罗的 `Fuel` 行业局部异常（`~20%`）。
3. **生产可靠性与可复现性：** 所有转换必须确定性可复现、严格杜绝时间维度的目标泄露、在数据边界强制执行契约校验，并具备安全的模型序列化与在线推理路由能力。

为此，代码库采用 **三大架构支柱**：

| 架构支柱 | 工程落地方式 | 核心模块 |
| :--- | :--- | :--- |
| **面向数据编程（DOP）** | 严格隔离不可变数据契约、无 I/O 且无原地修改的纯 DataFrame 转换，以及含副作用的编排与存储层。 | `domain/` → `transformations/` → `effects/` |
| **Medallion 分层数据契约** | 在 Bronze、Silver、Gold 边界对列名、非空约束和数值区间执行快速失败（*fail-fast*）校验。 | `domain/schema.py`, `transformations/validation.py` |
| **两阶段堆叠建模（Stacked ML）** | 将无监督 `IsolationForest` 异常率作为元特征堆叠至预处理矩阵，由 `CatBoostClassifier`（*Ordered Boosting* + 对称树）完成最终分类。 | `transformations/preprocessing.py`, `effects/modeling.py` |

---

## 2. 端到端执行流程

在宏观层面，`src/fraud_detection/cli.py` 中的所有 CLI 子命令（`eda`、`validate`、`train`、`predict`、`run-all`）均遵循从配置加载与原始 CSV 出发、经纯转换流水线生成版本化产物的统一数据流。

```mermaid
flowchart TD
    CFG["config.yaml + CLI 参数覆盖"] --> LOAD_CFG["load_pipeline_config() -> PipelineConfig"]
    RAW_TR["历史训练 CSV (Bronze)"] --> VAL_B1["validate_schema(BRONZE_RAW_SCHEMA)"]
    VAL_B1 --> FE_TR["build_fraud_features(has_target=True)"]
    FE_TR --> VAL_S1["validate_schema(SILVER_LABELED_FEATURE_SCHEMA)"]

    VAL_S1 --> CV["run_temporal_cv() - 6 折 TimeSeriesSplit"]
    CV --> TH["find_optimal_f1_threshold() 基于 OOF 预测结果"]
    CV --> ROI["build_monthly_comparison_report() 对比 score_interno"]

    VAL_S1 --> FINAL_FIT["train_final_pipeline() 基于 100% 训练数据"]
    TH --> FINAL_FIT
    FINAL_FIT --> BUNDLE["ArtifactBundle (Preprocessor + IsoForest + CatBoost + 极值边界 + 阈值)"]
    BUNDLE --> SAVE["save_versioned_model() + .sha256 校验文件 + 指标 JSON/CSV"]

    RAW_INF["待评分交易 CSV (Bronze 推理)"] --> VAL_B2["validate_schema(BRONZE_INFERENCE_SCHEMA)"]
    VAL_B2 --> FE_INF["build_fraud_features(has_target=False)"]
    FE_INF --> VAL_S2["validate_schema(SILVER_FEATURE_SCHEMA)"]
    SAVE --> LOAD_ART["load_artifacts() - SHA-256 + RestrictedUnpickler"]
    LOAD_ART --> SCORE["predict_with_artifacts()"]
    VAL_S2 --> SCORE
    SCORE --> GOLD["validate_schema(GOLD_PREDICTION_SCHEMA) -> APPROVE / REVIEW / DECLINE"]
```

---

## 3. 步骤 1 — 声明式配置与 Medallion 数据契约（`domain/` 与 `effects/config.py`）

在处理任何一行交易记录前，流水线首先构建 **不可变配置对象** 与 **声明式分层 Schema 契约**。

### 3.1 配置加载
1. `load_pipeline_config()`（`effects/config.py`）通过 `yaml.safe_load()` 读取 `config.yaml`，并交由纯函数 `pipeline_config_from_dict()`（`domain/types.py`）构造配置树。
2. 每个配置域均为 `@dataclass(frozen=True)`：
   - `PathsConfig`：相对路径集合（`train_csv`、`test_csv`、`predictions_csv`、`models_dir`、`outputs_dir`、`artifacts_path`、`plots_dir`）。
   - `FeaturesConfig`：特征列分组（`numeric`、`binary`、`categorical`）及特征计算常数（`hours_in_day=24.0`、`peak_fraud_hour=23`、`lunch_start_hour=12`、`lunch_end_hour=14`、`night_shift_label="noite"`、`default_delta_t_min=999999.0`、`default_amount_ratio=1.0`、`epsilon=1e-5`）。
   - `EdaConfig`：诊断统计参数（`censorship_window_days=45`、`stl_weekly_period=7`、`acf_default_lags=48`、`micro_tx_max_amount=31.0`、`macro_tx_min_amount=300.0`、`impossible_travel_max_minutes=60.0`）。
   - `ModelConfig`：交叉验证与模型超参数（`n_splits=6`、`chronological_cv=True`、`random_state=42`、`IsolationForest` 与 `CatBoostClassifier` 参数）。
   - `DecisionConfig`：在 `__post_init__()` 中校验 `[0.0, 1.0]` 区间合法性及 `review_prob_low <= review_prob_high`。
3. CLI 参数通过 `_apply_model_overrides()` 使用 `dataclasses.replace()` 以不可变方式覆盖 `ModelConfig`。

### 3.2 Medallion Schema 契约（`domain/schema.py` 与 `transformations/validation.py`）
`validate_schema(df, schema)` 在不修改 `df` 的前提下执行四项检查：
- `check_non_empty`：拒绝空 DataFrame。
- `required_columns`：校验必需列是否齐全。
- `non_null_columns`：拒绝关键字段及衍生特征中出现非预期 `NaN`/`None`。
- `numeric_bounds`：强制数值转换、校验有限性（拒绝 `±inf`）并验证 `(low, high)` 边界。

| 数据层级 | 契约名称 | 必需列与核心不变量 |
| :--- | :--- | :--- |
| **Bronze（训练）** | `BRONZE_RAW_SCHEMA` | 14 个基础原始列 + `flag_fraude`；`datahora_transacao`、`nome_cliente`、`valor_transacao`、`flag_fraude` 非空；`valor_transacao >= 0.0`。 |
| **Bronze（推理）** | `BRONZE_INFERENCE_SCHEMA` | 14 个基础原始列（无需目标列）；`datahora_transacao`、`nome_cliente`、`valor_transacao` 非空；`valor_transacao >= 0.0`。 |
| **Silver（推理）** | `SILVER_FEATURE_SCHEMA` | `datahora_transacao`、`nome_cliente` + 16 个 `MODEL_FEATURES`；全部非空；`hour_sin`/`hour_cos` 位于 `[-1.0001, 1.0001]`；`delta_t_min >= 0.0`；`tx_sequence_index >= 1.0`。 |
| **Silver（训练）** | `SILVER_LABELED_FEATURE_SCHEMA` | `SILVER_FEATURE_SCHEMA` + 通过 `check_binary_target()` 约束在 `{0, 1}` 的 `fraude_int`。 |
| **Gold（输出）** | `GOLD_PREDICTION_SCHEMA` | `datahora_transacao`、`nome_cliente`、`valor_transacao`、`flag_fraude`、`pred_fraud_int`（`[0, 1]`）、`fraud_probability`（`[0.0, 1.0]`）。 |

---

## 4. 步骤 2 — 数据标准化与 EDA 驱动的特征工程（`cleaning.py` 与 `features.py`）

`build_fraud_features(df, has_target, sort_output_chronologically, feature_cfg)` 是特征构建的统一入口。它以 `df.copy()` 起步，通过 `.pipe()` 串联纯转换函数，确保输入 DataFrame 永不被原地修改。

```mermaid
flowchart LR
    IN["输入 DataFrame"] --> COPY["df.copy()"]
    COPY --> V_IN["validate_schema(Bronze)"]
    V_IN --> STD["standardize_transactions()"]
    STD --> VEL["add_velocity_and_history_features()"]
    VEL --> CYC["add_temporal_and_cyclic_features()"]
    CYC --> FLG["add_critical_risk_flags()"]
    FLG --> INT["add_interaction_features()"]
    INT --> SORT{"sort_output_chronologically?"}
    SORT -->|是| CHRON["sort_chronologically()"]
    SORT -->|否| V_OUT
    CHRON --> V_OUT["validate_schema(Silver) + check_binary_target()"]
```

### 转换细节拆解
1. **严格类型标准化（`standardize_transactions`）：**
   - 使用 `pd.to_datetime()` 解析 `datahora_transacao`。
   - 通过 `_coerce_strict_bool_series()` 解析 `is_new_device`（当 `has_target=True` 时一并解析 `flag_fraude`），仅接受布尔值、`{0, 1}`、`{0.0, 1.0}` 或 `{"true", "false", "1", "0"}`，遇到 `NaN` 或非法字符串立即抛错，拒绝静默隐式转换。
   - 生成整数型目标列 `fraude_int`。
2. **客户维度速率与历史序列（`add_velocity_and_history_features`）：**
   - 首先调用 `sort_by_customer_and_time(df)`（按 `[nome_cliente, datahora_transacao]` 排序），使输入 CSV 的行序不会影响客户历史滞后特征（保障 **排列不变性**）。
   - 计算 `delta_t_min`：距同一客户上一笔交易的间隔分钟数（`groupby("nome_cliente")["datahora_transacao"].shift(1)`），客户首笔交易默认填充 `999999.0`。
   - 计算 `amount_ratio`：`valor_transacao / (prev_amount + 1e-5)`，首笔交易默认填充 `1.0`。
   - 计算 `tx_sequence_index`：`groupby("nome_cliente").cumcount() + 1`，作为客户账户成熟度代理特征。
3. **时间与周期正余弦编码（`add_temporal_and_cyclic_features`）：**
   - 提取 `hour` 与 `day_of_week`。
   - 利用单位圆角度 `angle = 2 * pi * hour / 24.0` 生成 `hour_sin` 和 `hour_cos`，保持 `23:00` 与 `00:00` 的周期连续性。
4. **系统性风险标记与交互特征（`add_critical_risk_flags`、`add_interaction_features`）：**
   - `is_hour_23`：`hour == 23` 时取 `1`，捕获日终自动化脚本攻击窗口（欺诈率 `> 30%`）。
   - `is_lunch_time`：`12 <= hour <= 14` 时取 `1`，捕获午间次高峰窗口（`10%–15%`）。
   - `is_new_night_device`：`is_new_device & (turno == "noite")` 时取 `1`，捕获夜间移动端新设备 `> 34%` 的极高风险信号。

---

## 5. 步骤 3 — 无泄露预处理（`transformations/preprocessing.py`）

`extract_model_inputs()` 从校验后的 Silver DataFrame 中精准提取 **16 个 `MODEL_FEATURES`**：
- **7 个数值特征：** `valor_transacao`、`temperatura_celsius`、`hour_sin`、`hour_cos`、`delta_t_min`、`amount_ratio`、`tx_sequence_index`。
- **4 个二值特征：** `is_new_device`、`is_hour_23`、`is_lunch_time`、`is_new_night_device`。
- **5 个类别特征：** `tipo_estabelecimento`、`turno`、`valor_categoria`、`cidade_regiao`、`device_type`。

`create_preprocessor()` 构建未拟合的 `ColumnTransformer`，包含两条并行处理支路：
1. **`"num"`（11 个数值与二值列）：** `SimpleImputer(strategy="median")`。
2. **`"cat"`（5 个类别列）：** `SimpleImputer(strategy="constant", fill_value="missing")` → `TargetEncoder(smooth="auto", target_type="binary", random_state=42)`。

> **为何采用贝叶斯平滑 `TargetEncoder`：** 诸如里约/圣保罗 `Fuel` 等高危交互口袋需要直接编码类别风险，同时避免 One-Hot 维度爆炸以及低频类别的方差过拟合。`smooth="auto"` 将稀疏类别向全局欺诈先验概率收缩，且仅在每个训练折内部调用 `fit_transform`，彻底隔绝验证集目标泄露。

---

## 6. 步骤 4 — 两阶段堆叠建模架构（`effects/modeling.py`）

流水线并非将预处理特征直接送入单一分类器，而是先由无监督孤立森林提取异常分布信号，再与原始特征矩阵堆叠输入监督梯度提升树：

```mermaid
flowchart LR
    X_RAW["16 维 Silver 特征"] --> PREP["ColumnTransformer (仅在训练集拟合)"]
    PREP --> X_PROC["16 维预处理数值矩阵"]
    X_PROC --> ISO["第一阶段: IsolationForest (n_estimators=200, contamination=0.04)"]
    ISO --> DEC["decision_function(X_proc)"]
    DEC --> NORM["normalize_anomaly_scores() 基于训练集 s_min, s_max"]
    X_PROC --> STACK["stack_anomaly_feature() -> 17 维特征矩阵"]
    NORM --> STACK
    STACK --> CB["第二阶段: CatBoostClassifier (iterations=300, lr=0.05, depth=6, Balanced)"]
    CB --> PROB["fraud_probability 位于 [0, 1]"]
```

### 两阶段机制详解
1. **第一阶段 — `IsolationForest`（`n_estimators=200`、`contamination=0.04`、`random_state=42`、`n_jobs=-1`）：**
   - 仅在 `X_train_proc` 上无监督拟合，不使用目标标签。
   - `decision_function()` 对易孤立的异常点输出更小的原始分数。
   - `normalize_anomaly_scores()` 使用训练集边界 `(s_min, s_max)` 将分数反向归一化至 `[0, 1]`：
     $$\text{anomaly\_rate} = 1.0 - \text{clip}\!\left(\frac{\text{score} - s_{\min}}{s_{\max} - s_{\min} + \varepsilon},\; 0.0,\; 1.0\right)$$
     并将 `s_min`、`s_max` 保存在 `ArtifactBundle`（或当前折状态）中，确保验证集与测试集严格依据训练集尺度缩放。
   - `stack_anomaly_feature()` 通过 `np.column_stack()` 将 `anomaly_rate` 追加为 **第 17 列特征**。
2. **第二阶段 — `CatBoostClassifier`（`iterations=300`、`learning_rate=0.05`、`depth=6`、`loss_function="Logloss"`、`auto_class_weights="Balanced"`）：**
   - **Ordered Boosting：** 在 `3.91%` 极端类别不平衡下，显著缓解将历史行为特征与目标编码特征组合时产生的预测偏移（*prediction shift*）与统计过拟合。
   - **类别平衡加权：** 自动按类别频率反比提升少数类欺诈样本权重。
   - **对称树（Oblivious Trees）：** 同一深度层的所有节点共用同一分裂特征与阈值，兼顾正则化抗漂移能力与生产环境微秒级 CPU 推理速度。

---

## 7. 步骤 5 — 时间序列交叉验证、阈值校准与业务 ROI

由于交易欺诈存在显著的时间概念漂移（尤其是 Q4），随机 K 折交叉验证会将未来攻击模式泄露至历史训练集。`run_temporal_cv()` 通过 `6` 折扩展窗口 `TimeSeriesSplit(n_splits=6)` 严格执行时间顺序评估。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as CLI (cmd_validate / cmd_train)
    participant FE as build_fraud_features()
    participant CV as run_temporal_cv()
    participant Fold as 折循环 (1..6 via TimeSeriesSplit)
    participant Eval as evaluation.py

    CLI->>FE: 转换原始 CSV (Bronze -> Silver)
    FE-->>CLI: 校验通过的 Silver DataFrame
    CLI->>CV: 传入 Silver DataFrame + ModelConfig
    CV->>CV: sort_chronologically() + extract_model_inputs()

    loop 对第 k 折 (1 到 6)
        CV->>Fold: 按时间顺序切分 (train_idx, val_idx)
        Fold->>Fold: 在 train_idx 拟合 ColumnTransformer 并转换训练/验证集
        Fold->>Fold: 在 X_tr_proc 拟合 IsolationForest 并记录 (s_min, s_max)
        Fold->>Fold: 归一化异常分数并堆叠第 17 维特征
        Fold->>Fold: 在 X_tr_cb 拟合 CatBoostClassifier 并预测 X_val_cb 概率
        Fold-->>CV: FoldEvaluation (ROC-AUC, PR-AUC) + 折外预测
    end

    CV->>Eval: find_optimal_f1_threshold(全部 OOF y_true, y_prob)
    Eval-->>CV: optimal_threshold (PR 曲线上 F1 最大化阈值)
    CV->>Eval: build_monthly_comparison_report() 对比 score_interno
    Eval-->>CV: 月度检出提升百分点 + 避免欺诈金额 ($)
    CV-->>CLI: CV 汇总指标, optimal_threshold, monthly_report
```

### 评估核心细节
- **严格折间隔离：** 在循环内部（`effects/modeling.py`），每折均重新实例化并拟合 `fold_preprocessor`、`fold_iso`、`(s_min, s_max)` 与 `fold_model`，并在折末调用 `gc.collect()` 释放内存。
- **F1 阈值寻优（`find_optimal_f1_threshold`）：** 聚合全部 6 个折外验证预测（`all_validations`），扫描 `precision_recall_curve()` 寻找使 F1-Score 最大化的 `optimal_threshold`：
  $$F_1 = \frac{2 \cdot P \cdot R}{P + R + \varepsilon}$$
- **ROI 月度基准对比（`build_monthly_comparison_report`）：** 将历史 `score_interno` 按 min-max 归一化到 `[0, 1]` 并以 `0.5` 为阈值对比，逐月计算检出率提升（`Diff Pct (%)`）与 **避免欺诈金额（Avoided Fraud $）**——专门统计堆叠模型成功拦截（`pred_eval == True`）而旧内部评分漏报（`pred_internal_score == False`）的真实欺诈交易金额之和。
- **全量终模训练（`train_final_pipeline`）：** 确定 `optimal_threshold` 后，在 **100% 的 2025 年带标签数据** 上重新拟合预处理器、`IsolationForest` 与 `CatBoostClassifier`，连同 `anomaly_min`、`anomaly_max`、`feature_columns` 与 `cv_summary` 打包为 `ArtifactBundle`。

---

## 8. 步骤 6 — 安全加固的序列化、推理与决策路由（`effects/io.py` 与 `cli.py`）

模型持久化与在线/批量推理通过确定性 I/O 边界及多层安全防御机制实现。

```mermaid
sequenceDiagram
    autonumber
    participant User as CLI 用户 / 批处理任务
    participant CLI as cli.py (cmd_train / cmd_predict)
    participant IO as effects/io.py
    participant Model as effects/modeling.py
    participant Eval as transformations/evaluation.py

    Note over User,IO: 训练与版本化归档 (cmd_train)
    CLI->>IO: save_versioned_model(artifacts, models_dir, timestamp_tag)
    IO->>IO: 写入 fraud_model_<YYYYMMDD_HHMMSS>.pkl
    IO->>IO: 计算 SHA-256 并写入 .pkl.sha256 校验文件
    CLI->>IO: save_training_outputs(指标 JSON + 月度对比 CSV)

    Note over User,Eval: 安全推理与三档路由 (cmd_predict)
    User->>CLI: fraud-pipeline predict --input-csv ... --artifacts-path ...
    CLI->>IO: load_artifacts(artifacts_path)
    IO->>IO: resolve_latest_model_path() (拒绝符号链接, 匹配命名正则)
    IO->>IO: 核验 .pkl 文件与 .sha256 摘要一致性
    IO->>IO: 使用 RestrictedUnpickler 反序列化 (仅允许白名单类)
    IO-->>CLI: 已校验的 ArtifactBundle
    CLI->>Model: build_fraud_features(has_target=False) -> predict_with_artifacts()
    Model->>Eval: build_prediction_output() + validate_schema(GOLD_PREDICTION_SCHEMA)
    CLI->>Eval: assign_decision_action(prob, optimal_threshold, 0.50, 0.75)
    CLI->>IO: write_csv() 经 sanitize_csv_dataframe() (转义 =,+,-,@ 前缀)
```

### 安全与业务防护机制
1. **完整性校验与防符号链接攻击（`resolve_latest_model_path`、`load_artifacts`）：**
   - 拒绝加载任何符号链接（*symlink*）指向的 `.pkl` 文件或模型目录。
   - 传入目录时，自动匹配最新版本的 `^fraud_model_\d{8}_\d{6}\.pkl$`。
   - 反序列化前先校验 `.pkl` 与 `.pkl.sha256` 的哈希一致性。
2. **受限反序列化（`RestrictedUnpickler`）：**
   - 重写 `pickle.Unpickler.find_class()` 并对照 `_ALLOWED_PICKLE_GLOBALS` 白名单，仅允许加载 `catboost.core`、`numpy`、`sklearn` 与 `builtins.slice` 的已知类，防止恶意 Pickle 载荷触发任意代码执行。
3. **CSV 公式注入防护（`sanitize_csv_dataframe`）：**
   - `write_csv()` 写出数据前，对所有以 `=`、`+`、`-`、`@`、`\t` 或 `\r` 开头（含前导空白符后）的字符串单元格自动添加前导单引号 `'`，避免电子表格软件执行恶意公式。
4. **三档运营决策路由（`assign_decision_action`）：**
   将每笔交易的 `fraud_probability`（$p$）映射为可执行的运营指令 `DecisionAction`：

   | 概率区间条件 | 路由动作 | 业务含义 |
   | :--- | :--- | :--- |
   | $p \ge \text{optimal\_threshold}$ | `DECLINE` | 高置信度欺诈；自动拦截拒付。 |
   | $\text{review\_prob\_low} \le p < \max(\text{review\_prob\_high},\, \text{optimal\_threshold})$ | `REVIEW` | 边界灰色样本（默认下界 `0.50`）；进入高优先级人工复核队列。 |
   | 其他情况 | `APPROVE` | 低风险正常交易；即时放行。 |

---

## 9. 步骤 7 — 基于属性的测试与质量门禁（`tests/`）

除传统单元测试与端到端集成测试外，项目在 `tests/` 中使用 **`Hypothesis` + `pytest`** 验证系统不变量：

- **流水线数学与结构不变量（`test_features.py`、`test_eda.py`）：**
  - *不可变性：* `build_fraud_features()` 绝不修改调用方传入的 DataFrame。
  - *样本守恒：* 输出行数始终严格等于输入行数。
  - *排列不变性：* 打乱原始输入行序后，经客户与时间排序生成的特征表完全一致。
  - *幂等性与值域边界：* `hour_sin`/`hour_cos` 恒在 `[-1, 1]`，`tx_sequence_index >= 1`，`delta_t_min >= 0`。
- **契约与配置校验（`test_validation.py`、`test_config.py`）：**
  - 验证缺失列、非预期空值、越界数值、`NaN`/`inf` 以及非法 `DecisionConfig`/`ModelConfig` 参数均准确触发 `SchemaValidationError` 或 `ValueError`。
- **安全属性测试（`test_security_properties.py`）：**
  - 验证 `RestrictedUnpickler` 拦截非白名单类、`load_artifacts()` 捕获 SHA-256 篡改并拒绝符号链接，以及 `sanitize_csv_dataframe()` 中和公式前缀。
- **端到端集成验证（`test_pipeline_e2e.py`）：**
  - 在合成数据集上完整跑通 `build_fraud_features` → `run_temporal_cv` → `train_final_pipeline` → `save_versioned_model` → `load_artifacts` → `predict_with_artifacts` 闭环。
