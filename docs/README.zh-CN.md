> **语言 / Language / Idioma:** [English (Official)](README.md) | [Português (PT-BR)](README.pt-BR.md) | **简体中文 (ZH-CN)**

# 基于两阶段堆叠架构与面向数据编程（DOP）的高可扩展欺诈检测机器学习系统

端到端交易欺诈检测机器学习流水线，采用 **面向数据编程（Data-Oriented Programming, DOP）** 原则进行模块化工程重构——严格分离不可变数据契约（`domain/`）、纯函数式转换逻辑（`transformations/`）以及 I/O、模型训练与绘图等副作用（`effects/`）。

---

## 目录

1. [业务问题描述](#1-业务问题描述)
2. [核心分析发现摘要](#2-核心分析发现摘要)
3. [解决方案架构](#3-解决方案架构)
4. [核心收益与评估结果](#4-核心收益与评估结果)
5. [软件工程架构（DOP）](#5-软件工程架构dop)
6. [生产环境高可用系统设计（亚 100ms 延迟）](#6-生产环境高可用系统设计亚-100ms-延迟)
7. [使用 `uv` 运行流水线](#7-使用-uv-运行流水线)
8. [在 Python 中加载并使用已保存的模型](#8-在-python-中加载并使用已保存的模型)
9. [基于属性的测试（Property-Based Testing）](#9-基于属性的测试property-based-testing)

---

## 1. 业务问题描述

某金融机构的风控反欺诈团队此前已建立了一套可疑交易审核流程。但随着业务交易量持续增长，主要依赖人工审核的模式变得低效、耗时且难以扩展。

该运营瓶颈带来 **双重业务影响**：
- **直接资金损失：** 未能及时拦截的欺诈交易直接导致财务亏损与拒付（*chargeback*）成本。
- **正常客户摩擦：** 误报（*False Positives*）错误拦截合法交易，损害客户体验与支付转化率。

此外，诊断审计表明**原有内部风控评分（`score_interno`）**存在严重的概念漂移且与真实欺诈的线性相关性近乎为零（`-0.000723`）。因此亟需一套自动化机器学习方案，在低延迟约束下捕捉非线性欺诈模式、抵御对抗性漂移并智能优化人工复核队列。

---

## 2. 核心分析发现摘要

基于 **2025 年全年 523,525 笔交易**（`26,214` 名独立客户，总体欺诈率 `3.91%`）的探索性数据分析揭示了关键规律：

- **行业与地域风险集中：** `Fuel`（`7.5%`）与 `Food & Beverage`（`6.6%`）欺诈率最高；在 Rio de Janeiro 与 São Paulo，`Fuel` 类别的欺诈比例飙升至 **`~20%`**。
- **第四季度结构性突变（对抗性漂移）：** 尽管日均交易量恒定在 `1,427–1,439` 笔，STL 分解证明趋势项从 1–10 月的 `3.5%–4.5%` 跃升至 11–12 月的 `5%–6%`（单日峰值达 `7%`）。
- **日终自动化脚本攻击：** 每日 `23:00–23:59` 欺诈率系统性突破 **`30%`**，且小时自相关在 **Lag 24（`0.9228`）** 与 **Lag 48（`0.9232`）** 出现极强周期峰。
- **夜间新设备高危异常：** 夜间时段且 `is_new_device=True` 的交易在 **移动端欺诈率超过 `34%`**（桌面端 `> 20%`）。
- **旧评分系统失效：** `score_interno` 在合法与欺诈样本中呈重合的均匀分布（`0–1000`），缺乏区分能力。

> **包含全部 15 张诊断图表的完整分析报告：** 请参阅 [探索性数据分析核心发现 (ZH-CN)](FINDINGS.zh-CN.md)。

---

## 3. 解决方案架构

### 3.1 特征工程（基于 EDA 洞察）

纯函数 `build_fraud_features()` 将原始 *Bronze* 交易数据转换为经契约校验的 *Silver* 行为特征，包含四大支柱：
1. **周期性时间特征：** `hour`、`day_of_week`、`hour_sin`、`hour_cos`（保证 23 点到 0 点的三角函数连续性）。
2. **高风险时段标记：** `is_hour_23` 与 `is_lunch_time`（`12:00–14:00`）。
3. **客户时序速率与历史行为：** 按客户与时间戳确定性排序后计算 `delta_t_min`、`amount_ratio` 以及账户成熟度代理指标 `tx_sequence_index`。
4. **高危交互特征：** `is_new_night_device`（`is_new_device & (turno == 'noite')`）。

### 3.2 防泄露预处理流水线

封装于 Scikit-Learn `ColumnTransformer`：
- **数值与二元特征：** `SimpleImputer(strategy="median")`。
- **类别特征：** `SimpleImputer(strategy="constant", fill_value="missing")` 配合带自动贝叶斯平滑的 `TargetEncoder(smooth="auto", target_type="binary")`。

### 3.3 两阶段堆叠（Two-Stage Stacked）建模架构

1. **第一阶段 — 无监督异常提取（`IsolationForest`）：** 提取结构偏离信号并归一化为 `[0, 1]` 区间的连续异常率作为元特征，增强对 *zero-day* 新型攻击的感知能力。
2. **第二阶段 — 监督分类器（`CatBoostClassifier`）：** 利用 **Ordered Boosting** 缓解极端类别不平衡下的统计目标泄露与过拟合，并借助 **对称树（Oblivious Trees）** 实现微秒级生产推理（`iterations=300`、`learning_rate=0.05`、`depth=6`、`auto_class_weights="Balanced"`）。

### 3.4 时序交叉验证与阈值优化

- **`TimeSeriesSplit`（6 折）：** 在每一折训练集内部独立拟合预处理器与 `IsolationForest`，彻底杜绝未来信息泄露。
- **最优阈值校准：** 在验证集 Precision-Recall 曲线上以最大化 F1-Score 确定 `optimal_threshold`。
- **业务决策路由：** 将概率映射为 `APPROVE`（自动通过）、`REVIEW`（进入人工优先复核队列）与 `DECLINE`（自动拦截）。

---

## 4. 核心收益与评估结果

<p align="center">
  <img src="../plots/mean_precision_recall_curve.png" alt="时间序列交叉验证平均 Precision-Recall 曲线" width="520" />
</p>

| 评估指标 | 实际表现 | 说明 |
| :--- | :--- | :--- |
| **PR-AUC（时序交叉验证）** | **`0.6559 ± 0.013`**（聚合曲线 `0.6567 ± 0.012`） | 约为随机基线（`0.0393`）的 **17 倍**；在 `40%–50%` 召回率下精确率仍高于 `0.75` |
| **平均 ROC-AUC（6 折）** | **`0.9828`** | 跨时间折保持稳定且强大的正负样本区分能力 |
| **相较内部评分的检出提升** | **平均 `+18.27 个百分点`** | 月度提升范围：**`+16.96 p.p.`**（最低）至 **`+19.83 p.p.`**（最高） |
| **直接经济止损收益** | **月均 `R$ 14,983.00`** | 月度额外拦截欺诈金额介于 **`R$ 13,588.44`** 至 **`R$ 16,078.08`** |
| **年度最低预计止损** | **`R$ 179,796.00 / 年`** | 直接减少因历史评分漏报导致的拒付损失 |
| **2026 年 1 月批量推理** | **`44,451` 笔交易耗时 `< 1s`** | 检出 `1,961` 笔潜在欺诈（`4.41%`），`95.59%` 正常放行（notebook 运行时间 `577 ms`） |

---

## 5. 软件工程架构（DOP）

```text
cases/fraud/
├── config.yaml                      # 集中式 YAML 配置文件（相对路径与超参数）
├── pyproject.toml                   # 依赖声明、CLI 入口与 pytest/setuptools 配置
├── main.py                          # 直接调用 fraud_detection.cli 的入口文件
├── artefacts/
│   ├── models/                      # 带时间戳版本的训练模型 (fraud_model_<YYYYMMDD_HHMMSS>.pkl)
│   └── outputs/                     # 带时间戳版本的训练/验证指标 JSON 与月度对比 CSV
├── docs/                            # 多语言文档（EN-US 官方默认、PT-BR、ZH-CN）及 FINDINGS
├── plots/                           # EDA 与模型评估可视化图表
├── src/fraud_detection/
│   ├── cli.py                       # 子命令：eda, validate, train, predict, run-all
│   ├── domain/                      # 纯数据契约：constants.py, schema.py, types.py
│   ├── transformations/             # 纯函数转换：validation.py, cleaning.py, features.py, eda.py, preprocessing.py, evaluation.py
│   └── effects/                     # 副作用隔离层：config.py, io.py, modeling.py, plots.py
└── tests/                           # 基于 Hypothesis + pytest 的属性测试套件
```

- `domain/` 与 `transformations/` **严禁执行任何 I/O**，且**严禁原地修改 DataFrame**（统一使用 `.copy()`、`.assign()`、`.pipe()`）。
- 流水线各阶段出入口强制执行显式契约校验（`BRONZE_RAW_SCHEMA`、`BRONZE_INFERENCE_SCHEMA`、`SILVER_FEATURE_SCHEMA`、`GOLD_PREDICTION_SCHEMA`）。

**采用 DOP 架构的核心优势：**
- **可复现性与确定性：** 纯函数无隐藏全局状态，相同输入严格产生相同输出。
- **消除隐式副作用：** 不可变转换彻底避免流水线各阶段之间原地修改 DataFrame 引发的隐蔽 Bug。
- **极高的可测试性：** 纯逻辑与 I/O 彻底解耦，无需模拟磁盘或模型即可用 `Hypothesis` 在数秒内验证大量合成输入下的不变量。
- **快速失败契约校验：** 显式 Bronze/Silver/Gold Schema 在训练或推理前即可拦截缺失列、异常空值与越界数值。
- **易于扩展与维护：** 更换存储介质、新增特征或接入新服务层（CLI、批处理或 API）仅需调整 `effects/`，不污染核心业务逻辑。

---

## 6. 生产环境高可用系统设计（亚 100ms 延迟）

面向支付授权关键路径（日均约 `16,887` 笔 / 平均 `0.20` TPS，峰值 `4–20` TPS，客单价 `R$ 43.96`）：
- **SLA 与可用性：** `p99 < 85 ms`（单次推理超时 `35 ms`，可在 `100 ms` SLA 内完成最多 2 次重试），可用性目标 `99.99%`。
- **同步决策路径：** `Load Balancer`（mTLS）$\rightarrow$ 无状态 `API Servers`（本地校验 JWT）$\rightarrow$ **Redis Cluster**（`~2–5 ms`，30 天热特征仅约 `87 MB` 全驻留内存）$\rightarrow$ 进程内嵌 **ONNX Runtime**（`~5–10 ms`）$\rightarrow$ 返回 `APPROVE` / `REVIEW` / `DECLINE`。
- **异步持久化路径：** 通过 **Kafka** 解耦交易日志写入 **PostgreSQL（Leader-Follower）** 与 Redis 原子计数器更新；模型二进制产物存放于 Object Storage + MLflow。
- **容错降级策略（CAP 中的 AP）：** Redis 超时（`< 10 ms`）自动切换至本地静态规则引擎；Kafka 不可用时启用内存环形缓冲区暂存；连续 2 次 ML 超时自动升级为人工优先 `REVIEW`。

---

## 7. 使用 `uv` 运行流水线

所有命令均在 `cases/fraud/` 目录下执行：

```bash
cd cases/fraud
uv sync
```

> **集中配置（`config.yaml`）、本地数据（`.data/`）与版本化产物（`artefacts/`）：** 所有默认相对路径与超参数均集中在 [`config.yaml`](../config.yaml)。命令默认使用 `--config config.yaml`，也可通过 CLI 参数覆盖。训练好的模型按时间戳保存在 `artefacts/models/`（`fraud_model_<YYYYMMDD_HHMMSS>.pkl`），验证与训练指标保存在 `artefacts/outputs/`（`validation_metrics_<YYYYMMDD_HHMMSS>.json` / `training_metrics_<YYYYMMDD_HHMMSS>.json` 与 `monthly_comparison_<YYYYMMDD_HHMMSS>.csv`）。根据 `.gitignore`，`.data/` 不会被提交至 Git 仓库。

### 7.1 运行探索性数据分析（EDA）与生成图表
```bash
uv run fraud-pipeline eda --input-csv .data/transacoes_historico_2025.csv
# 如需重新生成 plots/ 目录下的全部 PNG 图表：
uv run fraud-pipeline eda --input-csv .data/transacoes_historico_2025.csv --generate-plots --plots-dir plots
```

### 7.2 运行时序交叉验证与财务收益对比
自动将带时间戳的验证指标（`validation_metrics_<YYYYMMDD_HHMMSS>.json` 与 `monthly_comparison_<YYYYMMDD_HHMMSS>.csv`）保存至 `artefacts/outputs/`：
```bash
uv run fraud-pipeline validate --train-csv .data/transacoes_historico_2025.csv --save-pr-plot --plots-dir plots
```
*（默认 Isolation Forest 树数量为 `200`；如需复现原始 notebook 中 `1000` 棵树的交叉验证设置，可附加 `--iso-estimators 1000`。）*

### 7.3 从零训练模型并版本化保存模型与指标
```bash
# 通过时序 CV 校准最优阈值，在 100% 2025 数据上训练，并按时间戳保存模型与输出指标：
uv run fraud-pipeline train \
  --train-csv .data/transacoes_historico_2025.csv \
  --models-dir artefacts/models \
  --outputs-dir artefacts/outputs

# 或直接指定已知阈值（跳过交叉验证）：
uv run fraud-pipeline train \
  --train-csv .data/transacoes_historico_2025.csv \
  --threshold 0.9067 \
  --models-dir artefacts/models \
  --outputs-dir artefacts/outputs
```

### 7.4 加载已保存的模型进行批量推理
自动加载 `artefacts/models/` 中最新版本的 `.pkl` 模型，或指定具体的 `.pkl` 文件路径：
```bash
uv run fraud-pipeline predict \
  --input-csv .data/transacoes_jan2026.csv \
  --artifacts-path artefacts/models \
  --output-csv .data/transacoes_jan2026_com_predicoes.csv
```

### 7.5 一键端到端运行全部流程
```bash
uv run fraud-pipeline run-all \
  --train-csv .data/transacoes_historico_2025.csv \
  --test-csv .data/transacoes_jan2026.csv \
  --models-dir artefacts/models \
  --outputs-dir artefacts/outputs \
  --output-csv .data/transacoes_jan2026_com_predicoes.csv
```
*（所有子命令同样支持 `uv run main.py <子命令>` 或 `uv run python -m fraud_detection.cli <子命令>`。）*

---

## 8. 在 Python 中加载并使用已保存的模型

```python
from fraud_detection.effects.io import load_artifacts, read_transactions_csv, write_csv
from fraud_detection.effects.modeling import predict_with_artifacts
from fraud_detection.transformations.evaluation import assign_decision_action
from fraud_detection.transformations.features import build_fraud_features

# 自动加载 artefacts/models 中最新版本的 .pkl（也可传入具体 .pkl 路径）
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

## 9. 基于属性的测试（Property-Based Testing）

```bash
uv run pytest -v
```

使用 `Hypothesis` 针对动态生成的合成交易数据验证不可变性、幂等性、行序无关确定性、聚合计数守恒及 Bronze/Silver/Gold 数据契约。

---

## 参考文献

- Guimarães, Alysson (Nov, 2026). *Design de Uma Arquitetura de Um Sistema de Machine Learning para Detecção de Fraudes Altamente Escalável*. https://k3ybladewielder.medium.com/p-6cb7053de282
