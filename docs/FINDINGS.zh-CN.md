> **语言 / Language / Idioma:** [English (Official)](FINDINGS.md) | [Português (PT-BR)](FINDINGS.pt-BR.md) | **简体中文 (ZH-CN)** — [返回 README](README.zh-CN.md)

# 探索性数据分析（EDA）核心发现

本文档汇总了针对 `2025-01-01` 至 `2025-12-31` 期间 **523,525 条历史交易记录** 的完整诊断分析，为 [主文档 README (ZH-CN)](README.zh-CN.md) 中的特征工程、预处理、时间序列交叉验证与模型架构决策提供直接依据。

---

## 目录

1. [数据集概览](#1-数据集概览)
2. [行业、地域与非线性交互集中度](#2-行业地域与非线性交互集中度)
3. [时间动态、第四季度结构性突变与 STL 分解](#3-时间动态第四季度结构性突变与-stl-分解)
4. [日内周期性与自相关分析（自动化脚本特征）](#4-日内周期性与自相关分析自动化脚本特征)
5. [交易速率、金额变化率与标签延迟](#5-交易速率金额变化率与标签延迟)
6. [会话行为、不可能地理速度与夜间新设备异常](#6-会话行为不可能地理速度与夜间新设备异常)
7. [概念漂移与历史内部评分的数据泄露审计](#7-概念漂移与历史内部评分的数据泄露审计)
8. [分析发现到工程决策的映射](#8-分析发现到工程决策的映射)

---

## 1. 数据集概览

- **总交易量：** `523,525` 笔交易，覆盖 **26,214 名独立客户**。
- **业务维度：** `6` 类商户行业（`Pharmacy`、`Supermarket`、`Food & Beverage`、`Fuel`、`E-commerce`、`Retail`），分布于 `7` 座城市（`Recife`、`Salvador`、`Rio de Janeiro`、`Curitiba`、`São Paulo`、`Porto Alegre`、`Belo Horizonte`）。
- **总体欺诈率：** `3.91%`（`20,485` 笔确认欺诈交易）。
- **交易金额分布：**
  - **总体：** 均值 `R$ 43.96`，最小值 `R$ 0.50`，最大值 `R$ 722.90`，标准差 `R$ 74.41`。
  - **欺诈交易：** 均值 `R$ 30.86`，最小值 `R$ 4.41`，最大值 `R$ 218.83`，标准差 `R$ 16.62`。
  - **正常交易：** 均值 `R$ 44.50`，最小值 `R$ 0.50`，最大值 `R$ 722.90`，标准差 `R$ 75.79`。
  - **结论：** 欺诈交易的最高金额比正常交易低约 **70%**，表明欺诈者刻意将单笔金额控制在中等区间，以规避基于大额阈值的简单风控规则。

---

## 2. 行业、地域与非线性交互集中度

- **高风险行业：** `Fuel`（`7.5%`）和 `Food & Beverage`（`6.6%`）的欺诈率超过其他行业平均水平的两倍以上（`E-commerce` `3.1%`、`Retail` `2.5%`、`Supermarket` `2.4%`、`Pharmacy` `2.3%`）。
- **高风险城市：** Rio de Janeiro（`5.5%`）与 São Paulo（`5.5%`）并列第一；Belo Horizonte（`3.8%`）、Porto Alegre（`3.7%`）和 Curitiba（`3.7%`）接近全局均值；Salvador 与 Recife 最低（`2.6%`）。

<p align="center">
  <img src="../plots/proporcao_fraudes_por_estabelecimento.png" alt="各商户类型的欺诈占比" width="1200" />
</p>

<p align="center">
  <img src="../plots/proporcao_fraudes_por_cidade.png" alt="各城市的欺诈占比" width="1200" />
</p>

在交叉分析 **城市 × 商户类型**（柱状图按字母顺序排列：`E-commerce`、`Food & Beverage`、`Fuel`、`Pharmacy`、`Retail`、`Supermarket`）后，发现显著的非线性交互效应：
- **里约与圣保罗的燃油类异常：** `Fuel` 行业 `7.5%` 的高欺诈率高度集中于 Rio de Janeiro 和 São Paulo，该品类的欺诈占比飙升至约 **`20%`**（第 3 根柱），而其余 5 座城市均维持在 `2%–3%`。
- **餐饮行业的跨城风险：** `Food & Beverage` 在五座主要城市（BH、Curitiba、Porto Alegre、RJ、SP）的欺诈率稳定在 `8%–9%`。
- **东北部城市稳定性：** Recife 和 Salvador 在所有 6 个行业中均保持均匀低水平（`2%–3%`）。

<p align="center">
  <img src="../plots/proporcao_fraudes_cidade_estabelecimento.png" alt="各城市不同商户类型的欺诈占比" width="1200" />
</p>

---

## 3. 时间动态、第四季度结构性突变与 STL 分解

- **每日交易量：** 全年保持高度稳定的运营水平（**`1,427` 至 `1,439` 笔/天**），无采集中断或异常下跌。
- **每日欺诈率：** 2025 年 1 月至 10 月稳定在 **`2.5%–5%`**，但在 **11 月至 12 月骤增至 `5%–7%`**（典型的对抗性漂移 *Adversarial Drift*）。

<p align="center">
  <img src="../plots/daily_transactions_vol_vs_fraud_rate.png" alt="每日交易量与欺诈率对比" width="1200" />
</p>

基于周周期（`period=7`）的 **STL（Seasonal and Trend decomposition using LOESS）分解** 证明：
- **趋势项（Trend）：** 1 至 10 月稳定于 `3.5%–4.5%`，第四季度跃升至 `5%–6%`，证实该增长属于系统性结构变化而非偶发噪声。
- **季节项（Seasonal）：** 全年以 `-0.5%` 至 `+0.5%` 对称规律波动。
- **残差项（Residual）：** 围绕零均值保持平稳离散（`±0.01`），说明趋势和周季节性已被充分捕捉。

<p align="center">
  <img src="../plots/daily_transactions_stl.png" alt="每日欺诈率 STL 分解" width="1200" />
</p>

---

## 4. 日内周期性与自相关分析（自动化脚本特征）

按星期和小时绘制的热力图呈现出典型的垂直集中分布（与星期几无关）：
- **每日 `23:00`–`23:59` 极端高峰：** 欺诈率飙升至 **`30%` 以上**。
- **次高峰 `12:00`–`14:00`：** 欺诈率维持在 **`10%–15%`**。
- **其余时段：** 基础欺诈率极低（`0%–5%`）。

<p align="center">
  <img src="../plots/daily_transactions_heatmap.png" alt="按小时和星期分布的欺诈集中度热力图" width="1200" />
</p>

小时级欺诈率的 **自相关函数（ACF）** 在 24 小时整数倍处出现极其孤立且显著的尖峰（**Lag 24 = `0.9228`**、**Lag 48 = `0.9232`**），从数学上印证了日终时段存在高度周期性的 **自动化脚本攻击**。

<p align="center">
  <img src="../plots/hourly_fraud_autocorrelation.png" alt="小时级欺诈率自相关图" width="1200" />
</p>

---

## 5. 交易速率、金额变化率与标签延迟

### 5.1 速率检查与滑动窗口（1 小时与 24 小时）
- **1 小时窗口：** `522,324` 笔交易为孤立发生（欺诈率 `3.91%`），仅 `1,201` 笔在 1 小时内出现连续交易（欺诈率 `3.25%`）。
- **24 小时窗口：** 无论正常交易（`94.68%`）还是欺诈交易（`94.51%`），绝大多数在 24 小时内仅出现 `1` 笔；24 小时内 `3` 笔及以上的交易在两类中均不足 `0.2%`。

<p align="center">
  <img src="../plots/fraud_rate_by_frequency_1h.png" alt="1小时窗口交易频次对应的欺诈率" width="1200" />
</p>

<p align="center">
  <img src="../plots/distribution_tx_count_24h_by_fraud.png" alt="24小时交易次数按类别的百分比分布" width="1200" />
</p>

### 5.2 个体消费偏离度（`amount_ratio`）
将当前交易金额与同一客户上一笔交易金额之比按分位数分组后：
- 欺诈风险随金额波动逐级攀升：从 *Very Low Change* 的 **`2.79%`** 升至 *Low*（**`4.15%`**）、*Moderate*（**`4.57%`**）和 *High Change*（**`4.82%`**）；在 *Extreme Change* 回落至 **`3.24%`**（该区间多为正常用户的偶发大额消费，如家电采购——正常交易最大比值为 `683.52`，欺诈最高为 `67.62`）。

### 5.3 标签成熟度与确认延迟（*Label Delay* / 删失区间）
- 对比 **成熟区间（Mature Zone，45 天以前）** 的 `458,986` 笔交易（欺诈率 **`3.78%`**）与 **删失区间（Censorship Zone，最近 45 天）** 的 `64,539` 笔交易（欺诈率 **`4.88%`**），可见第四季度的系统性攻击浪潮完全掩盖了常规拒付（*chargeback*）上报延迟带来的低估效应。

<p align="center">
  <img src="../plots/fraud_rate_censorship_zone.png" alt="成熟区间与删失区间欺诈率对比" width="1200" />
</p>

---

## 6. 会话行为、不可能地理速度与夜间新设备异常

- **微额到大额模式（Micro-to-Macro / 试卡检测）：** 严格阈值（`<= R$ 5` 后接 `>= R$ 100`）未命中欺诈；即便放宽至 `<= R$ 31` 后接 `>= R$ 300`（共 `6,125` 条），欺诈率仅为 **`3.76%`**（其余为 `3.91%`）。缺乏分钟级极短时间窗约束时，该规则主要捕获普通用户的日常消费。
- **不可能移动（Impossible Travel `< 60 分钟`）：** 仅 `1,057` 笔满足 60 分钟内跨城交易，欺诈率为中性的 **`3.41%`**（对比 `3.91%`）。经核查，数据集中的邮政编码为合成生成，与实际城市地理归属不匹配。

<p align="center">
  <img src="../plots/fraud_rate_micro_to_macro.png" alt="Micro-to-Macro 模式欺诈率" width="1200" />
</p>

<p align="center">
  <img src="../plots/fraud_rate_impossible_travel.png" alt="不可能地理速度欺诈率" width="1200" />
</p>

- **最强行为风险信号（`is_new_device` × `turno` × `device_type`）：** 使用新设备在所有终端和时段均显著推高风险，其中 **夜间时段移动端使用新设备** 的欺诈率达到全数据集最高峰值 **超过 `34%`**（夜间桌面端 `> 20%`，夜间平板端 `~20%`，下午移动端/桌面端约 `~15%`）。

<p align="center">
  <img src="../plots/fraud_rate_shift_device.png" alt="按时段、设备类型与新设备状态划分的欺诈率" width="1200" />
</p>

---

## 7. 概念漂移与历史内部评分的数据泄露审计

- **`score_interno` 稳定性问题：** 正常用户的内部评分全年稳定在 `~500` 左右且方差较小；而欺诈交易月度波动剧烈，在 1 月、2 月、4 月、6 月、7 月和 12 月的平均分甚至等于或低于正常交易。
- **分布与相关性审计：** `score_interno`（`0–1000`）在两类样本上的 KDE 核密度曲线完全平坦且高度重合（与 `fraude_int` 的线性相关系数仅为 **`-0.000723`**）。所有数值特征中均未出现接近 `±1.0` 的异常相关，排除了回溯性数据泄露（`hour` 相关性最高，为 `0.1899`）。

<p align="center">
  <img src="../plots/concept_drift_internal_score.png" alt="内部评分概念漂移月度检查" width="1200" />
</p>

<p align="center">
  <img src="../plots/data_leakage_audit_internal_score.png" alt="数据泄露审计：内部评分类别密度分布" width="1200" />
</p>

---

## 8. 分析发现到工程决策的映射

| EDA 核心发现 | Pipeline 工程设计决策（`src/fraud_detection/`） |
| :--- | :--- |
| 每日 23 点（>30%）与午间（12–14 点）的规律性峰值 | 周期编码 `hour_sin`/`hour_cos` + 风险标记 `is_hour_23`、`is_lunch_time` |
| 夜间新设备欺诈率飙升至 >34% | 高危交互特征 `is_new_night_device` |
| 交易间隔与金额突变推高风险 | 按客户时序计算 `delta_t_min`、`amount_ratio` 与账户成熟度 `tx_sequence_index` |
| `cidade_regiao` × `tipo_estabelecimento` 非线性交互 | 贝叶斯平滑 `TargetEncoder(smooth="auto")` + `CatBoostClassifier` 对称树 |
| Q4 严重概念漂移与失效的 `score_interno` | 严格 `TimeSeriesSplit`、*Ordered Boosting* 与 `IsolationForest` 异常元特征 |
