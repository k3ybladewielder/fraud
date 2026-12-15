> **Language / Idioma / 语言:** **English (Official)** | [Português (PT-BR)](FINDINGS.pt-BR.md) | [简体中文 (ZH-CN)](FINDINGS.zh-CN.md) — [Back to README](README.md)

# Exploratory Data Analysis (EDA) Key Findings

This document consolidates the full diagnostic investigation conducted on **523,525 historical transactions** recorded between `2025-01-01` and `2025-12-31`, grounding every feature engineering, preprocessing, temporal validation, and modeling decision presented in the [Main README (EN-US)](README.md).

---

## Table of Contents

1. [Dataset Overview](#1-dataset-overview)
2. [Sectoral, Geographic & Non-Linear Interaction Concentration](#2-sectoral-geographic--non-linear-interaction-concentration)
3. [Temporal Dynamics, Q4 Structural Break & STL Decomposition](#3-temporal-dynamics-q4-structural-break--stl-decomposition)
4. [Intraday Seasonality & Autocorrelation (Automated Scripts)](#4-intraday-seasonality--autocorrelation-automated-scripts)
5. [Transaction Velocity, Amount Ratio & Label Delay](#5-transaction-velocity-amount-ratio--label-delay)
6. [Session Behavior, Impossible Travel & Nighttime New-Device Anomaly](#6-session-behavior-impossible-travel--nighttime-new-device-anomaly)
7. [Concept Drift & Data Leakage Audit of Legacy Internal Score](#7-concept-drift--data-leakage-audit-of-legacy-internal-score)
8. [Mapping Findings to Engineering Decisions](#8-mapping-findings-to-engineering-decisions)

---

## 1. Dataset Overview

- **Total Volume:** `523,525` transactions across **26,214 unique customers**.
- **Segmentation:** `6` establishment categories (`Pharmacy`, `Supermarket`, `Food & Beverage`, `Fuel`, `E-commerce`, `Retail`) distributed across `7` cities (`Recife`, `Salvador`, `Rio de Janeiro`, `Curitiba`, `São Paulo`, `Porto Alegre`, `Belo Horizonte`).
- **Overall Fraud Prevalence:** `3.91%` (`20,485` confirmed fraudulent transactions).
- **Monetary Profile:**
  - **Overall:** mean `R$ 43.96`, min `R$ 0.50`, max `R$ 722.90`, std `R$ 74.41`.
  - **Fraudulent:** mean `R$ 30.86`, min `R$ 4.41`, max `R$ 218.83`, std `R$ 16.62`.
  - **Legitimate:** mean `R$ 44.50`, min `R$ 0.50`, max `R$ 722.90`, std `R$ 75.79`.
  - **Takeaway:** Fraudulent transactions have a maximum ticket roughly **70% lower** than legitimate ones, indicating an evasion tactic focused on moderate amounts to bypass simple high-ticket threshold rules.

---

## 2. Sectoral, Geographic & Non-Linear Interaction Concentration

- **Highest-Risk Sectors:** `Fuel` (`7.5%`) and `Food & Beverage` (`6.6%`) experience more than double the fraud rate of other categories (`E-commerce` `3.1%`, `Retail` `2.5%`, `Supermarket` `2.4%`, `Pharmacy` `2.3%`).
- **Highest-Risk Cities:** Rio de Janeiro (`5.5%`) and São Paulo (`5.5%`) tie at the top; Belo Horizonte (`3.8%`), Porto Alegre (`3.7%`), and Curitiba (`3.7%`) sit near the global baseline; Salvador and Recife show the lowest rates (`2.6%`).

<p align="center">
  <img src="../plots/proporcao_fraudes_por_estabelecimento.png" alt="Proportion of Fraud by Type of Establishment" width="1200" />
</p>

<p align="center">
  <img src="../plots/proporcao_fraudes_por_cidade.png" alt="Fraud Proportion by City" width="1200" />
</p>

Cross-tabulating **City × Establishment Type** (bars ordered alphabetically: `E-commerce`, `Food & Beverage`, `Fuel`, `Pharmacy`, `Retail`, `Supermarket`) uncovers a sharp non-linear interaction:
- **Fuel Anomaly in RJ & SP:** The `7.5%` spike in `Fuel` is heavily concentrated in Rio de Janeiro and São Paulo, surging to roughly **`20%`** of transactions in that category (3rd bar), whereas the other five cities stay around `2%–3%`.
- **Regional Vulnerability in `Food & Beverage`:** Consistent `8%–9%` fraud rates across five major cities (BH, Curitiba, Porto Alegre, RJ, and SP).
- **Stability in the Northeast:** Recife and Salvador remain uniformly low (`2%–3%`) across all six categories.

<p align="center">
  <img src="../plots/proporcao_fraudes_cidade_estabelecimento.png" alt="Proportion of Fraud by Type of Establishment in Each City" width="1200" />
</p>

---

## 3. Temporal Dynamics, Q4 Structural Break & STL Decomposition

- **Daily Volume:** Operationally flat throughout the year (**`1,427` to `1,439` transactions per day**), with zero collection gaps or outages.
- **Daily Fraud Rate:** Controlled between **`2.5%` and `5%`** from January to October 2025, followed by a **sudden spike to `5%–7%` in November and December** (*adversarial drift*).

<p align="center">
  <img src="../plots/daily_transactions_vol_vs_fraud_rate.png" alt="Daily Transaction Volume vs. Fraud Rate" width="1200" />
</p>

**STL (*Seasonal and Trend decomposition using LOESS*)** with weekly periodicity (`period=7`) proves that:
- **Trend Component:** Stable at `3.5%–4.5%` until October, then jumps to `5%–6%` in Q4—confirming a systemic shift rather than isolated noise.
- **Seasonal Component:** Oscillates symmetrically between `-0.5%` and `+0.5%` year-round.
- **Residual Component:** Stationary dispersion centered around zero (`±0.01`), confirming that trend and weekly seasonality were cleanly separated.

<p align="center">
  <img src="../plots/daily_transactions_stl.png" alt="STL Decomposition of Daily Fraud Rate" width="1200" />
</p>

---

## 4. Intraday Seasonality & Autocorrelation (Automated Scripts)

The hour-by-weekday heatmap exposes a stark vertical pattern independent of the day of the week:
- **Critical Peak from `23:00` to `23:59` every day:** Fraud rate surges **above `30%`**.
- **Secondary Window from `12:00` to `14:00`:** Fraud rate fluctuates between **`10%` and `15%`**.
- **Rest of the Day:** Low baseline incidence (`0%–5%`).

<p align="center">
  <img src="../plots/daily_transactions_heatmap.png" alt="Fraud Concentration by Hour and Day of Week" width="1200" />
</p>

Hourly **Autocorrelation (ACF)** exhibits massive, isolated spikes strictly at 24-hour multiples (**Lag 24 = `0.9228`** and **Lag 48 = `0.9232`**), mathematically confirming a rigid daily cycle consistent with **automated scripts** executing at end-of-day.

<p align="center">
  <img src="../plots/hourly_fraud_autocorrelation.png" alt="Hourly Fraud Rate Autocorrelation" width="1200" />
</p>

---

## 5. Transaction Velocity, Amount Ratio & Label Delay

### 5.1 Velocity Checks & Sliding Windows (1h and 24h)
- **1-Hour Window:** `522,324` transactions occur in isolation (`3.91%` fraud rate), while only `1,201` double-transaction events occur within 1 hour (`3.25%`).
- **24-Hour Window:** Both legitimate (`94.68%`) and fraudulent (`94.51%`) transactions predominantly occur as a single transaction in 24h; `3` or more transactions in 24h account for less than `0.2%` in either class.

<p align="center">
  <img src="../plots/fraud_rate_by_frequency_1h.png" alt="Fraud Rate by Transaction Frequency in a 1-Hour Window" width="1200" />
</p>

<p align="center">
  <img src="../plots/distribution_tx_count_24h_by_fraud.png" alt="Distribution of 24-Hour Transaction Counts by Fraud Class" width="1200" />
</p>

### 5.2 Individual Spending Divergence (`amount_ratio`)
Comparing current transaction value against the same customer's previous purchase (quantile bins):
- Fraud risk climbs steadily from **`2.79%`** (*Very Low Change*) to **`4.15%`** (*Low*), **`4.57%`** (*Moderate*), and **`4.82%`** (*High Change*), then drops to **`3.24%`** in *Extreme Change* (dominated by legitimate one-off large purchases such as appliances — max legitimate ratio `683.52` vs. `67.62` for fraud).

### 5.3 Label Delay & Censorship Zone
- Comparing the **Mature Zone** (older than 45 days, `458,986` transactions, **`3.78%`** fraud rate) against the **Censorship Zone** (most recent 45 days, `64,539` transactions, **`4.88%`** fraud rate) shows that the Q4 systemic attack wave completely outweighed typical chargeback confirmation lag.

<p align="center">
  <img src="../plots/fraud_rate_censorship_zone.png" alt="Fraud Rate Comparison: Mature Zone vs. Censorship Zone" width="1200" />
</p>

---

## 6. Session Behavior, Impossible Travel & Nighttime New-Device Anomaly

- **Micro-to-Macro Pattern (*Card Testing*):** Strict rules (`<= R$ 5` followed by `>= R$ 100`) captured zero frauds; even with relaxed bounds (`<= R$ 31` followed by `>= R$ 300`, `6,125` occurrences), the fraud rate stays at **`3.76%`** vs. **`3.91%`** otherwise — without a tight multi-minute constraint, it captures normal consumer purchasing.
- **Impossible Travel (`< 60 min`):** Only `1,057` city changes occurred within 60 minutes, showing neutral risk (**`3.41%`** vs. **`3.91%`**). Inspection confirmed that postal codes in this dataset are synthetic and do not geographically align with the recorded cities.

<p align="center">
  <img src="../plots/fraud_rate_micro_to_macro.png" alt="Fraud Rate by Micro-to-Macro Pattern" width="1200" />
</p>

<p align="center">
  <img src="../plots/fraud_rate_impossible_travel.png" alt="Fraud Rate by Impossible Geographical Velocity" width="1200" />
</p>

- **Most Severe Behavioral Signal (`is_new_device` × `turno` × `device_type`):** New devices sharply elevate risk across every channel and shift, peaking **above `34%`** on **mobile devices during the night shift** (alongside `> 20%` on desktop and `~20%` on tablet at night, plus `~15%` in the afternoon for mobile/desktop).

<p align="center">
  <img src="../plots/fraud_rate_shift_device.png" alt="Fraud Rate by Shift, Device Type, and New Device Status" width="1200" />
</p>

---

## 7. Concept Drift & Data Leakage Audit of Legacy Internal Score

- **Instability of `score_interno`:** Legitimate users remain tightly clustered around a mean of `~500` over the entire year, whereas fraudulent transactions fluctuate erratically — falling at or below the legitimate mean in January, February, April, June, July, and December.
- **Distribution & Correlation Audit:** The KDE plot of `score_interno` (`0` to `1000`) is flat and virtually identical for both classes (linear correlation **`-0.000723`** with `fraude_int`). No numeric feature exhibits suspicious near-`±1.0` correlation indicative of retrospective target leakage (`hour` leads at `0.1899`).

<p align="center">
  <img src="../plots/concept_drift_internal_score.png" alt="Concept Drift Check: Mean Internal Score by Month and Class" width="1200" />
</p>

<p align="center">
  <img src="../plots/data_leakage_audit_internal_score.png" alt="Data Leakage Audit: Internal Score Distribution by Fraud Class" width="1200" />
</p>

---

## 8. Mapping Findings to Engineering Decisions

| EDA Finding | Pipeline Design Decision (`src/fraud_detection/`) |
| :--- | :--- |
| Systematic intraday peaks at hour 23 (>30%) and lunch (12–14h) | Cyclical `hour_sin`/`hour_cos` + binary flags `is_hour_23` and `is_lunch_time` |
| Severe >34% fraud spike on nighttime new devices | High-risk interaction feature `is_new_night_device` |
| Risk escalation on sharp spending & interval shifts | Customer-ordered `delta_t_min`, `amount_ratio`, and maturity proxy `tx_sequence_index` |
| Non-linear `cidade_regiao` × `tipo_estabelecimento` pockets | Bayesian-smoothed `TargetEncoder(smooth="auto")` + symmetric trees in `CatBoostClassifier` |
| Severe Q4 concept drift & uninformative `score_interno` | Strict `TimeSeriesSplit` CV, *Ordered Boosting*, and unsupervised `IsolationForest` anomaly meta-feature |
