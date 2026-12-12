> **Idioma / Language / 语言:** [English (Official)](README.md) | **Português (PT-BR)** | [简体中文 (ZH-CN)](README.zh-CN.md)

# Sistema de Detecção de Fraudes em Tempo Real com Arquitetura Stacked e Data-Oriented Programming

Sistema ponta a ponta de Machine Learning para detecção de fraudes transacionais, estruturado em módulos desacoplados seguindo o paradigma **Data-Oriented Programming (DOP)** — separando contratos de dados (`domain/`), transformações puras e imutáveis (`transformations/`) e efeitos colaterais de I/O, treinamento e visualização (`effects/`).

---

## Sumário

1. [Descrição do Problema](#1-descrição-do-problema)
2. [Resumo dos Principais Achados](#2-resumo-dos-principais-achados)
3. [Solução Proposta](#3-solução-proposta)
4. [Principais Ganhos e Resultados](#4-principais-ganhos-e-resultados)
5. [Arquitetura de Software (DOP)](#5-arquitetura-de-software-dop)
6. [Arquitetura de Produção (System Design Sub-100ms)](#6-arquitetura-de-produção-system-design-sub-100ms)
7. [Como Usar o Pipeline com `uv`](#7-como-usar-o-pipeline-com-uv)
8. [Como Importar e Usar o Modelo Salvo em Python](#8-como-importar-e-usar-o-modelo-salvo-em-python)
9. [Testes Baseados em Propriedades](#9-testes-baseados-em-propriedades)

---

## 1. Descrição do Problema

A área de Prevenção a Fraudes de uma instituição financeira já possuía um processo consolidado para avaliar transações suspeitas. No entanto, o crescimento expressivo do volume de operações tornou a triagem majoritariamente manual lenta, ineficiente e difícil de escalar.

Esse gargalo gera um **desafio duplo para o negócio**:
- **Perdas financeiras diretas:** Fraudes que passam despercebidas em tempo hábil convertem-se em prejuízo financeiro e custos de *chargeback*.
- **Atrito com clientes legítimos:** Falsos positivos bloqueiam compras válidas, degradando a experiência do usuário e a conversão.

Além disso, o diagnóstico inicial revelou que o **score interno legado (`score_interno`)** apresentava severo *concept drift* e correlação linear praticamente nula (`-0,000723`) com a fraude, exigindo uma solução automatizada de Machine Learning capaz de capturar padrões não lineares, resistir a *adversarial drift* e priorizar a fila de revisão humana com baixa latência.

---

## 2. Resumo dos Principais Achados

A análise exploratória sobre **523.525 transações de 2025** (`26.214` clientes, prevalência global de `3,91%`) revelou padrões críticos que orientaram diretamente a modelagem:

- **Bolsões regionais e setoriais:** `Fuel` (`7,5%`) e `Food & Beverage` (`6,6%`) lideram a incidência; em RJ e SP, `Fuel` salta para **`~20%`** das transações.
- **Quebra estrutural no Q4 (*Adversarial Drift*):** Decomposição STL comprova salto na tendência de `3,5%–4,5%` (jan–out) para `5%–6%` (nov–dez) com picos diários de `7%`, apesar de volume operacional constante (`1.427`–`1.439` TPD).
- **Automação no fechamento do dia:** Pico sistemático **> `30%`** entre `23:00` e `23:59` todos os dias e autocorrelação massiva em **Lag 24 (`0,9228`)** e **Lag 48 (`0,9232`)**.
- **Anomalia severa em novo dispositivo noturno:** Transações com `is_new_device=True` à noite atingem **> `34%` de fraude no mobile** (e `> 20%` no desktop).
- **Colapso do score legado:** O `score_interno` exibe distribuição uniforme sobreposta para ambas as classes (`0`–`1000`), sem poder discriminatório consistente.

> **Análise completa com todos os 15 gráficos diagnósticos:** consulte [Principais Achados da EDA (PT-BR)](FINDINGS.pt-BR.md).

---

## 3. Solução Proposta

### 3.1 Engenharia de Features Orientada à EDA

A função pura `build_fraud_features()` transforma os dados brutos (*Bronze*) em atributos validados (*Silver*):
1. **Temporais e Cíclicos:** `hour`, `day_of_week`, `hour_sin`, `hour_cos` (preservando a continuidade circular entre 23h e 0h).
2. **Flags de Risco Sistêmico:** `is_hour_23` e `is_lunch_time` (`12:00`–`14:00`).
3. **Velocidade e Histórico por Cliente:** `delta_t_min`, `amount_ratio` e `tx_sequence_index` (proxy de maturidade da conta).
4. **Interação Crítica:** `is_new_night_device` (`is_new_device & (turno == 'noite')`).

### 3.2 Pré-processamento Sem Vazamento

Encapsulado em Scikit-Learn `ColumnTransformer`:
- **Numéricas e binárias:** `SimpleImputer(strategy="median")`.
- **Categóricas:** `SimpleImputer(strategy="constant", fill_value="missing")` + `TargetEncoder(smooth="auto", target_type="binary")` com suavização bayesiana automática.

### 3.3 Arquitetura *Two-Stage Stacked*

1. **Estágio 1 — `IsolationForest`:** Gera um sinal contínuo não supervisionado de anomalia (normalizado em `[0, 1]`) capaz de detectar desvios estruturais e padrões *zero-day*, injetado como meta-feature.
2. **Estágio 2 — `CatBoostClassifier`:** Usa **Ordered Boosting** (mitigando *target leak* estatístico e *overfitting* sob desbalanceamento) e **árvores simétricas (*oblivious trees*)** para inferência em microssegundos (`iterations=300`, `learning_rate=0.05`, `depth=6`, `auto_class_weights="Balanced"`).

### 3.4 Validação Temporal e Otimização de Limiar

- **`TimeSeriesSplit` (6 folds):** Pré-processador e `IsolationForest` ajustados isoladamente dentro de cada fold, sem vazamento futuro.
- **Calibração de Threshold:** O `optimal_threshold` é obtido sobre a curva Precision-Recall out-of-fold maximizando o F1-Score.
- **Roteamento Operacional:** `APPROVE`, `REVIEW` (fila prioritária de analistas na faixa de incerteza) e `DECLINE`.

---

## 4. Principais Ganhos e Resultados

<p align="center">
  <img src="../plots/mean_precision_recall_curve.png" alt="Curva Precision-Recall Média nos Folds Temporais" width="520" />
</p>

| Indicador | Resultado Obtido | Observação |
| :--- | :--- | :--- |
| **PR-AUC (Validação Temporal)** | **`0,6559 ± 0,013`** (`0,6567 ± 0,012` na curva agregada) | **~17× superior** ao *No-Skill Baseline* (`0,0393`); precisão `> 0,75` até ~`40%–50%` de recall |
| **ROC-AUC Médio (6 Folds)** | **`0,9828`** | Alta capacidade discriminatória com consistência temporal |
| **Ganho de Detecção vs. Score Interno** | **`+18,27 p.p.` em média** | Variação mensal entre **`+16,96 p.p.`** (mín.) e **`+19,83 p.p.`** (máx.) |
| **Economia Financeira Direta** | **`R$ 14.983,00/mês` em média** | Entre **`R$ 13.588,44/mês`** (mín.) e **`R$ 16.078,08/mês`** (máx.) em fraudes evitadas |
| **Impacto Anual Mínimo Estimado** | **`R$ 179.796,00/ano`** | Redução direta de perdas por *chargeback* sobre o método legado |
| **Inferência em Jan/2026** | **`44.451` transações em `< 1s`** | `1.961` fraudes potenciais sinalizadas (`4,41%`) e `95,59%` legítimas (`577 ms` wall time no notebook) |

---

## 5. Arquitetura de Software (DOP)

```text
cases/fraud/
├── config.yaml                      # Configuração YAML centralizada (paths relativos e hiperparâmetros)
├── pyproject.toml                   # Dependências, script CLI e configuração pytest/setuptools
├── main.py                          # Wrapper direto para fraud_detection.cli
├── artefacts/
│   ├── models/                      # Modelos treinados versionados (fraud_model_<YYYYMMDD_HHMMSS>.pkl)
│   └── outputs/                     # Outputs versionados de treino/CV (metrics JSON e monthly comparison CSV)
├── docs/                            # Documentação (EN-US oficial, PT-BR, ZH-CN) + FINDINGS
├── plots/                           # Gráficos gerados na EDA e avaliação
├── src/fraud_detection/
│   ├── cli.py                       # Subcomandos: eda, validate, train, predict, run-all
│   ├── domain/                      # DADOS PUROS: constants.py, schema.py, types.py
│   ├── transformations/             # LÓGICA PURA: validation.py, cleaning.py, features.py, eda.py, preprocessing.py, evaluation.py
│   └── effects/                     # EFEITOS: config.py, io.py, modeling.py, plots.py
└── tests/                           # Testes baseados em propriedades (Hypothesis + pytest)
```

- `domain/` e `transformations/` **nunca realizam I/O** e **nunca mutam DataFrames** (`.copy()`, `.assign()`, `.pipe()`).
- Contratos explícitos (`BRONZE_RAW_SCHEMA`, `BRONZE_INFERENCE_SCHEMA`, `SILVER_FEATURE_SCHEMA`, `GOLD_PREDICTION_SCHEMA`) validados em cada fronteira.

**Vantagens do DOP neste pipeline:**
- **Reprodutibilidade e Determinismo:** Funções puras garantem a mesma saída para a mesma entrada, sem dependência de estado global oculto.
- **Ausência de Efeitos Colaterais Silenciosos:** Transformações imutáveis evitam bugs clássicos de mutação *in-place* entre etapas do pipeline.
- **Alta Testabilidade:** Separar lógica pura de I/O permite testar invariantes com `Hypothesis` em segundos sobre dados sintéticos, sem precisar mockar disco ou modelos.
- **Detecção Precoce de Erros (*Fail-Fast*):** Contratos explícitos (Bronze/Silver/Gold) barram colunas ausentes, nulos inesperados ou valores fora do domínio antes do treino ou inferência.
- **Manutenção e Evolução Simples:** Trocar o armazenamento, adicionar novas features ou expor uma nova interface (CLI, batch ou API) afeta apenas `effects/`, preservando intacta a lógica de domínio.

---

## 6. Arquitetura de Produção (System Design Sub-100ms)

Para servir o modelo no caminho crítico de autorização (~`16.887` TPD / `0,20` TPS médios e picos de `4`–`20` TPS):
- **SLA e Latência:** `p99 < 85 ms` (timeout por tentativa de `35 ms` comportando até 2 retentativas dentro de `100 ms`) e `99,99%` de disponibilidade.
- **Caminho Síncrono:** `Load Balancer` (mTLS) $\rightarrow$ `API Servers` stateless (JWT local) $\rightarrow$ **Redis Cluster** (`~2`–`5 ms`, cache quente de 30 dias em ~`87 MB` de RAM) $\rightarrow$ **ONNX Runtime** embarcado (`~5`–`10 ms`) $\rightarrow$ `APPROVE` / `REVIEW` / `DECLINE`.
- **Caminho Assíncrono:** **Kafka** desacopla persistência de logs no **PostgreSQL (Leader-Follower)** e atualização atômica dos contadores no Redis; binários versionados em Object Storage + MLflow.
- **Resiliência (CAP AP):** Fallback automático para motor de regras estáticas se o Redis falhar, *ring buffer* em memória se o Kafka cair e escalonamento automático para `REVIEW` após 2 timeouts.

---

## 7. Como Usar o Pipeline com `uv`

Execute os comandos a partir de `cases/fraud/`:

```bash
cd cases/fraud
uv sync
```

> **Configuração Central (`config.yaml`), Dados Locais (`.data/`) e Versionamento (`artefacts/`):** Todos os caminhos relativos e hiperparâmetros ficam centralizados em [`config.yaml`](../config.yaml). Os comandos usam `--config config.yaml` por padrão e aceitam sobrescrita via flags da CLI. Os modelos treinados são versionados com data e hora em `artefacts/models/` (`fraud_model_<YYYYMMDD_HHMMSS>.pkl`) e os indicadores de validação/treino em `artefacts/outputs/` (`validation_metrics_<YYYYMMDD_HHMMSS>.json` / `training_metrics_<YYYYMMDD_HHMMSS>.json` e `monthly_comparison_<YYYYMMDD_HHMMSS>.csv`). Conforme o `.gitignore`, `.data/` não é comitado no Git.

### 7.1 Análise Exploratória (EDA) e Geração de Gráficos
```bash
uv run fraud-pipeline eda --input-csv .data/transacoes_historico_2025.csv
# Para regenerar os PNGs em plots/:
uv run fraud-pipeline eda --input-csv .data/transacoes_historico_2025.csv --generate-plots --plots-dir plots
```

### 7.2 Validação Cruzada Temporal e Comparativo Financeiro
Salva os indicadores versionados (`validation_metrics_<YYYYMMDD_HHMMSS>.json` e `monthly_comparison_<YYYYMMDD_HHMMSS>.csv`) em `artefacts/outputs/`:
```bash
uv run fraud-pipeline validate --train-csv .data/transacoes_historico_2025.csv --save-pr-plot --plots-dir plots
```
*(Use `--iso-estimators 1000` para replicar exatamente os 1.000 estimadores da validação do notebook; o padrão é `200`.)*

### 7.3 Treinar do Zero e Versionar Modelo + Outputs de Treino
```bash
# Calibra threshold via CV, treina em 100% da base de 2025 e salva artefatos com data/hora:
uv run fraud-pipeline train \
  --train-csv .data/transacoes_historico_2025.csv \
  --models-dir artefacts/models \
  --outputs-dir artefacts/outputs

# Ou informando um threshold conhecido (pula o CV):
uv run fraud-pipeline train \
  --train-csv .data/transacoes_historico_2025.csv \
  --threshold 0.9067 \
  --models-dir artefacts/models \
  --outputs-dir artefacts/outputs
```

### 7.4 Importar Modelo Salvo e Executar Inferência
Carrega automaticamente a versão `.pkl` mais recente em `artefacts/models/` ou um caminho `.pkl` específico:
```bash
uv run fraud-pipeline predict \
  --input-csv .data/transacoes_jan2026.csv \
  --artifacts-path artefacts/models \
  --output-csv .data/transacoes_jan2026_com_predicoes.csv
```

### 7.5 Executar Tudo Ponta a Ponta
```bash
uv run fraud-pipeline run-all \
  --train-csv .data/transacoes_historico_2025.csv \
  --test-csv .data/transacoes_jan2026.csv \
  --models-dir artefacts/models \
  --outputs-dir artefacts/outputs \
  --output-csv .data/transacoes_jan2026_com_predicoes.csv
```
*(Também disponível via `uv run main.py <subcomando>` ou `uv run python -m fraud_detection.cli <subcomando>`.)*

---

## 8. Como Importar e Usar o Modelo Salvo em Python

```python
from fraud_detection.effects.io import load_artifacts, read_transactions_csv, write_csv
from fraud_detection.effects.modeling import predict_with_artifacts
from fraud_detection.transformations.evaluation import assign_decision_action
from fraud_detection.transformations.features import build_fraud_features

# Carrega o .pkl mais recente de artefacts/models (ou informe um arquivo .pkl específico)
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

## 9. Testes Baseados em Propriedades

```bash
uv run pytest -v
```

Verifica invariantes de imutabilidade, idempotência, determinismo independente da ordem das linhas, conservação de contagens e contratos de schema com `Hypothesis`.

---

## Referência

- Guimarães, Alysson (Nov, 2026). *Design de Uma Arquitetura de Um Sistema de Machine Learning para Detecção de Fraudes Altamente Escalável*. https://k3ybladewielder.medium.com/p-6cb7053de282
