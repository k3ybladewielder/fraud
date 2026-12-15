> **Idioma / Language / 语言:** [English (Official)](STRATEGY.md) | **Português (PT-BR)** | [简体中文 (ZH-CN)](STRATEGY.zh-CN.md) — [Voltar ao README](README.pt-BR.md) | [Achados da EDA](FINDINGS.pt-BR.md)

# Estratégia de Implementação e Detalhamento Técnico

Este documento apresenta a engenharia completa do Pipeline de Detecção de Fraudes — partindo de uma visão geral da arquitetura e afunilando, passo a passo, até os contratos de dados, transformações puras, empilhamento em dois estágios, validação temporal e mecanismos de segurança em I/O implementados em `cases/fraud/`.

---

## Sumário

1. [Visão Geral e Pilares Arquiteturais](#1-visão-geral-e-pilares-arquiteturais)
2. [Fluxo Ponta a Ponta de Execução](#2-fluxo-ponta-a-ponta-de-execução)
3. [Etapa 1 — Configuração e Contratos Medallion (`domain/` e `effects/config.py`)](#3-etapa-1--configuração-e-contratos-medallion-domain-e-effectsconfigpy)
4. [Etapa 2 — Padronização e Engenharia de Features Guiada pela EDA (`cleaning.py` e `features.py`)](#4-etapa-2--padronização-e-engenharia-de-features-guiada-pela-eda-cleaningpy-e-featurespy)
5. [Etapa 3 — Pré-processamento Sem Vazamento (`transformations/preprocessing.py`)](#5-etapa-3--pré-processamento-sem-vazamento-transformationspreprocessingpy)
6. [Etapa 4 — Modelagem Stacked em Dois Estágios (`effects/modeling.py`)](#6-etapa-4--modelagem-stacked-em-dois-estágios-effectsmodelingpy)
7. [Etapa 5 — Validação Temporal, Calibração de Threshold e ROI](#7-etapa-5--validação-temporal-calibração-de-threshold-e-roi)
8. [Etapa 6 — Serialização Segura, Inferência e Roteamento (`effects/io.py` e `cli.py`)](#8-etapa-6--serialização-segura-inferência-e-roteamento-effectsiopy-e-clipy)
9. [Etapa 7 — Verificação Baseada em Propriedades (`tests/`)](#9-etapa-7--verificação-baseada-em-propriedades-tests)

---

## 1. Visão Geral e Pilares Arquiteturais

A implementação resolve três desafios simultâneos revelados pela Análise Exploratória sobre **523.525 transações históricas** (`3,91%` de prevalência de fraude):
1. **Não Estacionariedade Severa (*Adversarial Drift* no Q4):** A taxa de fraude salta de `3,5%–4,5%` (jan–out) para `5%–7%` (nov–dez), enquanto o `score_interno` legado possui correlação linear praticamente nula (`-0,000723`) com fraudes confirmadas.
2. **Sinais Comportamentais e Temporais Não Lineares:** Picos intradiários entre `23:00–23:59` (`> 30%` de fraude, ACF Lag 24 = `0,9228`), `is_new_device` no turno da noite (`> 34%` no mobile) e anomalias localizadas em `Fuel` (`~20%` em RJ e SP).
3. **Confiabilidade e Reprodutibilidade em Produção:** Cada transformação precisa ser determinística, livre de *data leakage* temporal, validada por contratos nas fronteiras e segura para serialização e *serving*.

Para atender a essas restrições, o código combina **três pilares estruturais**:

| Pilar | Escolha de Implementação | Módulos Envolvidos |
| :--- | :--- | :--- |
| **Data-Oriented Programming (DOP)** | Separação estrita entre contratos de dados imutáveis, transformações puras de DataFrame (sem I/O e sem mutação *in-place*) e orquestração com efeitos colaterais. | `domain/` → `transformations/` → `effects/` |
| **Contratos Medallion** | Validação *fail-fast* de presença de colunas, nulidade e limites numéricos nas fronteiras Bronze, Silver e Gold. | `domain/schema.py`, `transformations/validation.py` |
| **Modelagem Stacked em 2 Estágios** | Score não supervisionado do `IsolationForest` empilhado sobre as features pré-processadas e consumido pelo `CatBoostClassifier` (*Ordered Boosting* + árvores simétricas). | `transformations/preprocessing.py`, `effects/modeling.py` |

---

## 2. Fluxo Ponta a Ponta de Execução

Em nível macro, todos os subcomandos da CLI (`eda`, `validate`, `train`, `predict`, `run-all` em `src/fraud_detection/cli.py`) partem da configuração em disco e dos CSVs brutos, atravessam transformações puras e produzem artefatos versionados.

```mermaid
flowchart TD
    CFG["config.yaml + Sobrescritas CLI"] --> LOAD_CFG["load_pipeline_config() -> PipelineConfig"]
    RAW_TR["CSV Histórico Bruto (Bronze)"] --> VAL_B1["validate_schema(BRONZE_RAW_SCHEMA)"]
    VAL_B1 --> FE_TR["build_fraud_features(has_target=True)"]
    FE_TR --> VAL_S1["validate_schema(SILVER_LABELED_FEATURE_SCHEMA)"]

    VAL_S1 --> CV["run_temporal_cv() - TimeSeriesSplit 6 Folds"]
    CV --> TH["find_optimal_f1_threshold() nas Predições OOF"]
    CV --> ROI["build_monthly_comparison_report() vs. score_interno"]

    VAL_S1 --> FINAL_FIT["train_final_pipeline() em 100% dos Dados"]
    TH --> FINAL_FIT
    FINAL_FIT --> BUNDLE["ArtifactBundle (Preprocessor + IsoForest + CatBoost + Bounds + Threshold)"]
    BUNDLE --> SAVE["save_versioned_model() + Sidecar .sha256 + Métricas JSON/CSV"]

    RAW_INF["CSV Novas Transações (Bronze Inferência)"] --> VAL_B2["validate_schema(BRONZE_INFERENCE_SCHEMA)"]
    VAL_B2 --> FE_INF["build_fraud_features(has_target=False)"]
    FE_INF --> VAL_S2["validate_schema(SILVER_FEATURE_SCHEMA)"]
    SAVE --> LOAD_ART["load_artifacts() - SHA-256 + RestrictedUnpickler"]
    LOAD_ART --> SCORE["predict_with_artifacts()"]
    VAL_S2 --> SCORE
    SCORE --> GOLD["validate_schema(GOLD_PREDICTION_SCHEMA) -> APPROVE / REVIEW / DECLINE"]
```

---

## 3. Etapa 1 — Configuração e Contratos Medallion (`domain/` e `effects/config.py`)

Antes de processar qualquer registro, o pipeline estabelece **configuração imutável** e **contratos declarativos de schema**.

### 3.1 Carregamento de Configuração
1. `load_pipeline_config()` (`effects/config.py`) lê `config.yaml` via `yaml.safe_load()` e delega ao construtor puro `pipeline_config_from_dict()` (`domain/types.py`).
2. Cada bloco é materializado como `@dataclass(frozen=True)`:
   - `PathsConfig`: caminhos relativos (`train_csv`, `test_csv`, `predictions_csv`, `models_dir`, `outputs_dir`, `artifacts_path`, `plots_dir`).
   - `FeaturesConfig`: listas de colunas (`numeric`, `binary`, `categorical`) e constantes de engenharia (`hours_in_day=24.0`, `peak_fraud_hour=23`, `lunch_start_hour=12`, `lunch_end_hour=14`, `night_shift_label="noite"`, `default_delta_t_min=999999.0`, `default_amount_ratio=1.0`, `epsilon=1e-5`).
   - `EdaConfig`: parâmetros diagnósticos (`censorship_window_days=45`, `stl_weekly_period=7`, `acf_default_lags=48`, `micro_tx_max_amount=31.0`, `macro_tx_min_amount=300.0`, `impossible_travel_max_minutes=60.0`).
   - `ModelConfig`: hiperparâmetros de CV e dos modelos (`n_splits=6`, `chronological_cv=True`, `random_state=42`, `IsolationForest` e `CatBoostClassifier`).
   - `DecisionConfig`: valida o intervalo `[0.0, 1.0]` e a invariante `review_prob_low <= review_prob_high` dentro de `__post_init__()`.
3. Argumentos de linha de comando sobrescrevem `ModelConfig` de forma imutável via `dataclasses.replace()` em `_apply_model_overrides()`.

### 3.2 Contratos Medallion (`domain/schema.py` e `transformations/validation.py`)
`validate_schema(df, schema)` aplica quatro verificações sem mutar `df`:
- `check_non_empty`: rejeita DataFrames vazios.
- `required_columns`: garante que todas as colunas esperadas estejam presentes.
- `non_null_columns`: rejeita `NaN`/`None` inesperados em chaves críticas e colunas derivadas.
- `numeric_bounds`: converte campos numéricos, verifica finitude (sem `±inf`) e impõe limites `(low, high)`.

| Camada | Contrato | Colunas Obrigatórias e Invariantes |
| :--- | :--- | :--- |
| **Bronze (Treino)** | `BRONZE_RAW_SCHEMA` | 14 colunas base + `flag_fraude`; não nulas em `datahora_transacao`, `nome_cliente`, `valor_transacao`, `flag_fraude`; `valor_transacao >= 0.0`. |
| **Bronze (Inferência)** | `BRONZE_INFERENCE_SCHEMA` | 14 colunas base (sem alvo obrigatório); não nulas em `datahora_transacao`, `nome_cliente`, `valor_transacao`; `valor_transacao >= 0.0`. |
| **Silver (Inferência)** | `SILVER_FEATURE_SCHEMA` | `datahora_transacao`, `nome_cliente` + 16 `MODEL_FEATURES`; todas não nulas; `hour_sin`/`hour_cos` em `[-1.0001, 1.0001]`; `delta_t_min >= 0.0`; `tx_sequence_index >= 1.0`. |
| **Silver (Treino)** | `SILVER_LABELED_FEATURE_SCHEMA` | `SILVER_FEATURE_SCHEMA` + `fraude_int` restrito a `{0, 1}` via `check_binary_target()`. |
| **Gold (Saída)** | `GOLD_PREDICTION_SCHEMA` | `datahora_transacao`, `nome_cliente`, `valor_transacao`, `flag_fraude`, `pred_fraud_int` em `[0, 1]`, `fraud_probability` em `[0.0, 1.0]`. |

---

## 4. Etapa 2 — Padronização e Engenharia de Features Guiada pela EDA (`cleaning.py` e `features.py`)

A função `build_fraud_features(df, has_target, sort_output_chronologically, feature_cfg)` inicia com `df.copy()` e encadeia funções puras com `.pipe()`, garantindo que o DataFrame original nunca seja modificado.

```mermaid
flowchart LR
    IN["DataFrame de Entrada"] --> COPY["df.copy()"]
    COPY --> V_IN["validate_schema(Bronze)"]
    V_IN --> STD["standardize_transactions()"]
    STD --> VEL["add_velocity_and_history_features()"]
    VEL --> CYC["add_temporal_and_cyclic_features()"]
    CYC --> FLG["add_critical_risk_flags()"]
    FLG --> INT["add_interaction_features()"]
    INT --> SORT{"sort_output_chronologically?"}
    SORT -->|Sim| CHRON["sort_chronologically()"]
    SORT -->|Não| V_OUT
    CHRON --> V_OUT["validate_schema(Silver) + check_binary_target()"]
```

### Mecânica Detalhada das Transformações
1. **Padronização Estrita de Tipos (`standardize_transactions`):**
   - Converte `datahora_transacao` com `pd.to_datetime()`.
   - Converte `is_new_device` (e `flag_fraude` quando `has_target=True`) via `_coerce_strict_bool_series()`, que aceita apenas `bool`, `{0, 1}`, `{0.0, 1.0}` ou `{"true", "false", "1", "0"}` — falhando explicitamente diante de `NaN` ou strings arbitrárias.
   - Gera o alvo inteiro `fraude_int`.
2. **Velocidade e Histórico por Cliente (`add_velocity_and_history_features`):**
   - Chama `sort_by_customer_and_time(df)` (`[nome_cliente, datahora_transacao]`) para que a ordem das linhas no CSV de entrada nunca altere as features de histórico (garantindo invariância à permutação).
   - Calcula `delta_t_min`: minutos decorridos desde a transação anterior do mesmo cliente (`groupby("nome_cliente")["datahora_transacao"].shift(1)`), preenchido com `999999.0` na primeira transação do cliente.
   - Calcula `amount_ratio`: `valor_transacao / (prev_amount + 1e-5)`, preenchido com `1.0` na primeira transação.
   - Calcula `tx_sequence_index`: `groupby("nome_cliente").cumcount() + 1` como proxy de maturidade da conta.
3. **Codificação Temporal e Cíclica (`add_temporal_and_cyclic_features`):**
   - Extrai `hour` e `day_of_week`.
   - Projeta a hora no círculo unitário (`angle = 2 * pi * hour / 24.0`) em `hour_sin` e `hour_cos`, preservando continuidade entre `23:00` e `00:00`.
4. **Flags de Risco Sistêmico e Interação (`add_critical_risk_flags`, `add_interaction_features`):**
   - `is_hour_23`: `1` quando `hour == 23`, capturando a janela de scripts automatizados (`> 30%` de fraude).
   - `is_lunch_time`: `1` quando `12 <= hour <= 14`, capturando o pico secundário (`10%–15%` de fraude).
   - `is_new_night_device`: `1` quando `is_new_device & (turno == "noite")`, capturando a anomalia acima de `34%` em mobile noturno.

---

## 5. Etapa 3 — Pré-processamento Sem Vazamento (`transformations/preprocessing.py`)

`extract_model_inputs()` extrai exatamente as **16 `MODEL_FEATURES`** do DataFrame Silver validado:
- **7 Numéricas:** `valor_transacao`, `temperatura_celsius`, `hour_sin`, `hour_cos`, `delta_t_min`, `amount_ratio`, `tx_sequence_index`.
- **4 Binárias:** `is_new_device`, `is_hour_23`, `is_lunch_time`, `is_new_night_device`.
- **5 Categóricas:** `tipo_estabelecimento`, `turno`, `valor_categoria`, `cidade_regiao`, `device_type`.

`create_preprocessor()` instancia um `ColumnTransformer` não ajustado com dois ramos:
1. **`"num"` (11 colunas numéricas + binárias):** `SimpleImputer(strategy="median")`.
2. **`"cat"` (5 colunas categóricas):** `SimpleImputer(strategy="constant", fill_value="missing")` → `TargetEncoder(smooth="auto", target_type="binary", random_state=42)`.

> **Por que `TargetEncoder` com suavização bayesiana:** Bolsões de risco como `Fuel` em RJ/SP exigem codificar o risco categórico sem explodir a dimensionalidade (one-hot) e sem superestimar categorias raras. `smooth="auto"` aplica *shrinkage* em direção à taxa global de fraude, e o ajuste estrito dentro de cada *fold* de treino impede vazamento de alvo da validação para o treinamento.

---

## 6. Etapa 4 — Modelagem Stacked em Dois Estágios (`effects/modeling.py`)

Em vez de enviar as features pré-processadas diretamente para um único classificador, o pipeline empilha um **sinal não supervisionado de anomalia** sobre o **classificador supervisionado**:

```mermaid
flowchart LR
    X_RAW["16 Features Silver"] --> PREP["ColumnTransformer (Fit apenas no Treino)"]
    PREP --> X_PROC["16 Features Numéricas Pré-processadas"]
    X_PROC --> ISO["Estágio 1: IsolationForest (n_estimators=200, contamination=0.04)"]
    ISO --> DEC["decision_function(X_proc)"]
    DEC --> NORM["normalize_anomaly_scores() usando s_min e s_max do Treino"]
    X_PROC --> STACK["stack_anomaly_feature() -> Matriz de 17 Features"]
    NORM --> STACK
    STACK --> CB["Estágio 2: CatBoostClassifier (iterations=300, lr=0.05, depth=6, Balanced)"]
    CB --> PROB["fraud_probability em [0, 1]"]
```

### Mecânica dos Dois Estágios
1. **Estágio 1 — `IsolationForest` (`n_estimators=200`, `contamination=0.04`, `random_state=42`, `n_jobs=-1`):**
   - Ajustado exclusivamente sobre `X_train_proc` (sem rótulos).
   - `decision_function()` atribui valores menores a observações isoladas/anômalas.
   - `normalize_anomaly_scores()` projeta os scores em `[0, 1]` usando os limites `(s_min, s_max)` do conjunto de treino:
     $$\text{anomaly\_rate} = 1.0 - \text{clip}\!\left(\frac{\text{score} - s_{\min}}{s_{\max} - s_{\min} + \varepsilon},\; 0.0,\; 1.0\right)$$
     armazenando `s_min` e `s_max` no `ArtifactBundle` (ou no estado do fold) para que validação e teste sejam escalados estritamente com parâmetros de treino.
   - `stack_anomaly_feature()` anexa `anomaly_rate` como a **17ª coluna** via `np.column_stack()`.
2. **Estágio 2 — `CatBoostClassifier` (`iterations=300`, `learning_rate=0.05`, `depth=6`, `loss_function="Logloss"`, `auto_class_weights="Balanced"`):**
   - **Ordered Boosting:** reduz viés de *prediction shift* e vazamento estatístico ao combinar features históricas com categorias codificadas por alvo sob desbalanceamento de `3,91%`.
   - **Balanceamento Automático:** pondera a classe minoritária de fraude de forma inversamente proporcional à frequência.
   - **Árvores Simétricas (*Oblivious Trees*):** todos os nós de um mesmo nível avaliam a mesma condição de corte, gerando árvores regularizadas e inferência previsível em microssegundos na CPU.

---

## 7. Etapa 5 — Validação Temporal, Calibração de Threshold e ROI

Como a fraude apresenta forte deriva temporal (especialmente no Q4), uma validação cruzada aleatória vazaria padrões de ataques futuros para o treino passado. `run_temporal_cv()` impõe avaliação cronológica em `6` janelas expansivas (`TimeSeriesSplit(n_splits=6)`).

```mermaid
sequenceDiagram
    autonumber
    participant CLI as CLI (cmd_validate / cmd_train)
    participant FE as build_fraud_features()
    participant CV as run_temporal_cv()
    participant Fold as Loop de Folds (1..6 via TimeSeriesSplit)
    participant Eval as evaluation.py

    CLI->>FE: Transformar CSV bruto (Bronze -> Silver)
    FE-->>CLI: DataFrame Silver validado
    CLI->>CV: Enviar DataFrame Silver + ModelConfig
    CV->>CV: sort_chronologically() + extract_model_inputs()

    loop Para cada fold k de 1 a 6
        CV->>Fold: Dividir (train_idx, val_idx) preservando ordem temporal
        Fold->>Fold: Ajustar ColumnTransformer em train_idx e transformar treino/val
        Fold->>Fold: Ajustar IsolationForest em X_tr_proc e capturar (s_min, s_max)
        Fold->>Fold: Normalizar scores de anomalia e empilhar 17ª coluna
        Fold->>Fold: Ajustar CatBoostClassifier em X_tr_cb e prever em X_val_cb
        Fold-->>CV: FoldEvaluation (ROC-AUC, PR-AUC) + predições de validação
    end

    CV->>Eval: find_optimal_f1_threshold(todos y_true e y_prob OOF)
    Eval-->>CV: optimal_threshold (máximo F1 na curva PR)
    CV->>Eval: build_monthly_comparison_report() vs. score_interno
    Eval-->>CV: Ganho mensal de captura + Fraude Evitada ($)
    CV-->>CLI: Resumo de CV, optimal_threshold e monthly_report
```

### Detalhes da Avaliação
- **Isolamento por Fold:** Dentro do loop (`effects/modeling.py`), `fold_preprocessor`, `fold_iso`, `(s_min, s_max)` e `fold_model` são instanciados e ajustados **do zero** em cada fold, com limpeza explícita via `gc.collect()`.
- **Otimização de Threshold (`find_optimal_f1_threshold`):** Concatena todas as 6 janelas *out-of-fold* (`all_validations`) e percorre `precision_recall_curve()` para escolher o `optimal_threshold` que maximiza o F1-Score:
  $$F_1 = \frac{2 \cdot P \cdot R}{P + R + \varepsilon}$$
- **Benchmark de ROI (`build_monthly_comparison_report`):** Normaliza o `score_interno` legado via min-max para `[0, 1]`, aplica corte `>= 0.5` e calcula mês a mês o ganho de detecção (`Diff Pct (%)`) e a **Fraude Evitada ($)** — somando `valor_transacao` exclusivamente nas fraudes reais capturadas pelo pipeline (`pred_eval == True`) que o score legado deixou passar (`pred_internal_score == False`).
- **Treinamento Final (`train_final_pipeline`):** Com o `optimal_threshold` calibrado, reajusta `preprocessor`, `IsolationForest` e `CatBoostClassifier` sobre **100% dos dados rotulados de 2025** e empacota tudo junto com `anomaly_min`, `anomaly_max`, `feature_columns` e `cv_summary` em um `ArtifactBundle`.

---

## 8. Etapa 6 — Serialização Segura, Inferência e Roteamento (`effects/io.py` e `cli.py`)

A persistência do modelo e a inferência seguem um fluxo determinístico com verificações de integridade e proteção contra cargas maliciosas.

```mermaid
sequenceDiagram
    autonumber
    participant User as Usuário CLI / Job Batch
    participant CLI as cli.py (cmd_train / cmd_predict)
    participant IO as effects/io.py
    participant Model as effects/modeling.py
    participant Eval as transformations/evaluation.py

    Note over User,IO: Treinamento e Versionamento (cmd_train)
    CLI->>IO: save_versioned_model(artifacts, models_dir, timestamp_tag)
    IO->>IO: Gravar fraud_model_<YYYYMMDD_HHMMSS>.pkl
    IO->>IO: Calcular SHA-256 e gravar sidecar .pkl.sha256
    CLI->>IO: save_training_outputs(JSON de métricas + CSV mensal)

    Note over User,Eval: Inferência e Proteções (cmd_predict)
    User->>CLI: fraud-pipeline predict --input-csv ... --artifacts-path ...
    CLI->>IO: load_artifacts(artifacts_path)
    IO->>IO: resolve_latest_model_path() (rejeita symlinks, valida padrão)
    IO->>IO: Verificar SHA-256 contra o sidecar .sha256
    IO->>IO: Desserializar via RestrictedUnpickler (allowlist de classes)
    IO-->>CLI: ArtifactBundle verificado
    CLI->>Model: build_fraud_features(has_target=False) -> predict_with_artifacts()
    Model->>Eval: build_prediction_output() + validate_schema(GOLD_PREDICTION_SCHEMA)
    CLI->>Eval: assign_decision_action(prob, optimal_threshold, 0.50, 0.75)
    CLI->>IO: write_csv() via sanitize_csv_dataframe() (neutraliza =,+,-,@)
```

### Salvaguardas de Segurança e Operação
1. **Integridade e Bloqueio de Symlinks (`resolve_latest_model_path`, `load_artifacts`):**
   - Rejeita caminhos simbólicos (*symlinks*) tanto para arquivos `.pkl` quanto para diretórios.
   - Ao receber um diretório, seleciona o artefato mais recente compatível com `^fraud_model_\d{8}_\d{6}\.pkl$`.
   - Valida o hash SHA-256 do `.pkl` contra o arquivo `.pkl.sha256` antes de desserializar.
2. **Desserialização Restrita (`RestrictedUnpickler`):**
   - Sobrescreve `pickle.Unpickler.find_class()` com `_ALLOWED_PICKLE_GLOBALS`, permitindo apenas classes conhecidas de `catboost.core`, `numpy`, `sklearn` e `builtins.slice` — bloqueando execução arbitrária de código em pickles adulterados.
3. **Neutralização de *CSV Formula Injection* (`sanitize_csv_dataframe`):**
   - Toda célula textual gravada por `write_csv()` iniciada por `=`, `+`, `-`, `@`, `\t` ou `\r` (mesmo após espaços iniciais) recebe prefixo `'` para evitar execução de fórmulas em planilhas.
4. **Roteamento Operacional em 3 Faixas (`assign_decision_action`):**
   Mapeia a probabilidade `fraud_probability` ($p$) de cada transação para uma ação `DecisionAction`:

   | Condição de Probabilidade | Ação | Significado Operacional |
   | :--- | :--- | :--- |
   | $p \ge \text{optimal\_threshold}$ | `DECLINE` | Alta confiança de fraude; bloqueio automático. |
   | $\text{review\_prob\_low} \le p < \max(\text{review\_prob\_high},\, \text{optimal\_threshold})$ | `REVIEW` | Zona limítrofe (`0,50` de limite inferior padrão); envia para fila priorizada de analistas. |
   | Caso contrário | `APPROVE` | Baixo risco de fraude; aprovação imediata. |

---

## 9. Etapa 7 — Verificação Baseada em Propriedades (`tests/`)

Além de testes unitários e ponta a ponta, o projeto emprega **testes baseados em propriedades (`Hypothesis` + `pytest`)** em `tests/`:

- **Invariantes do Pipeline (`test_features.py`, `test_eda.py`):**
  - *Imutabilidade:* `build_fraud_features()` nunca modifica o DataFrame recebido.
  - *Conservação de Contagem:* o número de linhas de saída é sempre igual ao de entrada.
  - *Invariância à Permutação:* embaralhar as linhas brutas de entrada gera exatamente as mesmas features após ordenação por cliente e tempo.
  - *Idempotência e Limites:* `hour_sin`/`hour_cos` permanecem sempre em `[-1, 1]`; `tx_sequence_index >= 1`; `delta_t_min >= 0`.
- **Contratos e Configuração (`test_validation.py`, `test_config.py`):**
  - Garante disparo de `SchemaValidationError` para colunas ausentes, nulos inesperados, valores fora dos limites, `NaN`/`inf` e parâmetros inválidos em `DecisionConfig` ou `ModelConfig`.
- **Invariantes de Segurança (`test_security_properties.py`):**
  - Valida que `RestrictedUnpickler` rejeita classes fora da *allowlist*, que `load_artifacts()` detecta adulteração de SHA-256 e bloqueia *symlinks*, e que `sanitize_csv_dataframe()` neutraliza prefixos de fórmula.
- **Integração Ponta a Ponta (`test_pipeline_e2e.py`):**
  - Executa o ciclo completo `build_fraud_features` → `run_temporal_cv` → `train_final_pipeline` → `save_versioned_model` → `load_artifacts` → `predict_with_artifacts` sobre conjuntos sintéticos.
