> **Idioma / Language / 语言:** [English (Official)](FINDINGS.md) | **Português (PT-BR)** | [简体中文 (ZH-CN)](FINDINGS.zh-CN.md) — [Voltar ao README](README.pt-BR.md)

# Principais Achados da Análise Exploratória (EDA)

Este documento reúne o diagnóstico completo realizado sobre o histórico de **523.525 transações** registradas entre `01/01/2025` e `31/12/2025`, fundamentando cada decisão de engenharia de features, pré-processamento, validação temporal e modelagem descrita no [README principal (PT-BR)](README.pt-BR.md).

---

## Sumário

1. [Visão Geral da Base de Dados](#1-visão-geral-da-base-de-dados)
2. [Concentração Setorial, Geográfica e Interação Não Linear](#2-concentração-setorial-geográfica-e-interação-não-linear)
3. [Dinâmica Temporal, Quebra Estrutural no Q4 e Decomposição STL](#3-dinâmica-temporal-quebra-estrutural-no-q4-e-decomposição-stl)
4. [Sazonalidade Intradiária e Autocorrelação (Scripts Automatizados)](#4-sazonalidade-intradiária-e-autocorrelação-scripts-automatizados)
5. [Velocidade Transacional, Variação de Valor e Label Delay](#5-velocidade-transacional-variação-de-valor-e-label-delay)
6. [Comportamento de Sessão, Viagem Impossível e Novo Dispositivo Noturno](#6-comportamento-de-sessão-viagem-impossível-e-novo-dispositivo-noturno)
7. [Auditoria de Concept Drift e Data Leakage do Score Legado](#7-auditoria-de-concept-drift-e-data-leakage-do-score-legado)
8. [Mapa Achado → Decisão de Engenharia](#8-mapa-achado--decisão-de-engenharia)

---

## 1. Visão Geral da Base de Dados

- **Volume total:** `523.525` transações distribuídas em **26.214 clientes únicos**.
- **Segmentação:** `6` tipos de estabelecimentos (`Pharmacy`, `Supermarket`, `Food & Beverage`, `Fuel`, `E-commerce`, `Retail`) em `7` cidades (`Recife`, `Salvador`, `Rio de Janeiro`, `Curitiba`, `São Paulo`, `Porto Alegre`, `Belo Horizonte`).
- **Prevalência global de fraude:** `3,91%` (`20.485` fraudes confirmadas).
- **Perfil monetário:**
  - **Geral:** média de `R$ 43,96`, mínimo `R$ 0,50`, máximo `R$ 722,90` e desvio padrão `R$ 74,41`.
  - **Fraudes:** média de `R$ 30,86`, mínimo `R$ 4,41`, máximo `R$ 218,83` e desvio padrão `R$ 16,62`.
  - **Legítimas:** média de `R$ 44,50`, mínimo `R$ 0,50`, máximo `R$ 722,90` e desvio padrão `R$ 75,79`.
  - **Interpretação:** O valor máximo das fraudes é cerca de **70% menor** que o das transações legítimas, indicando tática de fraude em valores moderados para evitar bloqueios baseados apenas em teto de ticket.

---

## 2. Concentração Setorial, Geográfica e Interação Não Linear

- **Setores mais visados:** `Fuel` (`7,5%`) e `Food & Beverage` (`6,6%`) concentram mais que o dobro da média dos demais setores (`E-commerce` `3,1%`, `Retail` `2,5%`, `Supermarket` `2,4%`, `Pharmacy` `2,3%`).
- **Cidades mais visadas:** Rio de Janeiro (`5,5%`) e São Paulo (`5,5%`) lideram a incidência; Belo Horizonte (`3,8%`), Porto Alegre (`3,7%`) e Curitiba (`3,7%`) operam próximas à média global; Salvador e Recife mantêm as menores taxas (`2,6%`).

<p align="center">
  <img src="../plots/proporcao_fraudes_por_estabelecimento.png" alt="Proporção de Fraudes por Tipo de Estabelecimento" width="1200" />
</p>

<p align="center">
  <img src="../plots/proporcao_fraudes_por_cidade.png" alt="Proporção de Fraudes por Cidade" width="1200" />
</p>

Ao cruzar **Cidade × Tipo de Estabelecimento** (ordem alfabética nas barras: `E-commerce`, `Food & Beverage`, `Fuel`, `Pharmacy`, `Retail`, `Supermarket`), identifica-se uma forte interação não linear:
- **Anomalia de Combustíveis em RJ e SP:** A taxa elevada de `Fuel` (`7,5%`) concentra-se fortemente no Rio de Janeiro e em São Paulo, atingindo cerca de **`20%`** das transações dessa categoria (3ª barra), enquanto nas outras cinco cidades permanece entre `2%` e `3%`.
- **Vulnerabilidade Regional em `Food & Beverage`:** Taxas entre `8%` e `9%` ocorrem consistentemente em cinco capitais (BH, Curitiba, Porto Alegre, RJ e SP).
- **Estabilidade no Nordeste:** Recife e Salvador mantêm todas as seis categorias uniformemente baixas (`2%`–`3%`).

<p align="center">
  <img src="../plots/proporcao_fraudes_cidade_estabelecimento.png" alt="Proporção de Fraudes por Tipo de Estabelecimento em Cada Cidade" width="1200" />
</p>

---

## 3. Dinâmica Temporal, Quebra Estrutural no Q4 e Decomposição STL

- **Volume diário:** Estabilidade operacional constante entre **`1.427` e `1.439` transações/dia (TPD)**, sem quedas ou interrupções de coleta.
- **Taxa de fraude diária:** Controlada entre **`2,5%` e `5%`** de janeiro a outubro de 2025, com **salto abrupto para `5%`–`7%` em novembro e dezembro** (*adversarial drift*).

<p align="center">
  <img src="../plots/daily_transactions_vol_vs_fraud_rate.png" alt="Volume Diário de Transações vs. Taxa de Fraude" width="1200" />
</p>

A decomposição **STL (*Seasonal and Trend decomposition using LOESS*)** com período semanal (`period=7`) comprova que:
- **Tendência:** Permanece estável entre `3,5%` e `4,5%` até outubro e salta para `5%`–`6%` no Q4, confirmando que não se trata de ruído pontual;
- **Sazonalidade semanal:** Oscila regularmente entre `-0,5%` e `+0,5%` ao longo do ano inteiro;
- **Resíduos:** Dispersão estacionária em torno de zero (`±0,01`), demonstrando captura adequada da tendência e da sazonalidade semanal.

<p align="center">
  <img src="../plots/daily_transactions_stl.png" alt="Decomposição STL da Taxa Diária de Fraude" width="1200" />
</p>

---

## 4. Sazonalidade Intradiária e Autocorrelação (Scripts Automatizados)

O mapa de calor por hora e dia da semana revela um padrão vertical independente do dia da semana:
- **Pico crítico das `23:00` às `23:59` todos os dias:** Taxa de fraude **superior a `30%`**.
- **Pico secundário das `12:00` às `14:00`:** Taxa oscilando entre **`10%` e `15%`**.
- **Restante do dia:** Incidência basal baixa (`0%` a `5%`).

<p align="center">
  <img src="../plots/daily_transactions_heatmap.png" alt="Concentração de Fraude por Hora e Dia da Semana" width="1200" />
</p>

A função de autocorrelação (**ACF**) da taxa horária de fraude exibe picos massivos e isolados exatamente em múltiplos de 24 horas (**Lag 24 = `0,9228`** e **Lag 48 = `0,9232`**), confirmando matematicamente uma periodicidade diária rígida compatível com **scripts automatizados** operando no fechamento do dia.

<p align="center">
  <img src="../plots/hourly_fraud_autocorrelation.png" alt="Autocorrelação da Taxa Horária de Fraude" width="1200" />
</p>

---

## 5. Velocidade Transacional, Variação de Valor e *Label Delay*

### 5.1 *Velocity Checks* e Janelas Deslizantes (1h e 24h)
- **Janela de 1 hora:** `522.324` transações ocorrem isoladamente (`3,91%` de fraude) e apenas `1.201` registram evento duplo na mesma hora (`3,25%`).
- **Janela de 24 horas:** Tanto clientes legítimos (`94,68%`) quanto fraudes (`94,51%`) ocorrem majoritariamente de forma isolada (`1` transação em 24h); `3` ou mais transações em 24h representam menos de `0,2%` em ambas as classes.

<p align="center">
  <img src="../plots/fraud_rate_by_frequency_1h.png" alt="Taxa de Fraude por Frequência em Janela de 1 Hora" width="1200" />
</p>

<p align="center">
  <img src="../plots/distribution_tx_count_24h_by_fraud.png" alt="Distribuição de Contagem de Transações em 24h por Classe" width="1200" />
</p>

### 5.2 Divergência de Histórico Individual (`amount_ratio`)
Ao comparar o valor atual contra a transação anterior do mesmo cliente (em quantis):
- O risco sobe progressivamente de **`2,79%`** (*Very Low Change*) para **`4,15%`** (*Low*), **`4,57%`** (*Moderate*) e **`4,82%`** (*High Change*), recuando para **`3,24%`** em *Extreme Change* (onde predominam compras legítimas pontuais de alto valor, como eletrodomésticos — razão máxima legítima de `683,52` vs. `67,62` em fraudes).

### 5.3 Maturação de Rótulo (*Label Delay* / Zona de Censura)
- Comparando a **Zona Madura** (histórico anterior a 45 dias, `458.986` transações, taxa **`3,78%`**) com a **Zona de Censura** (últimos 45 dias, `64.539` transações, taxa **`4,88%`**), observa-se que a onda estrutural de ataques no Q4 superou completamente o sub-registro típico do atraso de *chargeback*.

<p align="center">
  <img src="../plots/fraud_rate_censorship_zone.png" alt="Taxa de Fraude: Zona Madura vs. Zona de Censura" width="1200" />
</p>

---

## 6. Comportamento de Sessão, Viagem Impossível e Novo Dispositivo Noturno

- **Padrão Micro-to-Macro (*Card Testing*):** Regras estritas (`<= R$ 5` seguido de `>= R$ 100`) não capturaram fraudes; mesmo com limites ampliados (`<= R$ 31` seguido de `>= R$ 300`, `6.125` ocorrências), a taxa permanece em **`3,76%`** contra **`3,91%`** nas demais — sem janela curta em minutos, o padrão reflete consumo comum.
- **Viagem Impossível (`< 60 min`):** Apenas `1.057` ocorrências com mudança de cidade em menos de 1 hora, registrando taxa neutra (**`3,41%`** vs. **`3,91%`**). Verificou-se que os CEPs da base são sintéticos e não correspondem geograficamente às cidades registradas.

<p align="center">
  <img src="../plots/fraud_rate_micro_to_macro.png" alt="Taxa de Fraude por Padrão Micro-to-Macro" width="1200" />
</p>

<p align="center">
  <img src="../plots/fraud_rate_impossible_travel.png" alt="Taxa de Fraude por Viagem Impossível" width="1200" />
</p>

- **Anomalia Crítica (`is_new_device` × `turno` × `device_type`):** O uso de um novo dispositivo multiplica drasticamente o risco em todos os canais e turnos, atingindo o **pico histórico acima de `34%`** no **mobile durante o turno da noite** (além de `> 20%` no desktop e `~20%` no tablet à noite, e `~15%` no período da tarde para mobile/desktop).

<p align="center">
  <img src="../plots/fraud_rate_shift_device.png" alt="Taxa de Fraude por Turno, Tipo de Dispositivo e Novo Dispositivo" width="1200" />
</p>

---

## 7. Auditoria de *Concept Drift* e *Data Leakage* do Score Legado

- **Instabilidade do `score_interno`:** Usuários legítimos mantêm comportamento estável próximo de `500` com baixa variância; já a classe fraudulenta oscila fortemente e chega a apresentar média igual ou inferior à dos usuários legítimos em meses como janeiro, fevereiro, abril, junho, julho e dezembro.
- **Auditoria de Distribuição e Correlação:** A curva KDE do `score_interno` (`0` a `1000`) é plana e idêntica para ambas as classes (correlação linear de **`-0,000723`** com `fraude_int`). Nenhuma variável apresentou correlação suspeita próxima a `±1,0` que indicasse *data leakage* retrospectivo (`hour` lidera com `0,1899`).

<p align="center">
  <img src="../plots/concept_drift_internal_score.png" alt="Auditoria de Concept Drift do Score Interno" width="1200" />
</p>

<p align="center">
  <img src="../plots/data_leakage_audit_internal_score.png" alt="Auditoria de Data Leakage e Distribuição do Score Interno" width="1200" />
</p>

---

## 8. Mapa Achado → Decisão de Engenharia

| Achado na EDA | Impacto no Pipeline (`src/fraud_detection/`) |
| :--- | :--- |
| Pico intradiário sistemático às 23h (>30%) e almoço (12h–14h) | Features cíclicas `hour_sin`/`hour_cos` + flags `is_hour_23` e `is_lunch_time` |
| Explosão de fraude (>34%) em novos dispositivos à noite | Feature de interação `is_new_night_device` |
| Elevação de risco com variações bruscas de valor e intervalo | `delta_t_min`, `amount_ratio` e proxy de maturidade `tx_sequence_index` |
| Interação não linear `cidade_regiao` × `tipo_estabelecimento` | `TargetEncoder(smooth="auto")` + árvores simétricas no `CatBoostClassifier` |
| Concept drift severo no Q4 e *score_interno* sem poder preditivo | Validação `TimeSeriesSplit` estrita, *Ordered Boosting* e meta-feature de anomalia via `IsolationForest` |
