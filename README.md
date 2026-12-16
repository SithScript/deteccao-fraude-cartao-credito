# Detecção de Fraude em Cartão de Crédito

Projeto prático da trilha **Santander - Dados com Python e IA (DIO)**, desenvolvido em camadas do zero para detectar transações fraudulentas em um cenário de **desbalanceamento extremo**.

---

## 1. O Problema e Por Que o Desbalanceamento Muda a Avaliação

A base de dados reúne **284.807 transações** de cartão de crédito, sendo:
- **284.315 transações normais (`Class = 0`)**: **99,8273%**
- **492 fraudes (`Class = 1`)**: **0,1727%**

As variáveis `V1` a `V28` foram anonimizadas com **PCA** (*Principal Component Analysis*) por privacidade, enquanto `Time` marca o tempo em segundos e `Amount` o valor da transação.

### Por que sair da acurácia?
Um modelo ingênuo que responda **"não é fraude" (`0`) para todas as transações** atinge **99,83% de acurácia**, mas não detecta **nenhuma** fraude (`Recall = 0`). Por isso, a avaliação foca diretamente na **classe de fraude (`1`)**:
- **Recall (Revocação)**: de todas as fraudes reais, quantas o modelo conseguiu encontrar? (Evita prejuízo financeiro por fraudes não barradas.)
- **Precisão (Precision)**: entre as transações marcadas como fraude, quantas eram realmente fraude? (Evita bloquear clientes legítimos com falsos alarmes.)
- **F1-Score**: média harmônica que equilibra Precisão e Recall.
- **Curva Precision-Recall (PR-AUC)**: mais informativa que a curva ROC em bases muito desbalanceadas, pois não é mascarada pelo volume gigantesco de verdadeiros negativos (`0`).

---

## 2. Preparação dos Dados

Como o CSV original (~150 MB) ultrapassa o limite de 100 MB do GitHub, ele **não faz parte do repositório**: o notebook lê os dados diretamente pelo link público da base (`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`), e o `.gitignore` garante que arquivos `*.csv` e o ambiente `.venv/` não sejam versionados.

Etapas aplicadas na preparação:
1. **Transformação logarítmica (`np.log1p`)**: criação de `Amount_log` para reduzir a forte assimetria de `Amount` (mediana `22,00` e máximo `25.691,16` nas normais; mediana `9,25` e máximo `2.125,87` nas fraudes).
2. **Engenharia de variáveis temporais/sequenciais** (calculadas apenas com `Time` e `Amount`, sem vazamento de `Class`):
   - `Hour`: hora aproximada do dia `(Time // 3600) % 24`.
   - `Time_diff`: intervalo em segundos em relação à transação imediatamente anterior.
   - `Amount_roll_mean_5`: média móvel do valor nas últimas 5 transações em sequência.
3. **Divisão estratificada (`train_test_split(..., stratify=y)`)**: 80% treino (**227.845** linhas, **394** fraudes — `0,1729%`) e 20% teste (**56.962** linhas, **98** fraudes — `0,1720%`).
4. **Padronização (`StandardScaler`)**: ajustado exclusivamente nos dados de treino (e posteriormente encapsulado dentro de `Pipeline`) para evitar vazamento de dados (*data leakage*).

---

## 3. Comparação entre os Modelos (Classe Fraude)

Todos os experimentos foram avaliados no mesmo conjunto de teste original (**56.962 transações / 98 fraudes**). As técnicas de reamostragem (**Undersampling** e **SMOTE**) foram aplicadas **apenas no conjunto de treino**:

| Modelo / Estratégia | Recall (Fraude) | Precisão (Fraude) | F1-Score (Fraude) | ROC-AUC | PR-AUC | TP | FN | FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost + Undersampling** | **0,9184** | 0,0338 | 0,0652 | 0,9719 | 0,6012 | 90 | 8 | 2.571 |
| **Regressão Logística + Undersampling** | **0,9184** | 0,0337 | 0,0651 | 0,9770 | 0,5820 | 90 | 8 | 2.579 |
| **Regressão Logística + SMOTE** | 0,9082 | 0,0527 | 0,0996 | 0,9716 | 0,7193 | 89 | 9 | 1.601 |
| **HistGradientBoosting (`balanced`)** | 0,8878 | 0,2900 | 0,4372 | 0,9453 | 0,7251 | 87 | 11 | 213 |
| **XGBoost + SMOTE** | 0,8571 | 0,6412 | 0,7336 | **0,9813** | 0,8506 | 84 | 14 | 47 |
| **XGBoost (`scale_pos_weight`)** | 0,8469 | 0,8469 | 0,8469 | 0,9796 | **0,8729** | 83 | 15 | 15 |
| **Random Forest (`class_weight='balanced'`)** | 0,8061 | 0,8977 | **0,8495** | 0,9568 | 0,8636 | 79 | 19 | 9 |
| **XGBoost (padrão)** | 0,7755 | **0,9157** | 0,8398 | 0,9684 | 0,8370 | 76 | 22 | 7 |
| **Regressão Logística (Baseline)** | 0,6531 | 0,8312 | 0,7314 | 0,9605 | 0,7391 | 64 | 34 | 13 |

### Principais conclusões da comparação
- O **Undersampling** alcançou o maior Recall (`0,9184`), mas descartou quase toda a classe normal no treino e gerou mais de **2.570 falsos alarmes** (`Precisão ≈ 3,4%`).
- O **SMOTE** melhorou muito a precisão em relação ao Undersampling no XGBoost (`0,6412`, apenas 47 falsos alarmes, mantendo `Recall = 0,8571`).
- **XGBoost (`scale_pos_weight`)** e **Random Forest (`class_weight='balanced'`)** entregaram os maiores valores de `PR-AUC` (`0,8729` e `0,8636`) e `F1-Score` (`~0,85`) sem precisar gerar dados sintéticos.

---

## 4. Limiar de Decisão Escolhido e o que o SHAP Mostrou

### Ajuste de limiar no Pipeline (`Random Forest balanced`)
Ao encapsular `StandardScaler` + `RandomForestClassifier(class_weight='balanced')` em um `Pipeline` e variar o limiar de probabilidade:

| Limiar | Recall (Fraude) | Precisão (Fraude) | F1-Score (Fraude) | Detectadas (TP) | Perdidas (FN) | Falsos Alarmes (FP) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0,50` (padrão) | 0,8265 | 0,9000 | 0,8617 | 81 | 17 | 9 |
| `0,40` | 0,8367 | 0,8913 | **0,8632** | 82 | 16 | 10 |
| **`0,30` (escolhido)** | **0,8469** | 0,8384 | 0,8426 | **83** | **15** | 16 |

- **Limiar escolhido (`0,30`)**: reduzir o corte de `0,50` para `0,30` permitiu detectar **+2 fraudes reais** (de 81 para 83 de 98) preservando **83,84% de precisão** (apenas 7 falsos alarmes adicionais).
- Também executamos um `GridSearchCV` com 3 folds no `Pipeline` do **XGBoost** otimizando por `scoring="recall"` (melhor configuração: `max_depth=3`, `n_estimators=100`, `scale_pos_weight=577.3`, Recall CV `0,8630`), chegando a **Recall = `0,8980`** (limiar `0,50`) e **`0,9082`** (limiar `0,30`), porém com queda expressiva de precisão (`0,1841` e `0,0807`), o que reforçou a escolha equilibrada do **Pipeline Random Forest com limiar `0,30`**.

### Explicabilidade com SHAP
A análise com `shap.TreeExplainer` em 500 transações de teste (todas as 98 fraudes + 402 normais) mostrou:
- **Principais variáveis no ranking global (`|SHAP|` médio)**: `V14` (`1,5404`), `V4` (`1,1697`), `V10` (`0,6734`), `V12` (`0,3872`), `V16` (`0,3045`), `V26` (`0,2437`), `V8` (`0,2295`), `V11` (`0,2218`), `V7` (`0,2038`) e `Amount_log` (`0,1652`).
- **Explicação individual (fraude real índice `102444`, probabilidade prevista `0,9996`)**: os valores extremos negativos de `V14` (`-9,490`, impacto SHAP `+2,033`), `V16` (`-7,104`, `+1,104`), `V10` (`-4,651`, `+1,033`), `V12` (`-4,630`, `+0,503`), `V17` (`-7,401`, `+0,499`) e o valor positivo de `V4` (`+2,345`, `+0,938`) foram os principais responsáveis por empurrar a decisão para **fraude**.

---

## 5. O Que Mudou em Relação ao Caminho da Expert

Além de seguir integralmente o roteiro base (EDA, `log1p`, `StandardScaler`, `stratify`, Regressão Logística, Random Forest com `class_weight='balanced'`, XGBoost, curvas ROC/PR, `Pipeline`, limiar `0,30`, `GridSearchCV` por `recall` e `SHAP`), este projeto implementou todas as evoluções propostas:
1. **Organização em camadas**: projeto estruturado passo a passo em 5 camadas didáticas, com ambiente virtual isolado (`.venv`), `requirements.txt` e `.gitignore`.
2. **Comparação prática de reamostragem**: teste direto entre **Undersampling** (`RandomUnderSampler`) e **Oversampling** (`SMOTE`) no treino, demonstrando o impacto na Precisão e no Recall.
3. **Random Forest no `Pipeline` com ajuste de limiar**: inclusão da curva completa de trade-off por limiar (`0,20` a `0,70`) e matrizes de confusão lado a lado (`0,50` vs. `0,30`).
4. **Engenharia de variáveis temporais**: criação de `Hour`, `Time_diff` e `Amount_roll_mean_5` a partir da sequência temporal.
5. **Ampliação de modelos e busca**: adição do `HistGradientBoostingClassifier(class_weight='balanced')` e busca ampliada no `GridSearchCV` com 12 combinações (`n_estimators`, `max_depth`, `scale_pos_weight`).

---

## Estrutura do Repositório

```text
.
├── .gitignore
├── README.md
├── requirements.txt
└── deteccao_fraude_cartao_credito.ipynb
```

## Como Executar Localmente

```bash
# 1. Criar e ativar o ambiente virtual
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# 2. Instalar as dependências
pip install -r requirements.txt

# 3. Abrir o notebook no Jupyter / VS Code ou executar via nbconvert
jupyter notebook deteccao_fraude_cartao_credito.ipynb
```
