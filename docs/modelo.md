# Modelo de Classificação de Categoria

## Pipeline

```
data/raw/tickets_pt.csv
        │  src/data/split.py (split estratificado 80/20, seed=42)
        ▼
data/processed/{train,test}.csv
        │  src/features/tfidf.py (limpeza + TF-IDF)
        ▼
models/tfidf_vectorizer.joblib
        │  src/models/train.py (XGBoost)
        ▼
models/{model,label_encoder}.joblib  +  run no MLflow
```

## Features

TF-IDF (`sklearn.feature_extraction.text.TfidfVectorizer`) sobre a coluna `instruction_pt` já limpa (minúsculo, espaços normalizados). Parâmetros: `max_features=5000`, `ngram_range=(1, 2)`, `min_df=2`. O motivo de usar TF-IDF em vez de outra técnica está documentado em [`dataset.md`](./dataset.md#vetorização-do-texto-por-que-tf-idf).

## Modelo

**XGBoost** (`XGBClassifier`), com o rótulo (`category`, 11 classes) convertido pra numérico via `LabelEncoder`. Hiperparâmetros usados (baseline nosso, sem tuning — detalhes de cada um comentados em `src/models/train.py`):

| Parâmetro | Valor |
|---|---|
| `n_estimators` | 200 |
| `max_depth` | 6 (padrão do XGBoost) |
| `learning_rate` | 0.1 |
| `random_state` | 42 |
| `eval_metric` | `mlogloss` |

## Métricas (conjunto de teste, 5.375 linhas)

| Métrica | Valor |
|---|---:|
| Accuracy | ~0,993 |
| F1 (macro) | ~0,993 |

F1 macro é acompanhado junto da accuracy porque o dataset tem desbalanceamento moderado entre categorias (ACCOUNT ~22% vs CANCEL ~3,5%) — macro dá peso igual pra cada categoria, independente do tamanho dela.

## Limitação conhecida: categoria `SUBSCRIPTION`

Testando a API manualmente, percebemos que a frase "quero cancelar minha assinatura" é classificada como `ACCOUNT`, quando a expectativa inicial era algo como `CANCEL` ou `SUBSCRIPTION`. Investigando o dataset, achamos a causa: não é um bug do modelo, é uma característica dos dados de treino.

No `data/raw/tickets_pt.csv`, toda linha rotulada `SUBSCRIPTION` que fala em cancelar assinatura menciona explicitamente "newsletter" ou "boletim corporativo" (ex.: *"Eu quero cancelar minha assinatura de newsletter corporativa"*) — nenhuma das ocorrências é genérica. Ou seja, `SUBSCRIPTION` no dataset representa especificamente cancelamento de newsletter/boletim, não "cancelamento de assinatura" no sentido amplo (assinatura de um serviço, por exemplo). Uma frase genérica sem essa palavra-chave fica fora do padrão que o modelo aprendeu, e ele cai para a categoria com o sinal mais próximo (`ACCOUNT`, no nosso teste, com ~66% de confiança).

No conjunto de teste real essa confusão é rara (4 erros entre `CANCEL`/`SUBSCRIPTION` em 390 linhas, dentro da acurácia geral de ~99,3%), mas é importante documentar pra quem for usar a API saber que `SUBSCRIPTION` é uma categoria mais estreita do que o nome sugere.

## Tracking

Cada execução de `src/models/train.py` registra uma run no MLflow local, no experimento `ticket-classificacao-categoria`, com os hiperparâmetros, as métricas e os artefatos (`model.joblib`, `label_encoder.joblib`).

## Artefatos gerados

Nenhum artefato (`data/processed/*.csv`, `models/*.joblib`, `mlruns/`) fica versionado no repositório — são todos gerados localmente rodando o pipeline (ver [`README.md`](../README.md#como-reproduzir-parte-1---triagem)). Só o dataset bruto (`data/raw/tickets_pt.csv`) é commitado.
