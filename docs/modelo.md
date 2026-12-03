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

## Tracking

Cada execução de `src/models/train.py` registra uma run no MLflow local, no experimento `ticket-classificacao-categoria`, com os hiperparâmetros, as métricas e os artefatos (`model.joblib`, `label_encoder.joblib`).

## Artefatos gerados

Nenhum artefato (`data/processed/*.csv`, `models/*.joblib`, `mlruns/`) fica versionado no repositório — são todos gerados localmente rodando o pipeline (ver [`README.md`](../README.md#como-reproduzir-parte-1---triagem)). Só o dataset bruto (`data/raw/tickets_pt.csv`) é commitado.
