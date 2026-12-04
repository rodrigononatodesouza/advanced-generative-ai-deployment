# Modelo de Classificação de Categoria

## Pipeline

```
data/raw/tickets_pt.csv  +  data/raw/tickets_pt_aumento_vocabulario.csv (opcional)
        │  src/data/split.py (concatena os dois, split estratificado 80/20, seed=42)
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

## Limitação conhecida e enriquecimento de vocabulário

Testando a API manualmente com frases naturais (fora do padrão do dataset original), achamos classificações erradas — ex.: "quero cancelar minha assinatura" caindo em `ACCOUNT`. Investigamos a causa (categorias com significado mais estreito do que o nome sugere, e palavras comuns tipo "enviado"/"rastreio"/"login" ausentes do dataset inteiro) e tentamos reduzir isso com um pequeno arquivo de enriquecimento de vocabulário. Detalhes completos, incluindo o que cada categoria realmente significa e os resultados antes/depois, em [`dataset.md`](./dataset.md#o-que-cada-categoria-realmente-significa-nem-sempre-é-óbvio-pelo-nome).

Resumo: a métrica oficial não muda (ainda ~99,3%, já que são só 30 linhas novas em ~27 mil), mas algumas frases naturais fora do padrão passaram a classificar certo. Não é uma solução completa — é uma limitação inerente do TF-IDF (não entende sinônimos), não um bug a ser corrigido no código.

## Tracking

Cada execução de `src/models/train.py` registra uma run no MLflow local, no experimento `ticket-classificacao-categoria`, com os hiperparâmetros, as métricas e os artefatos (`model.joblib`, `label_encoder.joblib`).

## Artefatos gerados

Nenhum artefato (`data/processed/*.csv`, `models/*.joblib`, `mlruns/`) fica versionado no repositório — são todos gerados localmente rodando o pipeline (ver [`README.md`](../README.md#como-reproduzir-parte-1---triagem)). Só os datasets brutos são commitados: `data/raw/tickets_pt.csv` (original) e `data/raw/tickets_pt_aumento_vocabulario.csv` (enriquecimento, ver seção anterior).
