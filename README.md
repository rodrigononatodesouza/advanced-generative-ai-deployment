# advanced-generative-ai-deployment

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Maintained](https://img.shields.io/badge/Maintained%3F-yes-brightgreen?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

Datathon Fase 5 — POS TECH. Copilot de Suporte combinando triagem com modelo
classico (Scikit-learn), observabilidade de drift (Evidently) e um pipeline
RAG com Guardrails sobre manuais em PDF.

## Como reproduzir (Parte 1 - Triagem)

Pré-requisito: [uv](https://docs.astral.sh/uv/) instalado.

```bash
# instala as dependências (inclusive as de dev)
uv sync --extra dev

# 1. divide o dataset bruto em treino/teste (estratificado por categoria)
uv run python -m src.data.split

# 2. limpa o texto e gera as features TF-IDF
uv run python -m src.features.tfidf

# 3. treina o classificador (XGBoost) e registra a run no MLflow local
uv run python -m src.models.train

# roda a API localmente (http://127.0.0.1:8000/docs pro Swagger)
uv run uvicorn src.api.main:app --reload

# roda os testes
uv run pytest

# abre o painel do MLflow (experimento "ticket-classificacao-categoria")
uv run mlflow ui
```

Detalhes do dataset e da tradução em [`docs/dataset.md`](./docs/dataset.md); detalhes do modelo e das métricas em [`docs/modelo.md`](./docs/modelo.md).
