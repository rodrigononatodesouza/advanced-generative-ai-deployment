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

## Como reproduzir (Parte 2 - RAG + Guardrails)

Pipeline de IA Generativa sobre manuais em PDF, exposto como endpoint
`/chat` na mesma API FastAPI da Parte 1. Stack: LangChain + Chroma
(persistido em disco) + sentence-transformers (`all-MiniLM-L6-v2`,
embeddings locais) + Gemini 2.0 flash como LLM. Ao redor da chamada
ao LLM existem guardrails de **entrada** (prompt injection, pedidos
sensíveis) e de **saída** (PII: email, CPF, API key).

```bash
# chave do Gemini (free tier em https://aistudio.google.com/app/apikey)
# Windows PowerShell:
$env:GOOGLE_API_KEY = "sua_chave_aqui"
# macOS/Linux:
export GOOGLE_API_KEY="sua_chave_aqui"

# 1. gera um PDF de exemplo em data/manuais/ (so pra teste local)
uv run python scripts/make_example_pdf.py

# 2. indexa o PDF no vectorstore (roda uma unica vez por manual)
uv run python -m src.rag.index data/manuais/manual_exemplo.pdf

# 3. sobe a API e testa /chat
uv run uvicorn src.api.main:app --reload
# http://127.0.0.1:8000/docs

# demo dos guardrails (prompt injection bloqueando sem chamar LLM)
uv run python scripts/demo_injection.py

# testes (nao precisa de GOOGLE_API_KEY — usa monkeypatch)
uv run pytest tests/test_guardrails.py tests/test_rag_chunker.py tests/test_chat_endpoint.py
```

Arquitetura, decisões de stack e **privacidade/LGPD aplicada ao LLM**
em [`docs/rag.md`](./docs/rag.md). O trecho de LGPD mapeia os 7
princípios de Cavoukian contra cada controle do pipeline (embeddings
locais, chaves fora do código, PII bloqueado na saída, dado do
Pessoa 4 nunca cruza o `/chat`).
