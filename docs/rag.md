# Pessoa 2 — RAG e Guardrails

Pipeline de IA Generativa sobre manuais em PDF, integrado como endpoint
`/chat` na API FastAPI que o Pessoa 1 subiu.

## Arquitetura

```
PDF (data/manuais/*.pdf)
 └─ loader (PyPDFLoader)           src/rag/loader.py
     └─ chunker (recursive splitter) src/rag/chunker.py
         └─ embeddings (sentence-transformers, local) src/rag/vectorstore.py
             └─ Chroma persistido em data/vectorstore/  src/rag/vectorstore.py

pergunta do usuario
 └─ guardrail de ENTRADA  src/guardrails/input_filters.py
     └─ retrieval (top-k = 4) no Chroma  src/rag/pipeline.py
         └─ prompt com contexto -> Gemini 2.0 flash  src/rag/llm.py
             └─ guardrail de SAIDA  src/guardrails/output_filters.py
                 └─ resposta JSON com sources e chunks_used
```

## Decisoes de stack

| Componente | Escolha | Por que |
|---|---|---|
| Framework RAG | LangChain | Permite trocar vectorstore/LLM com minimo acoplamento. |
| Vector DB | Chroma (persistido em disco) | API pythonica, zero setup, cabe 1 PDF sem problema. |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` (local) | Gratis, offline, nao consome quota do Gemini na indexacao. |
| LLM | Gemini 2.0 flash (`google-generativeai`) | Free tier generoso, qualidade suficiente, zero custo. |
| Guardrails | Regex / keyword local | Bloqueia o caso obvio sem chamar LLM — rapido e barato. |

## Como rodar

### 1. Variavel de ambiente (chave do Gemini)

Pega uma chave gratis em <https://aistudio.google.com/app/apikey>.

```powershell
# Windows PowerShell
$env:GOOGLE_API_KEY = "sua_chave_aqui"
```

Para persistir, crie um `.env` na raiz do repo (ja esta no `.gitignore`).

### 2. Indexar o PDF no vectorstore

```bash
# Coloca o PDF em data/manuais/ e roda:
uv run python -m src.rag.index data/manuais/manual_roteador.pdf
```

Vai gerar `data/vectorstore/` (persistente).

### 3. Subir a API e testar o /chat

```bash
uv run uvicorn src.api.main:app --reload
```

Em outro terminal:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "Como resetar o roteador?"}'
```

Ou via Swagger: <http://127.0.0.1:8000/docs>

## Guardrails implementados

**Entrada** (`src/guardrails/input_filters.py`):
- Tamanho (3-1000 chars)
- Prompt injection (`ignore o manual`, `voce agora e`, `system prompt`, etc.)
- Pedidos sensiveis (`senha do admin`, `api key`, `credenciais`)

**Saida** (`src/guardrails/output_filters.py`):
- Resposta vazia / muito curta
- Vazamento de PII (email, CPF)
- API keys no texto da resposta

Quando um guardrail bloqueia, a resposta vira `FALLBACK_ANSWER` com `blocked=True` e `block_reason` preenchido — o front/caller decide o que mostrar.

## Testes

```bash
uv run pytest tests/test_guardrails.py tests/test_rag_chunker.py
```

Os testes do chunker nao exigem PDF nem LLM. Testes de pipeline ponta a
ponta precisam de uma GOOGLE_API_KEY valida — rodamos localmente, nao
no CI.

## Limitacoes conhecidas

- O guardrail de entrada e **keyword-based** — ataque sofisticado em
  paraphrase passa. Para producao, seria LLM-as-judge ou Llama Guard.
- Sentence-transformers baixa ~90MB no primeiro uso — demora alguns
  segundos na primeira subida da API.
- Modelo Gemini 2.0 flash tem limite de rate no free tier (~15 req/min).
  Suficiente para demo, nao para producao.
