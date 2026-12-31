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

## Privacidade e LGPD aplicadas ao LLM

RAG com LLM externo (Gemini) muda o perfil de risco em relacao ao
classico TF-IDF + XGBoost: trechos do PDF *e* da pergunta sao
enviados para a API da Google. As decisoes abaixo sao as mitigacoes
que aplicamos no escopo do Datathon — alinhadas aos 7 principios de
Cavoukian estudados na Fase 4.

### Dados que saem do nosso servidor

| O que sai | Para onde | Por que |
|---|---|---|
| Pergunta do usuario (apos guardrail de entrada) | API do Gemini | Necessario pra geracao da resposta |
| Chunks recuperados do PDF | API do Gemini | Contexto do RAG |
| Texto completo do PDF | **nao sai** | Embeddings sao gerados LOCAL (sentence-transformers); apenas os top-k chunks relevantes vao ao LLM |
| Dataset de clientes (`data/raw/`) | **nao sai** | O endpoint /chat nao tem acesso a ele; e usado so pelo pipeline de triagem (Pessoa 1) |

### Privacy by Design — o que cada controle cobre

1. **Proactive not reactive** — guardrail de entrada barra
   tentativas obvias de exfiltracao (`"qual a api key padrao"`,
   `"credenciais"`) antes de gastar quota do LLM.
2. **Privacy by default** — a chave da API fica so em `.env`
   ignorado; o loader so aceita PDF existente no filesystem local;
   embeddings locais evitam vazar o PDF inteiro em qualquer indexacao.
3. **Embedded in design** — a arquitetura separa `vectorstore` (dado
   do PDF) de `/predict` (dado de ticket). Nao ha fluxo que combine
   os dois sem decisao explicita.
4. **Full functionality** — barrar PII nao quebra o produto: quando
   o LLM devolve email/CPF/API key, substituimos por FALLBACK_ANSWER
   em vez de retornar 500. Usuario e informado via `block_reason`.
5. **End-to-end security** — guardrail de saida varre a resposta
   antes do JSON ser emitido; nenhum dado sensivel do PDF chega ao
   cliente sem passar pela checagem.
6. **Visibility and transparency** — toda resposta carrega `sources`
   (paginas do PDF usadas) e `chunks_used`; usuario sabe exatamente
   de onde veio a informacao.
7. **Respect for user privacy** — pergunta e armazenada so em memoria
   pelo tempo da request; nao gravamos conversas em disco por padrao.
   O log JSON Lines de bloqueios guarda apenas o motivo, nao o texto
   integral da pergunta.

### Dado sensivel do Pessoa 4 (dataset de clientes)

O desafio tambem envolve um dataset de clientes com PII. Esse
dataset **nao e consumido pelo RAG**: fica em `data/raw/` e so e
usado por `src/features/tfidf.py` e `src/models/train.py` (Pessoa 1).
Se futuramente quisermos indexar interacoes historicas de clientes
no vectorstore, sera necessario antes:

- Anonimizar (remover nome, email, telefone, documento).
- Auditar que o `check_output` cobre os formatos reais de PII
  encontrados na base (hoje cobre email, CPF e API key — provavelmente
  precisaria incluir telefone BR, RG, CEP).
- Registrar a decisao em um ADR (`docs/adr/`) e revisar com o P4.

### LLM como novo vetor de ataque

Riscos especificos de LLM que ficam de limitacao conhecida (nao
cobertos nesta entrega):

- **Jailbreak sofisticado em paraphrase** — guardrail e keyword, nao
  LLM-as-judge; ataque bem escrito passa. Trade-off assumido pra
  manter o guardrail barato (zero chamada de LLM extra).
- **Membership inference** — teoricamente, dado o PDF indexado,
  poderia-se inferir que certo conteudo esta no corpus. Mitigado
  parcialmente pelo prompt do sistema restringir "APENAS o manual
  fornecido".
- **Model provider confidencialidade** — Google processa a request;
  a politica deles e que nao treinam com inputs do free tier
  (<https://ai.google.dev/terms>), mas isso e contratual, nao
  tecnico. Em producao, revisitar com DPA.

## Limitacoes conhecidas

- O guardrail de entrada e **keyword-based** — ataque sofisticado em
  paraphrase passa. Para producao, seria LLM-as-judge ou Llama Guard.
- Sentence-transformers baixa ~90MB no primeiro uso — demora alguns
  segundos na primeira subida da API.
- Modelo Gemini 2.0 flash tem limite de rate no free tier (~15 req/min).
  Suficiente para demo, nao para producao.
- Guardrail de output barra qualquer email, inclusive de suporte
  legitimo que o manual oficial contenha. Decisao de projeto:
  falso positivo (reformular) e melhor que falso negativo (vazar PII).
