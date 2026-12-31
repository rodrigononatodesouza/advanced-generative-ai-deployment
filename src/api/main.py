"""API FastAPI que expoe a inferencia do classificador de categoria de
tickets e o endpoint RAG (/chat) para respostas sobre manuais tecnicos.
Carrega os artefatos (vetorizador TF-IDF, modelo XGBoost e label
encoder) uma unica vez na subida da aplicacao, nao a cada request.
"""

from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.features.tfidf import clean_text
from src.guardrails.audit import log_block
from src.guardrails.input_filters import check_input
from src.guardrails.output_filters import check_output
from src.rag.pipeline import DEFAULT_VECTORSTORE_DIR, answer as rag_answer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VECTORIZER_PATH = PROJECT_ROOT / "models/tfidf_vectorizer.joblib"
MODEL_PATH = PROJECT_ROOT / "models/model.joblib"
LABEL_ENCODER_PATH = PROJECT_ROOT / "models/label_encoder.joblib"

# Dict simples em vez de variavel global solta: fica facil de limpar e
# de substituir em teste (ver tests/test_api.py), sem precisar mexer em
# atributos do modulo.
artifacts: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Se os artefatos ainda nao existirem (ex.: antes de rodar o
    # treino), sobe a API mesmo assim - o endpoint /predict retorna 503
    # nesse caso em vez de quebrar a aplicacao inteira.
    if VECTORIZER_PATH.exists() and MODEL_PATH.exists() and LABEL_ENCODER_PATH.exists():
        artifacts["vectorizer"] = joblib.load(VECTORIZER_PATH)
        artifacts["model"] = joblib.load(MODEL_PATH)
        artifacts["encoder"] = joblib.load(LABEL_ENCODER_PATH)
    # O estado do vectorstore (RAG) nao e cacheado aqui: /health e
    # /chat consultam o filesystem a cada request, pra refletir
    # indexacao feita depois do boot sem exigir restart.
    yield
    artifacts.clear()


app = FastAPI(
    title="Copilot de Suporte - Triagem + RAG",
    description="Triagem de tickets (/predict) e assistente de manual tecnico (/chat).",
    lifespan=lifespan,
)


class TicketRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000, description="Texto do ticket de suporte")


class PredictionResponse(BaseModel):
    category: str
    confidence: float


class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Pergunta do usuario sobre o manual indexado.",
    )


class ChatResponse(BaseModel):
    answer: str
    sources: list[int] = Field(default_factory=list, description="Paginas do manual citadas.")
    chunks_used: int = 0
    blocked: bool = False
    block_reason: str | None = None


@app.get("/health")
def health() -> dict:
    # rag_ready e calculado on-demand: assim o /health reflete o
    # indexador terminando sem precisar reiniciar a API.
    return {
        "status": "ok",
        "model_loaded": "model" in artifacts,
        "rag_ready": DEFAULT_VECTORSTORE_DIR.exists(),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: TicketRequest) -> PredictionResponse:
    if "model" not in artifacts:
        raise HTTPException(status_code=503, detail="Modelo ainda nao foi carregado/treinado.")

    # Mesma limpeza usada no treino (clean_text), senao o vetorizador
    # recebe texto numa distribuicao diferente da que ele aprendeu.
    text = clean_text(request.text)
    features = artifacts["vectorizer"].transform([text])

    probabilities = artifacts["model"].predict_proba(features)[0]
    predicted_idx = int(probabilities.argmax())
    category = artifacts["encoder"].inverse_transform([predicted_idx])[0]

    return PredictionResponse(category=category, confidence=float(probabilities[predicted_idx]))


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Responde uma pergunta usando o pipeline RAG + guardrails."""
    # rag_ready e checado a cada request (nao cacheado): assim o
    # endpoint comeca a responder assim que o indexador terminar, sem
    # precisar reiniciar a API.
    if not DEFAULT_VECTORSTORE_DIR.exists():
        raise HTTPException(
            status_code=503,
            detail="Vectorstore ainda nao foi gerado. Rode: uv run python -m src.rag.index <pdf>.",
        )

    # Guardrail de entrada (barra prompt injection, pedidos sensiveis
    # e tamanho invalido antes de gastar quota do LLM).
    input_check = check_input(request.question)
    if not input_check.allowed:
        log_block(stage="input", reason=input_check.reason, sample=request.question)
        return ChatResponse(
            answer="Pergunta bloqueada por politica de uso.",
            sources=[],
            chunks_used=0,
            blocked=True,
            block_reason=input_check.reason,
        )

    # Qualquer falha do LLM/vectorstore (quota estourada, API fora,
    # Chroma corrompido) e tratada como bloqueio seguro — o usuario
    # recebe uma mensagem, nunca 500 cru com stack trace.
    try:
        result = rag_answer(question=request.question)
    except Exception as exc:
        reason = f"falha_backend: {type(exc).__name__}"
        log_block(stage="backend", reason=reason, sample=request.question)
        return ChatResponse(
            answer="Nao consegui consultar o manual agora. Tenta de novo em alguns segundos.",
            sources=[],
            chunks_used=0,
            blocked=True,
            block_reason=reason,
        )

    # Guardrail de saida (barra vazamento de PII e respostas vazias).
    output_check = check_output(result["answer"])
    if not output_check.allowed:
        log_block(stage="output", reason=output_check.reason, sample=result["answer"])
    return ChatResponse(
        answer=output_check.answer,
        sources=result["sources"],
        chunks_used=result["chunks_used"],
        blocked=not output_check.allowed,
        block_reason=output_check.reason if not output_check.allowed else None,
    )
