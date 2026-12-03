"""API FastAPI que expoe a inferencia do classificador de categoria de
tickets. Carrega os artefatos (vetorizador TF-IDF, modelo XGBoost e
label encoder) uma unica vez na subida da aplicacao, nao a cada request.
"""

from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.features.tfidf import clean_text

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
    yield
    artifacts.clear()


app = FastAPI(
    title="Copilot de Suporte - Triagem de Tickets",
    description="Classifica a categoria de um ticket de suporte a partir do texto.",
    lifespan=lifespan,
)


class TicketRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000, description="Texto do ticket de suporte")


class PredictionResponse(BaseModel):
    category: str
    confidence: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "model" in artifacts}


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
