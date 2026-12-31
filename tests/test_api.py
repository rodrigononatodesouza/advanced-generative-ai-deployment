"""Testes da API FastAPI (/health e /predict)."""

from fastapi.testclient import TestClient

from src.api.main import app, artifacts


def test_health_reports_model_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    # Checagem por subset: /health passou a expor tambem `rag_ready`
    # depois do /chat entrar. Igualdade estrita quebraria toda vez que
    # a API ganhasse um novo sinal; subset mantem o teste util sem
    # forcar sincronizacao entre times.
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_returns_known_category(client, toy_artifacts):
    response = client.post("/predict", json={"text": "quero cancelar minha assinatura"})

    assert response.status_code == 200
    body = response.json()
    assert body["category"] in toy_artifacts["encoder"].classes_
    assert 0.0 <= body["confidence"] <= 1.0


def test_predict_rejects_empty_text(client):
    response = client.post("/predict", json={"text": ""})
    assert response.status_code == 422


def test_predict_without_model_returns_503():
    # Simula a API subindo sem o treino ter rodado antes - o endpoint
    # deve responder 503 em vez de quebrar.
    with TestClient(app) as test_client:
        artifacts.pop("model", None)
        response = test_client.post("/predict", json={"text": "qualquer coisa"})

    assert response.status_code == 503
