"""Fixtures compartilhadas entre os testes."""

import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from src.api.main import app, artifacts


@pytest.fixture(autouse=True)
def _desliga_audit_log(monkeypatch):
    # Guardrail audit escreve JSON Lines em logs/ por padrao; durante
    # os testes a gente desliga via env var pra nao sujar o disco.
    monkeypatch.setenv("GUARDRAIL_AUDIT", "0")

TOY_TEXTS = [
    "quero cancelar minha assinatura",
    "cancelar a assinatura do servico",
    "qual o status do meu pedido",
    "meu pedido ainda nao chegou",
    "preciso de reembolso da compra",
    "quero o reembolso do pagamento",
]
TOY_CATEGORIES = ["CANCEL", "CANCEL", "ORDER", "ORDER", "REFUND", "REFUND"]


@pytest.fixture(scope="session")
def toy_artifacts():
    """Artefatos minimos (nao os reais) so pra testar o encadeamento
    vetorizador -> modelo -> encoder dentro da API, sem depender dos
    arquivos em data/ e models/ gerados pelo pipeline completo (split,
    tfidf, treino) rodarem antes dos testes.
    """
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(TOY_TEXTS)

    encoder = LabelEncoder()
    y = encoder.fit_transform(TOY_CATEGORIES)

    model = XGBClassifier(n_estimators=10, max_depth=2, eval_metric="mlogloss")
    model.fit(X, y)

    return {"vectorizer": vectorizer, "model": model, "encoder": encoder}


@pytest.fixture
def client(toy_artifacts):
    with TestClient(app) as test_client:
        # Sobrescreve o que o lifespan carregou (ou nao) do disco pelos
        # artefatos de teste, pra nao depender de ja ter rodado o
        # pipeline completo antes de testar a API.
        artifacts.clear()
        artifacts.update(toy_artifacts)
        yield test_client
    artifacts.clear()
