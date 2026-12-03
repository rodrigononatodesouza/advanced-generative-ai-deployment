"""Testes da etapa de limpeza/vetorizacao de texto (src/features/tfidf.py)."""

from sklearn.feature_extraction.text import TfidfVectorizer

from src.features.tfidf import build_vectorizer, clean_text


def test_clean_text_lowercases_and_strips():
    assert clean_text("  Pedido CANCELADO  ") == "pedido cancelado"


def test_clean_text_collapses_whitespace():
    assert clean_text("muitos   espacos\n\taqui") == "muitos espacos aqui"


def test_build_vectorizer_returns_configured_tfidf():
    vectorizer = build_vectorizer()

    assert isinstance(vectorizer, TfidfVectorizer)
    assert vectorizer.max_features == 5000
    assert vectorizer.ngram_range == (1, 2)
    assert vectorizer.min_df == 2
