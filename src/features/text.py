"""Limpa o texto dos tickets e gera a matriz TF-IDF usada no treino."""

import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_PATH = PROJECT_ROOT / "data/processed/train.csv"
TEST_PATH = PROJECT_ROOT / "data/processed/test.csv"
VECTORIZER_PATH = PROJECT_ROOT / "models/tfidf_vectorizer.joblib"

WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = text.lower().strip()
    return WHITESPACE_RE.sub(" ", text)


def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)


def load_features():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    train["text"] = train["text"].astype(str).map(clean_text)
    test["text"] = test["text"].astype(str).map(clean_text)

    vectorizer = build_vectorizer()
    X_train = vectorizer.fit_transform(train["text"])
    X_test = vectorizer.transform(test["text"])

    VECTORIZER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    return X_train, train["category"], X_test, test["category"]


def main() -> None:
    X_train, _, X_test, _ = load_features()
    print(f"Treino: {X_train.shape[0]} linhas, {X_train.shape[1]} features")
    print(f"Teste: {X_test.shape[0]} linhas")
    print(f"Vetorizador salvo em {VECTORIZER_PATH}")


if __name__ == "__main__":
    main()
