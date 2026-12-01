"""Ponte entre texto cru e numero: pega os tickets ja em portugues
(data/processed/train.csv e test.csv) e devolve uma matriz TF-IDF
pronta pra qualquer modelo de ML consumir. Tambem persiste o
vetorizador treinado em models/tfidf_vectorizer.joblib pra ser
reaproveitado depois, no treino e na futura API de predict.

Nao treina nenhum modelo, so prepara features - isso isola a
responsabilidade: se um dia trocarmos TF-IDF por outra tecnica de
vetorizacao, so este arquivo muda, e quem consome load_features()
nao precisa saber o que mudou por dentro.
"""

import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# __file__ e o caminho deste arquivo (src/features/tfidf.py); subindo
# 2 niveis (features -> src -> raiz) chega na raiz do repo
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_PATH = PROJECT_ROOT / "data/processed/train.csv"
TEST_PATH = PROJECT_ROOT / "data/processed/test.csv"
VECTORIZER_PATH = PROJECT_ROOT / "models/tfidf_vectorizer.joblib"

# Compilada uma unica vez (fora de funcao) pra nao recompilar a cada
# chamada de clean_text. Casa qualquer sequencia de espacos/tabs/quebras.
WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    # Minusculo pra "Pedido" e "pedido" virarem a mesma palavra pro
    # modelo, strip tira espacos nas pontas. Nao remove acentuacao nem
    # pontuacao porque o texto ja veio relativamente limpo da traducao
    text = text.lower().strip()
    return WHITESPACE_RE.sub(" ", text)


def build_vectorizer() -> TfidfVectorizer:
    # TF-IDF da peso maior a palavras frequentes DENTRO de um ticket mas
    # raras no dataset todo, ou seja, que carregam mais informacao sobre
    # a categoria daquele ticket especifico.
    # max_features=5000: usa so os termos mais relevantes, pra nao
    # explodir a dimensionalidade.
    # ngram_range=(1, 2): considera palavras isoladas e pares de
    # palavras consecutivas (bigramas), que capturam contexto que uma
    # palavra sozinha perde.
    # min_df=2: ignora termos que aparecem em menos de 2 tickets, corta
    # ruido/erro de digitacao unico.
    return TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)


def load_features():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    train["text"] = train["text"].astype(str).map(clean_text)
    test["text"] = test["text"].astype(str).map(clean_text)

    vectorizer = build_vectorizer()
    # fit_transform no treino: aprende o vocabulario TF-IDF so a partir
    # dos dados de treino. transform (sem fit) no teste, usando esse
    # mesmo vocabulario. Isso evita data leakage - se o vetorizador
    # visse o vocabulario do teste tambem, a avaliacao ficaria otimista
    # de um jeito que nao reflete o mundo real, onde o modelo nunca viu
    # os tickets de teste antes.
    X_train = vectorizer.fit_transform(train["text"])
    X_test = vectorizer.transform(test["text"])

    # Salva o vetorizador treinado em disco: na hora de fazer uma
    # predicao nova precisamos do MESMO vocabulario/pesos aprendidos
    # aqui, nao da pra recriar um TfidfVectorizer novo e esperar o
    # mesmo resultado.
    VECTORIZER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    return X_train, train["category"], X_test, test["category"]


def main() -> None:
    # Permite rodar `uv run python -m src.features.tfidf` isoladamente
    # pra conferir que o pipeline esta funcionando, sem precisar ja ter
    # o modelo treinado.
    X_train, _, X_test, _ = load_features()
    print(f"Treino: {X_train.shape[0]} linhas, {X_train.shape[1]} features")
    print(f"Teste: {X_test.shape[0]} linhas")
    print(f"Vetorizador salvo em {VECTORIZER_PATH}")


if __name__ == "__main__":
    main()
