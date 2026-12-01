"""Treina um classificador XGBoost para a categoria do ticket.

O enunciado so pede "modelo classico (Scikit-learn/XGBoost)" e as
metricas (Acuracia, F1) - nao especifica hiperparametro nenhum. Os
valores em MODEL_PARAMS sao um baseline razoavel escolhido por nos,
sem busca de hiperparametros (grid/random search).
"""

from pathlib import Path

import joblib
import mlflow
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from src.features.tfidf import load_features

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models/model.joblib"
LABEL_ENCODER_PATH = PROJECT_ROOT / "models/label_encoder.joblib"

EXPERIMENT_NAME = "ticket-classificacao-categoria"

SEED = 42
MODEL_PARAMS = {
    # Quantidade de arvores em sequencia (boosting rounds). 200 e um
    # valor moderado: capacidade suficiente pro dataset (~21,5k linhas
    # de treino) sem ficar lento demais nem arriscar overfitting como
    # aconteceria com um numero bem maior sem nenhum controle.
    "n_estimators": 200,
    # Profundidade maxima de cada arvore - esse e o proprio valor
    # padrao do XGBoost, mantido pra limitar quao complexa cada arvore
    # individual pode ficar (evita overfitting em arvores profundas).
    "max_depth": 6,
    # O quanto cada arvore nova corrige o erro das anteriores. Reduzido
    # do padrao do XGBoost (0.3) pra um valor mais conservador: learning
    # rate menor + mais arvores (daí n_estimators=200) tende a
    # generalizar melhor do que poucas arvores com passos grandes, ao
    # custo de mais tempo de treino.
    "learning_rate": 0.1,
    # So reprodutibilidade - mesma seed usada no split.py.
    "random_state": SEED,
    # Log-loss multiclasse, metrica padrao pra esse tipo de problema
    # (11 categorias). Declarar isso explicitamente so silencia um
    # warning do XGBoost nas versoes mais recentes; nao afeta o treino
    # em si porque nao usamos eval_set/early stopping aqui.
    "eval_metric": "mlogloss",
}


def train_model():
    X_train, y_train, X_test, y_test = load_features()

    # XGBoost exige alvo numerico, entao convertemos os rotulos de
    # categoria (strings como "REFUND", "SHIPPING") pra inteiros. O
    # mesmo encoder (ja ajustado no treino) e usado pra transformar o
    # teste, garantindo que os numeros representem as mesmas categorias
    # nos dois conjuntos.
    encoder = LabelEncoder()
    y_train_enc = encoder.fit_transform(y_train)
    y_test_enc = encoder.transform(y_test)

    model = XGBClassifier(**MODEL_PARAMS)
    model.fit(X_train, y_train_enc)

    y_pred = model.predict(X_test)
    # accuracy sozinha esconderia o efeito do desbalanceamento entre
    # categorias (ACCOUNT ~22% vs CANCEL ~3,5%), entao tambem medimos
    # f1 macro, que da peso igual pra cada categoria independente do
    # tamanho dela.
    metrics = {
        "accuracy": accuracy_score(y_test_enc, y_pred),
        "f1_macro": f1_score(y_test_enc, y_pred, average="macro"),
    }

    return model, encoder, metrics


def main() -> None:
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Tudo dentro do with fica registrado como uma unica run do MLflow:
    # cada execucao do treino vira uma entrada rastreavel e comparavel
    # no experimento, sem precisar anotar resultado em lugar nenhum na
    # mao.
    with mlflow.start_run():
        model, encoder, metrics = train_model()

        mlflow.log_params(MODEL_PARAMS)
        mlflow.log_metric("accuracy", metrics["accuracy"])
        mlflow.log_metric("f1_macro", metrics["f1_macro"])

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        joblib.dump(encoder, LABEL_ENCODER_PATH)
        # Alem de salvar em models/, manda uma copia pro MLflow como
        # artefato da run - assim, mesmo se o arquivo local for
        # sobrescrito por um treino novo, a versao daquela run
        # especifica continua recuperavel pelo MLflow.
        mlflow.log_artifact(str(MODEL_PATH))
        mlflow.log_artifact(str(LABEL_ENCODER_PATH))

        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"F1 (macro): {metrics['f1_macro']:.4f}")
        print(f"Modelo salvo em {MODEL_PATH}")
        print(f"Run registrada no experimento '{EXPERIMENT_NAME}'")


if __name__ == "__main__":
    main()
