"""Treina um classificador XGBoost para a categoria do ticket."""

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
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.1,
    "random_state": SEED,
    "eval_metric": "mlogloss",
}


def train_model():
    X_train, y_train, X_test, y_test = load_features()

    encoder = LabelEncoder()
    y_train_enc = encoder.fit_transform(y_train)
    y_test_enc = encoder.transform(y_test)

    model = XGBClassifier(**MODEL_PARAMS)
    model.fit(X_train, y_train_enc)

    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test_enc, y_pred),
        "f1_macro": f1_score(y_test_enc, y_pred, average="macro"),
    }

    return model, encoder, metrics


def main() -> None:
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run():
        model, encoder, metrics = train_model()

        mlflow.log_params(MODEL_PARAMS)
        mlflow.log_metric("accuracy", metrics["accuracy"])
        mlflow.log_metric("f1_macro", metrics["f1_macro"])

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        joblib.dump(encoder, LABEL_ENCODER_PATH)
        mlflow.log_artifact(str(MODEL_PATH))
        mlflow.log_artifact(str(LABEL_ENCODER_PATH))

        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"F1 (macro): {metrics['f1_macro']:.4f}")
        print(f"Modelo salvo em {MODEL_PATH}")
        print(f"Run registrada no experimento '{EXPERIMENT_NAME}'")


if __name__ == "__main__":
    main()
