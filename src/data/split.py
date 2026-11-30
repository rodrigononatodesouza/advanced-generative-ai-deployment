"""Divide o dataset de tickets em treino e teste, estratificado por categoria."""

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SEED = 42
TEST_SIZE = 0.2

RAW_PATH = PROJECT_ROOT / "data/raw/tickets_pt.csv"
TRAIN_PATH = PROJECT_ROOT / "data/processed/train.csv"
TEST_PATH = PROJECT_ROOT / "data/processed/test.csv"
REPORT_PATH = PROJECT_ROOT / "reports/split_summary.json"


def main() -> None:
    raw = pd.read_csv(RAW_PATH)

    data = raw.rename(columns={"instruction_pt": "text"})[["text", "category"]]

    if data["text"].isna().any() or (data["text"].str.strip() == "").any():
        raise ValueError("Existem linhas com texto vazio no dataset.")

    train, test = train_test_split(
        data,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=data["category"],
    )

    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)

    summary = {
        "seed": SEED,
        "test_size": TEST_SIZE,
        "train_rows": len(train),
        "test_rows": len(test),
        "train_category_counts": train["category"].value_counts().to_dict(),
        "test_category_counts": test["category"].value_counts().to_dict(),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Treino: {len(train)} linhas -> {TRAIN_PATH}")
    print(f"Teste: {len(test)} linhas -> {TEST_PATH}")
    print(f"Resumo: {REPORT_PATH}")


if __name__ == "__main__":
    main()
