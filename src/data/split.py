"""Divide o dataset de tickets em treino e teste, estratificado por categoria.

Essa divisao precisa acontecer ANTES de qualquer vetorizacao/treino,
porque o conjunto de teste tem que simular dados que o modelo nunca viu.
Se misturarmos treino e teste antes de separar, qualquer metrica depois
fica otimista e nao reflete o desempenho real em producao.
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# __file__ e o caminho deste arquivo (src/data/split.py); subindo 2
# niveis (data -> src -> raiz) chega na raiz do repo, independente de
# onde o script for chamado.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SEED = 42
TEST_SIZE = 0.2

RAW_PATH = PROJECT_ROOT / "data/raw/tickets_pt.csv"
# Arquivo pequeno, curado a mao, com frases que usam palavras ausentes
# do dataset original (ex.: "rastreio", "enviado", "login") - ver
# docs/dataset.md. Opcional: se nao existir, o split segue so com o
# RAW_PATH normal (isso tambem mantem os testes antigos funcionando
# sem precisar criar esse arquivo em tmp_path).
AUGMENT_PATH = PROJECT_ROOT / "data/raw/tickets_pt_aumento_vocabulario.csv"
TRAIN_PATH = PROJECT_ROOT / "data/processed/train.csv"
TEST_PATH = PROJECT_ROOT / "data/processed/test.csv"
REPORT_PATH = PROJECT_ROOT / "reports/split_summary.json"


def main() -> None:
    raw = pd.read_csv(RAW_PATH)

    # Ficamos so com o texto (ja traduzido pra pt-BR) e o rotulo de
    # categoria - as outras colunas do dataset bruto (flags, intent,
    # instruction_en) nao sao usadas no treino do classificador.
    data = raw.rename(columns={"instruction_pt": "text"})[["text", "category"]]

    if AUGMENT_PATH.exists():
        augment = pd.read_csv(AUGMENT_PATH)
        data = pd.concat([data, augment], ignore_index=True)

    if data["text"].isna().any() or (data["text"].str.strip() == "").any():
        raise ValueError("Existem linhas com texto vazio no dataset.")

    # stratify=data["category"] garante que a proporcao de cada
    # categoria fique igual no treino e no teste, mesmo com o
    # desbalanceamento entre categorias (ACCOUNT ~22% vs CANCEL ~3,5%).
    # random_state fixo (SEED) deixa o split reproduzivel entre rodadas.
    train, test = train_test_split(
        data,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=data["category"],
    )

    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)

    # Resumo em JSON pra auditar depois que o split saiu balanceado
    # como esperado, sem precisar reabrir os CSVs e recalcular na mao.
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
