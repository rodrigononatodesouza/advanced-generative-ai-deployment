"""Testes do split estratificado (src/data/split.py).

Usa um dataset sintetico minusculo em vez do data/raw/tickets_pt.csv
real, pra testar a logica de split isoladamente e rapido, sem
depender do dataset de ~27k linhas estar presente.
"""

import json

import pandas as pd
import pytest

from src.data import split

CATEGORIES = ["ACCOUNT", "ORDER", "REFUND", "SHIPPING", "CANCEL"]
ROWS_PER_CATEGORY = 10


@pytest.fixture
def synthetic_raw(tmp_path, monkeypatch):
    rows = [
        {"instruction_pt": f"ticket {category} numero {i}", "category": category}
        for category in CATEGORIES
        for i in range(ROWS_PER_CATEGORY)
    ]
    raw_path = tmp_path / "tickets_pt.csv"
    pd.DataFrame(rows).to_csv(raw_path, index=False)

    monkeypatch.setattr(split, "RAW_PATH", raw_path)
    # Aponta pra um arquivo que nao existe, pra isolar do
    # data/raw/tickets_pt_aumento_vocabulario.csv real do projeto.
    monkeypatch.setattr(split, "AUGMENT_PATH", tmp_path / "sem_aumento.csv")
    monkeypatch.setattr(split, "TRAIN_PATH", tmp_path / "train.csv")
    monkeypatch.setattr(split, "TEST_PATH", tmp_path / "test.csv")
    monkeypatch.setattr(split, "REPORT_PATH", tmp_path / "split_summary.json")


def test_split_preserves_total_rows(synthetic_raw):
    split.main()

    train = pd.read_csv(split.TRAIN_PATH)
    test = pd.read_csv(split.TEST_PATH)
    assert len(train) + len(test) == len(CATEGORIES) * ROWS_PER_CATEGORY


def test_split_is_stratified(synthetic_raw):
    split.main()

    test = pd.read_csv(split.TEST_PATH)
    counts = test["category"].value_counts()
    assert set(counts.index) == set(CATEGORIES)
    # 20% de 10 linhas por categoria -> 2 linhas de cada no teste.
    assert all(counts == 2)


def test_split_writes_summary_report(synthetic_raw):
    split.main()

    summary = json.loads(split.REPORT_PATH.read_text())
    assert summary["seed"] == split.SEED
    assert summary["train_rows"] + summary["test_rows"] == len(CATEGORIES) * ROWS_PER_CATEGORY


def test_split_raises_on_empty_text(tmp_path, monkeypatch):
    raw_path = tmp_path / "tickets_pt.csv"
    pd.DataFrame({"instruction_pt": ["", "algo"], "category": ["A", "B"]}).to_csv(
        raw_path, index=False
    )

    monkeypatch.setattr(split, "RAW_PATH", raw_path)
    monkeypatch.setattr(split, "AUGMENT_PATH", tmp_path / "sem_aumento.csv")
    monkeypatch.setattr(split, "TRAIN_PATH", tmp_path / "train.csv")
    monkeypatch.setattr(split, "TEST_PATH", tmp_path / "test.csv")
    monkeypatch.setattr(split, "REPORT_PATH", tmp_path / "split_summary.json")

    with pytest.raises(ValueError):
        split.main()
