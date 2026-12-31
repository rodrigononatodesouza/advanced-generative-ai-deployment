"""Entrypoint CLI para indexar um PDF no vectorstore do RAG.

Uso:
    uv run python -m src.rag.index data/manuais/manual_roteador.pdf

Faz load -> chunk -> embedding -> persistencia em data/vectorstore.
Roda uma vez antes de subir a API (ou toda vez que o PDF mudar).
"""

import sys
from pathlib import Path

from src.rag.pipeline import DEFAULT_VECTORSTORE_DIR, index_pdf


def main() -> int:
    if len(sys.argv) != 2:
        print("Uso: uv run python -m src.rag.index <caminho_do_pdf>", file=sys.stderr)
        return 1

    pdf_path = Path(sys.argv[1])
    if not pdf_path.exists():
        print(f"PDF nao encontrado: {pdf_path}", file=sys.stderr)
        return 1

    print(f"Indexando {pdf_path.name} em {DEFAULT_VECTORSTORE_DIR}...")
    store = index_pdf(pdf_path)
    print(f"Indexacao concluida. Collection: {store._collection.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
