"""Carregamento de manuais em PDF para texto.

Recebe o caminho de um PDF e devolve uma lista de `Document` do LangChain,
cada um representando uma pagina do PDF com o texto e metadados (source,
numero da pagina). Usar o loader do LangChain mantem a compatibilidade
direta com o chunker e o vectorstore nos proximos passos.
"""

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def load_pdf(pdf_path: str | Path) -> list[Document]:
    """Le um PDF e devolve uma lista de Documents (um por pagina)."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF nao encontrado: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Arquivo nao e PDF: {pdf_path}")

    loader = PyPDFLoader(str(pdf_path))
    return loader.load()
