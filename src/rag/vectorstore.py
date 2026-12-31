"""Indexacao e busca semantica com Chroma + sentence-transformers.

Embeddings: rodam LOCAL via sentence-transformers (modelo pequeno
all-MiniLM-L6-v2 — ~90MB, 384 dimensoes). Isso evita gastar quota da
API do Gemini so para indexar o PDF.

Chroma persiste em disco (data/vectorstore) para nao ter que
reconstruir o indice a cada subida da API.
"""

import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_COLLECTION_NAME = "manuais"


class LocalEmbeddings(Embeddings):
    """Wrapper de sentence-transformers compativel com a interface
    Embeddings do LangChain. Mantido local para nao vazar texto do PDF
    pra servicos externos durante a indexacao."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, convert_to_numpy=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode([text], convert_to_numpy=True)[0].tolist()


def build_vectorstore(
    chunks: list[Document],
    persist_directory: str | Path,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Chroma:
    """Cria do zero um Chroma populado com os chunks fornecidos.

    Qualquer indice antigo em `persist_directory` e apagado antes —
    rodar `index_pdf` duas vezes no mesmo PDF nao deve duplicar os
    chunks (o Chroma usaria UUIDs novos e indexaria por cima).
    """
    persist_path = Path(persist_directory)
    if persist_path.exists():
        shutil.rmtree(persist_path)

    embeddings = LocalEmbeddings()
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=str(persist_path),
    )


def load_vectorstore(
    persist_directory: str | Path,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Chroma:
    """Carrega um Chroma ja persistido em disco (sem reindexar)."""
    embeddings = LocalEmbeddings()
    return Chroma(
        embedding_function=embeddings,
        collection_name=collection_name,
        persist_directory=str(persist_directory),
    )
