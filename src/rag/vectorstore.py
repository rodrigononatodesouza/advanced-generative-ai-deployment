"""Indexacao e busca semantica com Chroma + sentence-transformers.

Embeddings: rodam LOCAL via sentence-transformers (modelo pequeno
all-MiniLM-L6-v2 — ~90MB, 384 dimensoes). Isso evita gastar quota da
API do Gemini so para indexar o PDF.

Chroma persiste em disco (data/vectorstore) para nao ter que
reconstruir o indice a cada subida da API.
"""

from pathlib import Path

import chromadb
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

    Reindexar e idempotente: a collection antiga e deletada via API
    do Chroma antes da nova subir. A gente evita `shutil.rmtree` de
    proposito — no Windows o SQLite/HNSW mantem lock em
    `data_level0.bin` enquanto houver conexao aberta, e o rmtree
    quebra com PermissionError.
    """
    persist_path = Path(persist_directory)
    persist_path.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(persist_path))
    try:
        client.delete_collection(collection_name)
    except Exception:
        # Primeira indexacao: a collection ainda nao existe. O tipo
        # da excecao varia entre versoes do Chroma (NotFoundError,
        # ValueError), entao a gente ignora qualquer erro aqui — se
        # falhar de verdade, o Chroma.from_documents abaixo tambem
        # vai falhar e ai o erro aparece pro usuario.
        pass

    embeddings = LocalEmbeddings()
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=str(persist_path),
        client=client,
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
