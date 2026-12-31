"""Orquestracao do pipeline RAG ponta a ponta.

Duas funcoes principais:

- `index_pdf`: roda uma unica vez para preparar o vectorstore a partir
  do PDF (load -> chunk -> embeddings -> Chroma persistido em disco).

- `answer`: atende uma pergunta usando o vectorstore ja persistido —
  busca os chunks mais similares, monta o contexto e chama o Gemini.

Esta separacao evita indexar o PDF toda vez que a API recebe uma
pergunta (indexacao e cara, retrieval e barato).
"""

from pathlib import Path

from langchain_chroma import Chroma

from src.rag.chunker import chunk_documents
from src.rag.llm import generate_answer
from src.rag.loader import load_pdf
from src.rag.vectorstore import build_vectorstore, load_vectorstore

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VECTORSTORE_DIR = PROJECT_ROOT / "data" / "vectorstore"
DEFAULT_TOP_K = 4


def index_pdf(
    pdf_path: str | Path,
    persist_directory: str | Path = DEFAULT_VECTORSTORE_DIR,
) -> Chroma:
    """Indexa um PDF do zero no vectorstore (overwrite da collection)."""
    documents = load_pdf(pdf_path)
    chunks = chunk_documents(documents)
    return build_vectorstore(chunks, persist_directory=persist_directory)


def answer(
    question: str,
    persist_directory: str | Path = DEFAULT_VECTORSTORE_DIR,
    top_k: int = DEFAULT_TOP_K,
) -> dict:
    """Responde uma pergunta usando o vectorstore ja indexado.

    Returns:
        dict com 'answer' (texto do LLM), 'sources' (paginas citadas)
        e 'chunks_used' (quantos chunks foram passados ao LLM).
    """
    store = load_vectorstore(persist_directory=persist_directory)
    relevant = store.similarity_search(question, k=top_k)

    if not relevant:
        return {
            "answer": "O manual indexado nao tem informacao suficiente para responder.",
            "sources": [],
            "chunks_used": 0,
        }

    context = "\n\n---\n\n".join(chunk.page_content for chunk in relevant)
    sources = sorted({chunk.metadata.get("page", -1) for chunk in relevant})

    llm_response = generate_answer(question=question, context=context)

    return {
        "answer": llm_response,
        "sources": [int(p) for p in sources if p >= 0],
        "chunks_used": len(relevant),
    }
