"""Quebra de texto em chunks para indexacao.

O LLM tem limite de contexto e o retrieval fica melhor com pedacos
pequenos e focados. Usamos o RecursiveCharacterTextSplitter do
LangChain: ele tenta quebrar em paragrafos, depois em linhas, depois em
palavras — sempre respeitando um overlap para nao perder contexto no
meio de uma frase.
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Valores escolhidos para manuais tecnicos (paragrafos pequenos).
# Chunk size em caracteres, nao tokens — mais previsivel para debug.
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 100


def chunk_documents(
    documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Divide uma lista de Documents em chunks menores com overlap."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)
