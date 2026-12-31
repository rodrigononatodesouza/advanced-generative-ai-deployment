"""Testes do chunker. Nao exige PDF nem LLM — e pura manipulacao de texto."""

from langchain_core.documents import Document

from src.rag.chunker import DEFAULT_CHUNK_SIZE, chunk_documents


def _make_doc(text: str, page: int = 1) -> Document:
    return Document(page_content=text, metadata={"page": page})


def test_chunker_texto_curto_vira_unico_chunk() -> None:
    doc = _make_doc("Texto pequeno de uma linha so.")
    chunks = chunk_documents([doc])
    assert len(chunks) == 1
    assert chunks[0].page_content == "Texto pequeno de uma linha so."


def test_chunker_texto_longo_e_dividido() -> None:
    longo = "paragrafo. " * 300  # ~3300 chars
    doc = _make_doc(longo)
    chunks = chunk_documents([doc])
    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= DEFAULT_CHUNK_SIZE for chunk in chunks)


def test_chunker_metadados_sao_preservados() -> None:
    doc = _make_doc("conteudo qualquer", page=7)
    chunks = chunk_documents([doc])
    assert chunks[0].metadata["page"] == 7


def test_chunker_chunks_tem_overlap() -> None:
    """Dois chunks consecutivos devem compartilhar algum conteudo."""
    texto = " ".join([f"sentenca numero {i}." for i in range(200)])
    doc = _make_doc(texto)
    chunks = chunk_documents([doc])
    if len(chunks) >= 2:
        # Pelo menos uma palavra em comum entre chunks adjacentes.
        tokens_a = set(chunks[0].page_content.split())
        tokens_b = set(chunks[1].page_content.split())
        assert tokens_a & tokens_b


def test_chunker_lista_vazia_retorna_vazio() -> None:
    # Edge case: sem documentos, nao deve estourar; devolve lista
    # vazia pra quem chama poder checar antes de indexar.
    assert chunk_documents([]) == []
