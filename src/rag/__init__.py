"""Pipeline RAG (Retrieval-Augmented Generation) sobre manuais em PDF.

Fluxo:
    PDF -> loader -> chunker -> embeddings -> vectorstore (Chroma)
    pergunta -> retrieval dos chunks mais similares -> LLM (Gemini) -> resposta
"""
