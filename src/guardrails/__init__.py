"""Guardrails de entrada e saida do pipeline RAG.

Filtros rapidos (sem chamar LLM) que bloqueiam tentativas obvias de
abuso, prompt injection e vazamento de informacao sensivel. Os
filtros rodam em duas etapas:

- `input_filters.check_input`: valida a PERGUNTA antes do retrieval.
- `output_filters.check_output`: valida a RESPOSTA antes de devolver.
"""
