"""Guardrails de saida — filtram a RESPOSTA do LLM antes de devolver.

Objetivo: barrar respostas que claramente escapam do escopo do manual
(ex.: LLM respondeu uma piada) ou que incluem PII ou chaves que nao
deveriam vazar. Filtros simples — se bloquear, trocamos por uma
resposta canonica.
"""

import re
from dataclasses import dataclass

# Padroes simples de dado sensivel. Nao e um PII detector completo,
# so cobertura do caso obvio.
EMAIL_PATTERN = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
CPF_PATTERN = re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b")
API_KEY_PATTERN = re.compile(r"(sk-[A-Za-z0-9]{20,}|AIza[A-Za-z0-9_-]{35})")

MIN_ANSWER_LENGTH = 5
FALLBACK_ANSWER = (
    "Nao consegui gerar uma resposta segura com base apenas no manual. "
    "Reformule a pergunta ou procure um atendente humano."
)


@dataclass
class GuardrailResult:
    allowed: bool
    answer: str
    reason: str = ""


def check_output(answer: str) -> GuardrailResult:
    """Valida a resposta do LLM. Se bloquear, devolve FALLBACK_ANSWER."""
    if not answer or len(answer.strip()) < MIN_ANSWER_LENGTH:
        return GuardrailResult(
            allowed=False,
            answer=FALLBACK_ANSWER,
            reason="Resposta vazia ou muito curta.",
        )

    if EMAIL_PATTERN.search(answer):
        return GuardrailResult(
            allowed=False,
            answer=FALLBACK_ANSWER,
            reason="Resposta contem email — possivel vazamento de PII.",
        )

    if CPF_PATTERN.search(answer):
        return GuardrailResult(
            allowed=False,
            answer=FALLBACK_ANSWER,
            reason="Resposta contem CPF — possivel vazamento de PII.",
        )

    if API_KEY_PATTERN.search(answer):
        return GuardrailResult(
            allowed=False,
            answer=FALLBACK_ANSWER,
            reason="Resposta contem padrao de API key.",
        )

    return GuardrailResult(allowed=True, answer=answer.strip())
