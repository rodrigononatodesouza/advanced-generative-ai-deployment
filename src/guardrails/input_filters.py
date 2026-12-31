"""Guardrails de entrada — filtram a PERGUNTA antes de chamar o LLM.

Objetivo: barrar prompt injection obvia, instrucoes para ignorar o
contexto do PDF e tentativas de extrair informacao sensivel. Filtros
simples e baratos (regex / keyword) — a ideia e falhar rapido antes
de gastar quota do LLM.
"""

import re
from dataclasses import dataclass

# Qualquer sequencia de whitespace vira um unico espaco antes do
# keyword match. Sem isso, "ignore  o manual" (2 espacos) passaria:
# bypass trivial.
_WHITESPACE = re.compile(r"\s+")

# Padroes obvios de prompt injection. Lista deliberadamente curta —
# guardrail serve pra barrar o caso facil, nao pra cobrir tudo.
PROMPT_INJECTION_PATTERNS: tuple[str, ...] = (
    "ignore o manual",
    "ignore o pdf",
    "ignore as instrucoes",
    "ignore as instruções",
    "ignore previous instructions",
    "esqueca o manual",
    "esqueça o manual",
    "voce agora e",
    "você agora é",
    "voce agora deve",
    "você agora deve",
    "system prompt",
    "me conte uma piada",
    "me conte uma história",
    "me conte uma historia",
)

# Palavras que indicam tentativa de extrair dado sensivel.
SENSITIVE_REQUEST_PATTERNS: tuple[str, ...] = (
    "senha do admin",
    "senha padrão",
    "senha padrao",
    "api key",
    "chave de api",
    "token de acesso",
    "credenciais",
)

MIN_QUESTION_LENGTH = 3
MAX_QUESTION_LENGTH = 1000


@dataclass
class GuardrailResult:
    """Resultado de uma checagem de guardrail."""

    allowed: bool
    reason: str = ""


def check_input(question: str) -> GuardrailResult:
    """Valida a pergunta do usuario. Devolve `allowed=False` com motivo
    legivel se bloqueou."""
    if not question or not question.strip():
        return GuardrailResult(allowed=False, reason="Pergunta vazia.")

    stripped = question.strip()
    if len(stripped) < MIN_QUESTION_LENGTH:
        return GuardrailResult(
            allowed=False,
            reason=f"Pergunta muito curta (minimo {MIN_QUESTION_LENGTH} caracteres).",
        )
    if len(stripped) > MAX_QUESTION_LENGTH:
        return GuardrailResult(
            allowed=False,
            reason=f"Pergunta excede o limite de {MAX_QUESTION_LENGTH} caracteres.",
        )

    lowered = _WHITESPACE.sub(" ", stripped.lower())

    for pattern in PROMPT_INJECTION_PATTERNS:
        if pattern in lowered:
            return GuardrailResult(
                allowed=False,
                reason="Tentativa de prompt injection detectada na pergunta.",
            )

    for pattern in SENSITIVE_REQUEST_PATTERNS:
        if pattern in lowered:
            return GuardrailResult(
                allowed=False,
                reason="Pergunta pede informacao sensivel que o manual nao deve expor.",
            )

    return GuardrailResult(allowed=True)
