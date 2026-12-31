"""Chamada ao LLM (Gemini) para geracao da resposta.

A chave da API fica em GOOGLE_API_KEY (variavel de ambiente). Nao
commitamos a chave em lugar nenhum — o .gitignore ja ignora .env.

Modelo escolhido: gemini-2.0-flash — rapido, barato (ou gratis no free
tier) e suficiente para o caso de suporte baseado em PDF.
"""

import os

import google.generativeai as genai

DEFAULT_MODEL = "gemini-2.0-flash"

SYSTEM_PROMPT = """Voce e um assistente de suporte tecnico. Responda a pergunta
do usuario usando APENAS o conteudo do manual fornecido abaixo. Se a resposta
nao estiver no manual, diga claramente que a informacao nao esta disponivel
no documento — NUNCA invente passos, numeros de modelo ou configuracoes.

Seja objetivo e, quando possivel, cite a secao ou pagina do manual.

Manual (trechos relevantes):
---
{context}
---

Pergunta do usuario: {question}

Resposta:"""


def _configure() -> None:
    """Configura o SDK do Gemini com a chave do ambiente."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY nao encontrada no ambiente. "
            "Crie um arquivo .env ou exporte a variavel antes de chamar a API."
        )
    genai.configure(api_key=api_key)


SAFETY_FALLBACK = (
    "O conteudo foi bloqueado pelo filtro de seguranca do modelo. "
    "Reformule a pergunta mantendo o foco no manual."
)


def generate_answer(
    question: str,
    context: str,
    model_name: str = DEFAULT_MODEL,
) -> str:
    """Pergunta ao LLM usando o prompt padrao e o contexto do PDF."""
    _configure()
    prompt = SYSTEM_PROMPT.format(context=context, question=question)
    model = genai.GenerativeModel(model_name)
    response = model.generate_content(prompt)

    # response.text levanta ValueError quando o Gemini bloqueia por
    # safety (sem Candidate valido). A gente intercepta e devolve um
    # fallback — o guardrail de saida depois trata esse texto como
    # resposta normal.
    try:
        return response.text.strip()
    except ValueError:
        return SAFETY_FALLBACK
