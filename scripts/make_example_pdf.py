"""Gera um PDF ficticio de manual tecnico pra testar o pipeline RAG.

Nao versionamos PDF no git (evita bloat e questao de licenca). Este
script monta um manual pequeno de um roteador imaginario — texto
suficiente pra ser dividido em varios chunks e responder perguntas
plausiveis durante a demo.

Uso:

    uv run python scripts/make_example_pdf.py

Saida: data/manuais/manual_exemplo.pdf
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "manuais"
OUTPUT_PATH = OUTPUT_DIR / "manual_exemplo.pdf"

SECOES = [
    (
        "1. Visao geral",
        "O Roteador Modelo XR-200 e um equipamento de rede domestico com "
        "suporte a Wi-Fi 6, portas Gigabit Ethernet e gerenciamento via "
        "aplicativo movel. Este manual descreve a instalacao, configuracao "
        "basica e procedimentos de manutencao recomendados.",
    ),
    (
        "2. Instalacao fisica",
        "Conecte o cabo de alimentacao na tomada e o cabo de rede WAN na "
        "porta azul do roteador. Aguarde cerca de 60 segundos ate que a luz "
        "indicadora de internet acenda em verde continuo. O equipamento deve "
        "ficar em local arejado, longe de fontes de calor.",
    ),
    (
        "3. Configuracao inicial",
        "Baixe o aplicativo Router Manager na loja de aplicativos do seu "
        "celular. Abra o aplicativo e siga o assistente para criar o nome da "
        "rede (SSID) e a senha de Wi-Fi. Recomendamos senhas com no minimo "
        "doze caracteres incluindo letras maiusculas, minusculas, numeros e "
        "simbolos.",
    ),
    (
        "4. Reset para configuracao de fabrica",
        "Em caso de perda de senha ou comportamento inesperado, pressione o "
        "botao RESET localizado na parte traseira do roteador por 10 "
        "segundos continuos usando um clipe de papel. Todas as configuracoes "
        "serao apagadas e o roteador reiniciara em modo padrao de fabrica.",
    ),
    (
        "5. Troubleshooting",
        "Sem conexao com a internet: verifique se a luz WAN esta verde. Se "
        "estiver apagada, reinicie o modem da operadora antes do roteador. "
        "Lentidao: posicione o equipamento no centro do ambiente e evite "
        "obstaculos metalicos. Esqueceu a senha: execute o procedimento de "
        "reset descrito na secao 4.",
    ),
    (
        "6. Suporte tecnico",
        "O suporte tecnico esta disponivel de segunda a sexta, das 8h as "
        "18h. Antes de abrir chamado, tenha em maos o numero de serie "
        "impresso na etiqueta inferior do roteador. Nao compartilhe sua "
        "senha de Wi-Fi em canais publicos.",
    ),
]


def main() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(OUTPUT_PATH), pagesize=A4)

    conteudo = [Paragraph("Manual do Roteador XR-200", styles["Title"]), Spacer(1, 18)]
    for titulo, corpo in SECOES:
        conteudo.append(Paragraph(titulo, styles["Heading2"]))
        conteudo.append(Paragraph(corpo, styles["BodyText"]))
        conteudo.append(Spacer(1, 12))

    doc.build(conteudo)
    print(f"PDF gerado em: {OUTPUT_PATH}")
    return OUTPUT_PATH


if __name__ == "__main__":
    main()
