"""Auditoria em JSON Lines dos bloqueios de guardrail.

Objetivo: ter uma metrica quantitativa simples de quantos pedidos
foram barrados e por qual motivo, sem subir uma stack de
observabilidade (Prometheus/Grafana seria pesado pra entrega do
Datathon). O formato JSON Lines segue o mesmo padrao do artefato
`alerts.json` elogiado pelo professor na Fase 4.

Nunca gravamos o texto integral da pergunta (LGPD): guardamos so um
hash sha256 truncado pra poder deduplicar sem expor conteudo.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

Stage = Literal["input", "output", "backend"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_PATH = PROJECT_ROOT / "logs" / "guardrail_events.jsonl"


def _hash_sample(text: str) -> str:
    """Hash curto so pra deduplicar — nao serve pra recuperar texto."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def log_block(
    stage: Stage,
    reason: str,
    sample: str,
    path: Path = DEFAULT_LOG_PATH,
) -> None:
    """Appenda uma linha JSON com o bloqueio no log de auditoria.

    Nao estoura se o log nao puder ser escrito: auditoria falhar
    nunca deve derrubar o endpoint. Erros de IO sao engolidos de
    proposito aqui.
    """
    # Hook pra desabilitar em testes sem precisar de monkeypatch: se
    # a env var estiver "0", nao escreve nada.
    if os.getenv("GUARDRAIL_AUDIT", "1") == "0":
        return

    event = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "reason": reason,
        "sample_hash": _hash_sample(sample),
    }

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")
    except OSError:
        # Auditoria best-effort: se o disco esta cheio, o sistema
        # deve continuar respondendo.
        pass
