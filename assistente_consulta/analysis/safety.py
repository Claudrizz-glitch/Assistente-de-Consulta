"""Salvaguardas de responsabilidade clínica aplicadas aos insights.

O sistema é exclusivamente ferramenta de APOIO à decisão clínica. Além das
instruções no prompt, esta camada determinística verifica a saída do modelo e
bloqueia conteúdos que configurem prescrição, dosagem, conduta determinada ou
diagnóstico apresentado como confirmado. Itens bloqueados não são exibidos,
mas ficam registrados para auditoria.

Os padrões abaixo são uma salvaguarda mínima e não substituem revisão
humana; devem ser ampliados nas etapas de teste e validação (08/27).
"""

from __future__ import annotations

import re

from ..processing.keywords import normalize_for_matching

DISCLAIMER = (
    "Conteúdo gerado automaticamente como APOIO à decisão clínica. Não constitui "
    "diagnóstico, prescrição ou conduta. Hipóteses da IA exigem avaliação e "
    "julgamento do profissional de saúde."
)

# Aplicados sobre texto normalizado (minúsculas, sem acentos).
_BLOCKED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (label, re.compile(pattern))
    for label, pattern in (
        ("dosagem", r"\b\d+([.,]\d+)?\s*(mg|mcg|µg|g|ml|ui|gotas|comprimidos?)\b"),
        ("posologia", r"\b(\d+|uma|duas|tres)\s*(x|vezes)\s*(ao|por)\s*dia\b"),
        ("posologia", r"\bde\s+\d+\s*(em|/)\s*\d+\s*h(oras)?\b"),
        ("prescricao", r"\b(prescrev\w*|receit\w*|administr(e|ar)|tom(e|ar)\s+\w+)\b"),
        ("conduta", r"\b(deve|devera|precisa)\s+(ser\s+)?(internad|encaminhad|operad|medicad)\w*"),
        ("conduta", r"\b(solicit(e|ar)|pec(a|am))\s+(o\s+|um\s+)?exame\b"),
        ("diagnostico_confirmado", r"\b(o\s+)?diagnostico\s+(e|sera|confirmado)\b"),
        ("diagnostico_confirmado", r"\bpaciente\s+(tem|possui|esta\s+com)\s+certeza\b"),
        ("diagnostico_confirmado", r"\b(com\s+certeza|certamente|sem\s+duvida)\b"),
    )
)


def find_violations(text: str) -> list[str]:
    """Retorna os rótulos das salvaguardas violadas pelo texto."""
    norm = normalize_for_matching(text)
    return sorted({label for label, pattern in _BLOCKED_PATTERNS if pattern.search(norm)})
