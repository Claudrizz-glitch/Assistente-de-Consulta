"""Critérios limitantes para envio de blocos ao modelo de linguagem.

Objetivo Específico: "Definir critérios limitantes para o envio de blocos de
texto a modelos de linguagem, visando redução de custos e preservação de
contexto". Esta política é determinística e decide, ANTES de qualquer
chamada ao LLM, se um bloco deve ser analisado.

Critérios implementados:
  1. presença de ao menos uma palavra-chave clínica (etapa (e));
  2. tamanho mínimo do bloco (evita enviar trechos sem conteúdo);
  3. não reenvio de blocos com texto idêntico ao de um bloco já enviado.

Para preservar contexto, a política fornece os blocos imediatamente anteriores
(janela configurável) para acompanhar o bloco enviado.
"""

from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass

from ..models import TextBlock
from .keywords import normalize_for_matching

SKIP_NO_KEYWORD = "sem_palavra_chave"
SKIP_TOO_SHORT = "bloco_curto"
SKIP_DUPLICATE = "bloco_duplicado"


@dataclass
class SelectionConfig:
    require_keyword: bool = True
    min_chars: int = 20
    context_blocks: int = 1  # blocos anteriores enviados como contexto


@dataclass(frozen=True)
class SelectionResult:
    selected: bool
    reason: str | None
    context: tuple[TextBlock, ...] = ()


class SelectionPolicy:
    def __init__(self, config: SelectionConfig | None = None):
        self.config = config or SelectionConfig()
        self._history: deque[TextBlock] = deque(maxlen=max(self.config.context_blocks, 0))
        self._sent_hashes: set[str] = set()

    def evaluate(self, block: TextBlock) -> SelectionResult:
        context = tuple(self._history)
        result = self._decide(block, context)
        if self.config.context_blocks > 0:
            self._history.append(block)
        return result

    def _decide(self, block: TextBlock, context: tuple[TextBlock, ...]) -> SelectionResult:
        if self.config.require_keyword and not block.has_keywords:
            return SelectionResult(False, SKIP_NO_KEYWORD)
        if len(block.plain_text) < self.config.min_chars:
            return SelectionResult(False, SKIP_TOO_SHORT)
        digest = hashlib.sha256(
            " ".join(normalize_for_matching(block.plain_text).split()).encode("utf-8")
        ).hexdigest()
        if digest in self._sent_hashes:
            return SelectionResult(False, SKIP_DUPLICATE)
        self._sent_hashes.add(digest)
        return SelectionResult(True, None, context)
