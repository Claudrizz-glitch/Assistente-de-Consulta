"""Formação de blocos de texto contextualizados (etapa (d); cronograma 01/27).

Um bloco é encerrado pelos critérios definidos no Projeto de Pesquisa:
pausa, tamanho e tempo. A identificação de palavras-chave é anotada no bloco
e utilizada pela política de seleção (``selection.py``).

O ``BlockBuilder`` opera de forma incremental (``add``/``flush``) para ser
compatível com transcrição contínua.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ..models import TextBlock, TranscriptSegment
from .keywords import KeywordDetector

CLOSED_BY_PAUSE = "pausa"
CLOSED_BY_SIZE = "tamanho"
CLOSED_BY_TIME = "tempo"
CLOSED_BY_END = "fim_da_transcricao"


@dataclass
class SegmentationConfig:
    pause_threshold: float = 2.5  # s de silêncio que encerram um bloco
    max_chars: int = 600  # tamanho máximo do bloco (caracteres)
    max_duration: float = 60.0  # duração máxima do bloco (s)

    def __post_init__(self) -> None:
        if self.pause_threshold <= 0 or self.max_chars <= 0 or self.max_duration <= 0:
            raise ValueError("Parâmetros de segmentação devem ser positivos.")


class BlockBuilder:
    def __init__(
        self,
        config: SegmentationConfig | None = None,
        keyword_detector: KeywordDetector | None = None,
    ):
        self.config = config or SegmentationConfig()
        self.keyword_detector = keyword_detector
        self._current: list[TranscriptSegment] = []
        self._next_index = 0

    def add(self, segment: TranscriptSegment) -> list[TextBlock]:
        """Adiciona um segmento; retorna os blocos encerrados por ele (0 ou 1)."""
        closed: list[TextBlock] = []
        if self._current:
            reason = self._closing_reason(segment)
            if reason:
                closed.append(self._close(reason))
        self._current.append(segment)
        return closed

    def flush(self) -> list[TextBlock]:
        return [self._close(CLOSED_BY_END)] if self._current else []

    def build(self, segments: Iterable[TranscriptSegment]) -> list[TextBlock]:
        blocks: list[TextBlock] = []
        for seg in segments:
            blocks.extend(self.add(seg))
        blocks.extend(self.flush())
        return blocks

    def _closing_reason(self, incoming: TranscriptSegment) -> str | None:
        last = self._current[-1]
        if incoming.start - last.end >= self.config.pause_threshold:
            return CLOSED_BY_PAUSE
        size = sum(len(s.text) + 1 for s in self._current) + len(incoming.text)
        if size > self.config.max_chars:
            return CLOSED_BY_SIZE
        if incoming.end - self._current[0].start > self.config.max_duration:
            return CLOSED_BY_TIME
        return None

    def _close(self, reason: str) -> TextBlock:
        block = TextBlock(index=self._next_index, segments=self._current, closed_by=reason)
        if self.keyword_detector is not None:
            block.keywords = self.keyword_detector.detect(block.plain_text)
        self._next_index += 1
        self._current = []
        return block
