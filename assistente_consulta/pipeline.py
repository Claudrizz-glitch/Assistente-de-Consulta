"""Orquestração do pipeline descrito em "Materiais e Métodos".

    fonte de transcrição -> limpeza -> blocos (+palavras-chave)
        -> seleção determinística -> decisão de relevância (LLM)
        -> [RAG contextual] -> insight (LLM) -> salvaguardas

Cada bloco gera um ``BlockResult`` com o registro de todas as decisões,
garantindo rastreabilidade. Os componentes de LLM são opcionais: sem eles,
apenas as etapas determinísticas são executadas.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator

from .analysis import InsightGenerator, RelevanceClassifier
from .config import Settings
from .models import Insight, RelevanceDecision, TextBlock, TranscriptSegment
from .processing import BlockBuilder, KeywordDetector, SelectionPolicy, TextCleaner


@dataclass
class BlockResult:
    block: TextBlock
    selected: bool
    skip_reason: str | None = None
    decision: RelevanceDecision | None = None
    insight: Insight | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "block": self.block.to_dict(),
            "selected": self.selected,
            "skip_reason": self.skip_reason,
            "decision": self.decision.to_dict() if self.decision else None,
            "insight": self.insight.to_dict() if self.insight else None,
        }


@dataclass
class ConsultationPipeline:
    cleaner: TextCleaner
    block_builder: BlockBuilder
    selection: SelectionPolicy
    relevance: RelevanceClassifier | None = None
    insights: InsightGenerator | None = None
    _pending: list[TranscriptSegment] = field(default_factory=list, init=False, repr=False)

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        relevance: RelevanceClassifier | None = None,
        insights: InsightGenerator | None = None,
    ) -> "ConsultationPipeline":
        detector = (
            KeywordDetector.from_file(settings.keywords_path)
            if settings.keywords_path
            else KeywordDetector.default()
        )
        return cls(
            cleaner=TextCleaner(settings.cleaning),
            block_builder=BlockBuilder(settings.segmentation, detector),
            selection=SelectionPolicy(settings.selection),
            relevance=relevance,
            insights=insights,
        )

    def run(self, segments: Iterable[TranscriptSegment]) -> list[BlockResult]:
        """Processa uma transcrição completa (ex.: consulta simulada)."""
        cleaned = self.cleaner.clean_segments(segments)
        return [self.process_block(b) for b in self.block_builder.build(cleaned)]

    def stream(self, segments: Iterable[TranscriptSegment]) -> Iterator[BlockResult]:
        """Processa segmentos à medida que chegam (modo contínuo).

        A limpeza une fragmentos do mesmo interlocutor; por isso um segmento
        só é repassado ao construtor de blocos quando o seguinte confirma que
        ele não será mais unido.
        """
        for seg in segments:
            self._pending.append(seg)
            cleaned = self.cleaner.clean_segments(self._pending)
            if len(cleaned) > 1:
                for done in cleaned[:-1]:
                    for block in self.block_builder.add(done):
                        yield self.process_block(block)
                last = cleaned[-1]
                self._pending = [last]
            elif not cleaned:
                self._pending = []
        for done in self.cleaner.clean_segments(self._pending):
            for block in self.block_builder.add(done):
                yield self.process_block(block)
        self._pending = []
        for block in self.block_builder.flush():
            yield self.process_block(block)

    def process_block(self, block: TextBlock) -> BlockResult:
        sel = self.selection.evaluate(block)
        result = BlockResult(block=block, selected=sel.selected, skip_reason=sel.reason)
        if not sel.selected or self.relevance is None:
            return result
        result.decision = self.relevance.classify(block, sel.context)
        if result.decision.relevant and self.insights is not None:
            result.insight = self.insights.generate(block, result.decision, sel.context)
        return result
