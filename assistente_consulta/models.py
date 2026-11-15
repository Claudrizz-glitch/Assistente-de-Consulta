"""Estruturas de dados compartilhadas entre os módulos do pipeline.

As estruturas refletem as etapas descritas em "Materiais e Métodos" do
Projeto de Pesquisa: segmentos transcritos (STT) -> blocos de texto
contextualizados -> decisão de relevância -> insights clínicos.

Todas as classes são serializáveis via ``to_dict`` para permitir o registro
(rastreabilidade) de cada decisão tomada pelo sistema.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


UNKNOWN_SPEAKER = "DESCONHECIDO"


@dataclass(frozen=True)
class TranscriptSegment:
    """Trecho de fala atribuído a um interlocutor, com marcação temporal (s).

    ``confidence`` (0–1) vem do STT, quando disponível; ``uncertain`` marca
    trechos de baixa confiança, que são mantidos e sinalizados (CSU03 A2).
    Quando o falante não é distinguível, usa-se ``UNKNOWN_SPEAKER`` (CSU03 A3).
    """

    speaker: str
    start: float
    end: float
    text: str
    confidence: float | None = None
    uncertain: bool = False

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(
                f"Segmento inválido: fim ({self.end}) anterior ao início ({self.start})."
            )

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TextBlock:
    """Bloco de texto contextualizado, formado a partir de segmentos limpos."""

    index: int
    segments: list[TranscriptSegment]
    closed_by: str = ""
    keywords: dict[str, list[str]] = field(default_factory=dict)

    @property
    def start(self) -> float:
        return self.segments[0].start if self.segments else 0.0

    @property
    def end(self) -> float:
        return self.segments[-1].end if self.segments else 0.0

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def text(self) -> str:
        """Texto do bloco com identificação do interlocutor em cada linha."""
        return "\n".join(
            f"{s.speaker}: {s.text}" + (" [transcrição incerta]" if s.uncertain else "")
            for s in self.segments
        )

    @property
    def plain_text(self) -> str:
        return " ".join(s.text for s in self.segments)

    @property
    def has_keywords(self) -> bool:
        return any(self.keywords.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "start": self.start,
            "end": self.end,
            "closed_by": self.closed_by,
            "keywords": self.keywords,
            "segments": [s.to_dict() for s in self.segments],
        }


@dataclass(frozen=True)
class RelevanceDecision:
    """Resultado do modelo de linguagem de decisão de relevância clínica."""

    relevant: bool
    reason: str
    needs_evidence: bool = False
    model: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Evidence:
    """Evidência recuperada de uma base de conhecimento, com fonte rastreável."""

    id: str
    content: str
    source: str
    reference: str = ""
    score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InsightKind(str, Enum):
    """Origem da informação apresentada ao profissional.

    A distinção é obrigatória para não confundir o que foi relatado na
    consulta, o que foi recuperado de fontes e o que foi inferido pela IA.
    """

    REPORTED = "relato"  # informação dita na consulta
    EVIDENCE = "evidencia"  # trecho recuperado de fonte identificada
    INFERENCE = "inferencia"  # hipótese/observação produzida pela IA


@dataclass(frozen=True)
class InsightItem:
    kind: InsightKind
    content: str
    references: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "content": self.content,
            "references": list(self.references),
        }


@dataclass
class Insight:
    """Conjunto de informações de apoio geradas para um bloco relevante."""

    block_index: int
    items: list[InsightItem] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    uncertainties: list[str] = field(default_factory=list)
    insufficient_evidence: bool = True
    blocked_items: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    disclaimer: str = ""
    model: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_index": self.block_index,
            "items": [i.to_dict() for i in self.items],
            "evidence": [e.to_dict() for e in self.evidence],
            "uncertainties": self.uncertainties,
            "insufficient_evidence": self.insufficient_evidence,
            "blocked_items": self.blocked_items,
            "warnings": self.warnings,
            "disclaimer": self.disclaimer,
            "model": self.model,
            "error": self.error,
        }
