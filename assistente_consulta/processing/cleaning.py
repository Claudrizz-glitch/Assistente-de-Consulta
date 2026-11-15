"""Processamento determinístico do texto transcrito (etapa (c); cronograma 01/27).

Remove ruídos (hesitações), repetições imediatas e corrige fragmentação
inadequada, unindo trechos consecutivos do mesmo interlocutor separados por
pausas curtas. Nenhuma etapa aqui usa modelo de linguagem: o comportamento é
reprodutível e auditável.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, replace
from typing import Iterable

from ..models import TranscriptSegment

# Hesitações comuns em fala espontânea em português. Lista conservadora:
# inclui apenas interjeições sem conteúdo semântico clínico.
DEFAULT_FILLERS: tuple[str, ...] = (
    r"h+u+m+",
    r"h+m+",
    r"h+[ãa]+",
    r"a+h+n+",
    r"[ée]{2,}",
    r"[ãa]{3,}",
    r"u+h+",
)

_TERMINAL_PUNCTUATION = (".", "?", "!")


@dataclass
class CleaningConfig:
    fillers: tuple[str, ...] = DEFAULT_FILLERS
    # Pausa máxima (s) entre trechos do mesmo interlocutor para considerá-los
    # fragmentos de uma mesma fala.
    merge_gap: float = 1.0
    # Tamanho máximo (n-gramas) de repetições imediatas a remover.
    max_repeat_ngram: int = 3
    extra_fillers: tuple[str, ...] = field(default_factory=tuple)


class TextCleaner:
    def __init__(self, config: CleaningConfig | None = None):
        self.config = config or CleaningConfig()
        patterns = self.config.fillers + self.config.extra_fillers
        self._filler_re = re.compile(
            r"(?<!\w)(?:" + "|".join(patterns) + r")(?!\w)[,.]?\s*",
            re.IGNORECASE,
        )

    # --- texto ---------------------------------------------------------
    def clean_text(self, text: str) -> str:
        text = unicodedata.normalize("NFC", text)
        text = text.replace("…", "...")
        text = re.sub(r"\.{2,}", " ", text)  # reticências de hesitação
        text = self._filler_re.sub(" ", text)
        text = self._remove_repetitions(text)
        text = re.sub(r"\s+([,.;:?!])", r"\1", text)
        text = re.sub(r"([,;:])(?=[,.;:?!])", "", text)
        text = re.sub(r"\s+", " ", text).strip(" ,;")
        return text

    def _remove_repetitions(self, text: str) -> str:
        # Repetições imediatas de 1..n palavras ("dor dor de cabeça",
        # "eu tenho eu tenho febre"). Do maior n-grama para o menor.
        for n in range(self.config.max_repeat_ngram, 0, -1):
            words = r"\w+" + r"(?:\s+\w+)" * (n - 1)
            pattern = re.compile(rf"\b({words})(?:[\s,\-]+\1\b)+", re.IGNORECASE)
            text = pattern.sub(r"\1", text)
        return text

    # --- segmentos -----------------------------------------------------
    def clean_segments(self, segments: Iterable[TranscriptSegment]) -> list[TranscriptSegment]:
        cleaned: list[TranscriptSegment] = []
        for seg in segments:
            text = self.clean_text(seg.text)
            if not text:
                continue
            current = replace(seg, text=text)
            if cleaned and self._is_fragment_of(cleaned[-1], current):
                prev = cleaned.pop()
                current = TranscriptSegment(
                    prev.speaker,
                    prev.start,
                    current.end,
                    self._remove_repetitions(f"{prev.text} {current.text}"),
                    confidence=_min_confidence(prev.confidence, current.confidence),
                    uncertain=prev.uncertain or current.uncertain,
                )
            cleaned.append(current)
        return cleaned

    def _is_fragment_of(self, prev: TranscriptSegment, cur: TranscriptSegment) -> bool:
        return (
            prev.speaker == cur.speaker
            and (cur.start - prev.end) <= self.config.merge_gap
            and not prev.text.endswith(_TERMINAL_PUNCTUATION)
        )


def _min_confidence(a: float | None, b: float | None) -> float | None:
    values = [v for v in (a, b) if v is not None]
    return min(values) if values else None
