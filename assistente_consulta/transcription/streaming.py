"""Transcrição contínua: captura -> STT -> falantes (CSU02 + CSU03).

``StreamingTranscriptSource`` implementa o contrato ``TranscriptSource`` e
pode ser consumido diretamente por ``ConsultationPipeline.stream``, que já
processa os segmentos de forma incremental.

Tratamento de falhas, conforme os casos de uso:
  * falha do STT em um fragmento -> lacuna registrada, captura continua (CSU03 E1);
  * falha da diarização -> texto mantido com falante desconhecido (CSU03 A3);
  * avisos de qualidade da captura são repassados ao registro (CSU02 A1);
  * atraso de processamento acima do tempo real é sinalizado (CSU03 E2).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Callable, Iterator

from ..audio.base import AudioChunk, AudioSource
from ..models import TranscriptSegment
from .speakers import DiarizationError, Diarizer, assign_speakers
from .stt import SpeechRecognizer, TranscriptionError


@dataclass(frozen=True)
class TranscriptionEvent:
    """Ocorrência registrada durante a transcrição (RNF21)."""

    kind: str  # "lacuna" | "falante_indefinido" | "qualidade" | "atraso"
    start: float
    end: float
    detail: str

    def to_dict(self) -> dict:
        return asdict(self)


class StreamingTranscriptSource:
    def __init__(
        self,
        audio: AudioSource,
        recognizer: SpeechRecognizer,
        diarizer: Diarizer | None = None,
        *,
        on_event: Callable[[TranscriptionEvent], None] | None = None,
        realtime_factor_warning: float = 1.5,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self.audio = audio
        self.recognizer = recognizer
        self.diarizer = diarizer
        self.on_event = on_event
        self.realtime_factor_warning = realtime_factor_warning
        self._clock = clock
        self.events: list[TranscriptionEvent] = []
        self.transcript: list[TranscriptSegment] = []  # transcrição acumulada

    def segments(self) -> Iterator[TranscriptSegment]:
        for chunk in self.audio.chunks():
            yield from self._process(chunk)

    def close(self) -> None:
        self.audio.close()

    def _process(self, chunk: AudioChunk) -> list[TranscriptSegment]:
        for warning in chunk.warnings:
            self._event("qualidade", chunk, warning)
        began = self._clock()
        try:
            recognized = self.recognizer.transcribe(chunk)
        except TranscriptionError as exc:
            self._event("lacuna", chunk, f"Trecho não transcrito: {exc}")
            return []
        turns = []
        if self.diarizer is not None and recognized:
            try:
                turns = self.diarizer.diarize(chunk)
            except DiarizationError as exc:
                self._event("falante_indefinido", chunk, str(exc))
        segments = assign_speakers(recognized, turns)
        elapsed = self._clock() - began
        if chunk.duration > 0 and elapsed > chunk.duration * self.realtime_factor_warning:
            self._event(
                "atraso",
                chunk,
                f"Processamento levou {elapsed:.1f}s para {chunk.duration:.1f}s de áudio.",
            )
        self.transcript.extend(segments)
        return segments

    def _event(self, kind: str, chunk: AudioChunk, detail: str) -> None:
        event = TranscriptionEvent(kind, round(chunk.start, 3), round(chunk.end, 3), detail)
        self.events.append(event)
        if self.on_event is not None:
            self.on_event(event)


def transcript_to_dict(segments: list[TranscriptSegment], description: str = "") -> dict:
    """Serializa no mesmo formato aceito por ``SimulatedTranscriptSource``."""
    return {
        "descricao": description,
        "segmentos": [
            {
                "interlocutor": s.speaker,
                "inicio": s.start,
                "fim": s.end,
                "texto": s.text,
                "confianca": s.confidence,
                "incerto": s.uncertain,
            }
            for s in segments
        ],
    }
