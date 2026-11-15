"""Transcrição local de fala com faster-whisper (RF03; CSU03).

faster-whisper é a tecnologia de STT definida na stack do Projeto de Pesquisa
(execução local com CTranslate2 e quantização). O modelo é carregado uma vez
e reutilizado para todos os fragmentos da consulta.

O tamanho do modelo não está fixado na stack; o padrão ``small`` com
``int8`` em CPU é um ponto de partida a ser avaliado nos testes de 12/26.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from ..audio.base import AudioChunk


class TranscriptionError(RuntimeError):
    """Falha do componente de transcrição (CSU03 E1)."""


@dataclass(frozen=True)
class RecognizedWord:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class RecognizedSegment:
    """Saída do STT, antes da atribuição de falantes. Tempos absolutos (s)."""

    start: float
    end: float
    text: str
    confidence: float | None = None
    uncertain: bool = False
    words: tuple[RecognizedWord, ...] = field(default_factory=tuple)


@runtime_checkable
class SpeechRecognizer(Protocol):
    def transcribe(self, chunk: AudioChunk) -> list[RecognizedSegment]:
        ...


@dataclass
class WhisperConfig:
    model: str = "small"
    device: str = "cpu"
    compute_type: str = "int8"
    language: str = "pt"
    beam_size: int = 5
    vad_filter: bool = True  # descarta trechos sem fala (CSU03 A1)
    word_timestamps: bool = True  # necessário para separar falantes por palavra
    cpu_threads: int = 0
    # Trecho marcado como incerto se a log-probabilidade média for menor que
    # este valor ou se a probabilidade de "não fala" for alta.
    uncertain_logprob: float = -1.0
    uncertain_no_speech: float = 0.6
    download_root: str | None = None


class FasterWhisperTranscriber:
    def __init__(self, config: WhisperConfig | None = None):
        self.config = config or WhisperConfig()
        # Evita avisos do huggingface_hub sobre links simbólicos no Windows.
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        try:
            from faster_whisper import WhisperModel  # noqa: PLC0415
        except ImportError as exc:
            raise TranscriptionError(
                "faster-whisper não instalado. Instale as dependências de STT: pip install -e .[stt]"
            ) from exc
        cfg = self.config
        try:
            self._model = WhisperModel(
                cfg.model,
                device=cfg.device,
                compute_type=cfg.compute_type,
                cpu_threads=cfg.cpu_threads,
                download_root=cfg.download_root,
            )
        except Exception as exc:
            raise TranscriptionError(f"Falha ao carregar o modelo '{cfg.model}': {exc}") from exc

    def transcribe(self, chunk: AudioChunk) -> list[RecognizedSegment]:
        cfg = self.config
        try:
            segments, _info = self._model.transcribe(
                chunk.samples,
                language=cfg.language,
                beam_size=cfg.beam_size,
                vad_filter=cfg.vad_filter,
                word_timestamps=cfg.word_timestamps,
                condition_on_previous_text=False,
            )
            raw = list(segments)  # a transcrição é preguiçosa: força a execução aqui
        except Exception as exc:
            raise TranscriptionError(f"Falha na transcrição do fragmento: {exc}") from exc
        return [self._convert(seg, chunk.start) for seg in raw if seg.text.strip()]

    def _convert(self, seg, offset: float) -> RecognizedSegment:
        cfg = self.config
        words = tuple(
            RecognizedWord(offset + w.start, offset + w.end, w.word.strip())
            for w in (seg.words or ())
            if w.word.strip()
        )
        return RecognizedSegment(
            start=offset + seg.start,
            end=offset + seg.end,
            text=seg.text.strip(),
            confidence=round(math.exp(seg.avg_logprob), 3),
            uncertain=seg.avg_logprob < cfg.uncertain_logprob
            or seg.no_speech_prob > cfg.uncertain_no_speech,
            words=words,
        )
