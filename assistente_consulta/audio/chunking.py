"""Divisão do fluxo de áudio em fragmentos para transcrição incremental.

Cortar o áudio em janelas fixas partiria palavras ao meio. O ``SilenceChunker``
acumula o áudio e, depois de uma duração mínima, corta no primeiro trecho de
silêncio (energia RMS abaixo do limiar); se não houver silêncio, corta na
duração máxima. Também sinaliza qualidade degradada por saturação
(CSU02 A1). Implementação determinística, apenas com numpy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import SAMPLE_RATE, AudioChunk


@dataclass
class ChunkingConfig:
    min_seconds: float = 5.0  # duração mínima antes de procurar silêncio
    max_seconds: float = 20.0  # corte forçado
    silence_seconds: float = 0.5  # janela de silêncio que permite o corte
    silence_rms: float = 0.01  # limiar de energia (escala float32 [-1, 1])
    clipping_ratio: float = 0.01  # fração de amostras saturadas que gera aviso

    def __post_init__(self) -> None:
        if not 0 < self.silence_seconds < self.min_seconds <= self.max_seconds:
            raise ValueError("Esperado 0 < silence_seconds < min_seconds <= max_seconds.")


class SilenceChunker:
    def __init__(self, config: ChunkingConfig | None = None):
        self.config = config or ChunkingConfig()
        self._buffer = np.zeros(0, dtype=np.float32)
        self._buffer_start = 0.0  # posição (s) da primeira amostra do buffer

    def feed(self, samples: np.ndarray) -> list[AudioChunk]:
        """Acrescenta amostras; retorna os fragmentos que puderam ser fechados."""
        self._buffer = np.concatenate([self._buffer, np.asarray(samples, dtype=np.float32)])
        chunks = []
        while (cut := self._find_cut()) is not None:
            chunks.append(self._emit(cut))
        return chunks

    def flush(self) -> list[AudioChunk]:
        if len(self._buffer) == 0:
            return []
        return [self._emit(len(self._buffer))]

    def _find_cut(self) -> int | None:
        cfg = self.config
        n_min = int(cfg.min_seconds * SAMPLE_RATE)
        n_max = int(cfg.max_seconds * SAMPLE_RATE)
        win = int(cfg.silence_seconds * SAMPLE_RATE)
        if len(self._buffer) < n_min:
            return None
        # Procura, a partir da duração mínima, uma janela silenciosa; o corte
        # fica no meio dela, portanto nunca antes da duração mínima.
        search = self._buffer[n_min : min(len(self._buffer), n_max)]
        hop = win // 2
        for pos in range(0, len(search) - win + 1, hop):
            frame = search[pos : pos + win]
            if float(np.sqrt(np.mean(frame**2))) < cfg.silence_rms:
                return n_min + pos + win // 2
        if len(self._buffer) >= n_max:
            return n_max
        return None

    def _emit(self, n: int) -> AudioChunk:
        samples, self._buffer = self._buffer[:n], self._buffer[n:]
        chunk = AudioChunk(samples=samples, start=self._buffer_start)
        self._buffer_start += n / SAMPLE_RATE
        if len(samples) and np.mean(np.abs(samples) >= 0.999) > self.config.clipping_ratio:
            chunk.warnings.append("Possível saturação do áudio (qualidade degradada).")
        return chunk
