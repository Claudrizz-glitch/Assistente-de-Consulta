"""Contratos do módulo de captura de áudio (RF01, RF02; CSU02).

O áudio circula pelo sistema como fragmentos sucessivos (``AudioChunk``) em
PCM float32, mono, 16 kHz — formato de entrada do faster-whisper e do
pyannote.audio. A captura nunca envia áudio para fora do ambiente local.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Protocol, runtime_checkable

SAMPLE_RATE = 16_000


@dataclass
class AudioChunk:
    """Fragmento de áudio com sua posição temporal na consulta (s)."""

    samples: "numpy.ndarray"  # noqa: F821 - float32 mono a SAMPLE_RATE
    start: float
    warnings: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return len(self.samples) / SAMPLE_RATE

    @property
    def end(self) -> float:
        return self.start + self.duration


class AudioCaptureError(RuntimeError):
    """Dispositivo ou arquivo de áudio indisponível (CSU02 E1)."""


@runtime_checkable
class AudioSource(Protocol):
    def chunks(self) -> Iterator[AudioChunk]:
        """Fragmentos em ordem temporal, até o fim do áudio ou ``close()``."""
        ...

    def close(self) -> None:
        ...
