"""Transcrição de fala (etapa (b); cronograma 11/26).

Os módulos ``stt``, ``speakers`` e ``streaming`` importam faster-whisper,
pyannote.audio e numpy apenas quando usados, para que o restante do sistema
funcione sem essas dependências.
"""

from .base import TranscriptSource
from .simulated import SimulatedTranscriptSource, TranscriptFormatError

__all__ = ["TranscriptSource", "SimulatedTranscriptSource", "TranscriptFormatError"]
