"""Captura de áudio (etapa (a); cronograma 11/26).

``base`` não depende de bibliotecas externas; ``chunking`` requer numpy e
``pyav_source`` requer PyAV (extra ``stt``).
"""

from .base import SAMPLE_RATE, AudioCaptureError, AudioChunk, AudioSource

__all__ = ["SAMPLE_RATE", "AudioCaptureError", "AudioChunk", "AudioSource"]
