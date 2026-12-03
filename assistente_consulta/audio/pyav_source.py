"""Fontes de áudio baseadas em PyAV (stack definida no Projeto de Pesquisa).

* ``FileAudioSource``: decodifica um arquivo (wav, mp3, m4a, ...) — usado em
  cenários simulados e testes de STT.
* ``MicrophoneSource``: captura contínua do dispositivo de entrada local
  (DirectShow no Windows, AVFoundation no macOS, PulseAudio no Linux).

Ambas reamostram para float32 mono 16 kHz e entregam fragmentos via
``SilenceChunker``. Erros de dispositivo viram ``AudioCaptureError``.
"""

from __future__ import annotations

import sys
import threading
from typing import Callable, Iterator

import numpy as np

from .base import SAMPLE_RATE, AudioCaptureError, AudioChunk
from .chunking import ChunkingConfig, SilenceChunker


def _import_av():
    try:
        import av  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depende do ambiente
        raise AudioCaptureError(
            "PyAV não instalado. Instale as dependências de STT: pip install -e .[stt]"
        ) from exc
    return av


def _decode(container, stop: threading.Event | None = None) -> Iterator[np.ndarray]:
    av = _import_av()
    stream = next((s for s in container.streams if s.type == "audio"), None)
    if stream is None:
        raise AudioCaptureError("Nenhuma trilha de áudio encontrada.")
    resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
    for frame in container.decode(stream):
        if stop is not None and stop.is_set():
            return
        for out in resampler.resample(frame):
            yield out.to_ndarray().reshape(-1).astype(np.float32, copy=False)
    for out in resampler.resample(None):  # esvazia o reamostrador
        yield out.to_ndarray().reshape(-1).astype(np.float32, copy=False)


class _ChunkedSource:
    def __init__(self, chunking: ChunkingConfig | None):
        self.chunking = chunking
        self._stop = threading.Event()
        # Observador opcional das amostras cruas (ex.: medidor de nível).
        self.on_samples: Callable[[np.ndarray], None] | None = None

    def _open(self):  # pragma: no cover - implementado nas subclasses
        raise NotImplementedError

    def chunks(self) -> Iterator[AudioChunk]:
        av = _import_av()
        chunker = SilenceChunker(self.chunking)
        try:
            container = self._open()
        except (av.error.FFmpegError, OSError) as exc:
            raise AudioCaptureError(f"Não foi possível abrir o áudio: {exc}") from exc
        try:
            try:
                for samples in _decode(container, self._stop):
                    if self.on_samples is not None:
                        self.on_samples(samples)
                    yield from chunker.feed(samples)
            except av.error.FFmpegError as exc:
                # Dispositivo desconectado durante a captura (CSU02 E1): entrega o
                # que já foi capturado e sinaliza a interrupção.
                for chunk in chunker.flush():
                    chunk.warnings.append(f"Captura interrompida: {exc}")
                    yield chunk
                raise AudioCaptureError(f"Captura de áudio interrompida: {exc}") from exc
            yield from chunker.flush()
        finally:
            container.close()

    def close(self) -> None:
        self._stop.set()


class FileAudioSource(_ChunkedSource):
    def __init__(self, path: str, chunking: ChunkingConfig | None = None):
        super().__init__(chunking)
        self.path = path

    def _open(self):
        return _import_av().open(self.path)


def _platform_input() -> tuple[str, str]:
    """Formato FFmpeg e prefixo do dispositivo para a plataforma atual."""
    if sys.platform.startswith("win"):
        return "dshow", "audio="
    if sys.platform == "darwin":
        return "avfoundation", ":"
    return "pulse", ""


class MicrophoneSource(_ChunkedSource):
    """Captura contínua do microfone local até ``close()`` ou interrupção."""

    def __init__(self, device: str | None = None, chunking: ChunkingConfig | None = None):
        super().__init__(chunking)
        if device is None:
            devices = list_input_devices()
            if not devices:
                raise AudioCaptureError("Nenhum dispositivo de entrada de áudio encontrado.")
            device = devices[0]
        self.device = device

    def _open(self):
        fmt, prefix = _platform_input()
        return _import_av().open(f"{prefix}{self.device}", format=fmt)


def list_input_devices() -> list[str]:
    """Lista dispositivos de entrada de áudio (implementado para DirectShow)."""
    av = _import_av()
    fmt, _ = _platform_input()
    if fmt == "pulse":
        return ["default"]
    if fmt != "dshow":
        return ["0"]
    import av.logging  # noqa: PLC0415

    previous = av.logging.get_level()
    av.logging.set_level(av.logging.INFO)
    try:
        with av.logging.Capture() as logs:
            try:
                av.open("dummy", format="dshow", options={"list_devices": "true"})
            except av.error.FFmpegError:
                pass
    finally:
        av.logging.set_level(previous)
    return parse_dshow_device_list("".join(entry[2] for entry in logs))


def parse_dshow_device_list(text: str) -> list[str]:
    """Extrai os nomes de dispositivos de áudio da listagem do DirectShow."""
    devices = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith('"') and line.endswith("(audio)"):
            devices.append(line[1 : line.index('"', 1)])
    return devices
