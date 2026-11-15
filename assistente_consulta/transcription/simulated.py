"""Fonte de transcrição simulada, lida de arquivo JSON.

Permite exercitar o pipeline em "cenários simulados de consulta médica"
(Objetivos Específicos) enquanto o motor de STT local não é selecionado.

Formato esperado::

    {
      "descricao": "texto livre (opcional)",
      "segmentos": [
        {"interlocutor": "MEDICO", "inicio": 0.0, "fim": 2.5, "texto": "..."}
      ]
    }

Os dados de exemplo devem ser fictícios; nunca utilize dados reais de pacientes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

from ..models import TranscriptSegment


class TranscriptFormatError(ValueError):
    """Arquivo de transcrição simulada com estrutura inválida."""


class SimulatedTranscriptSource:
    def __init__(self, segments: list[TranscriptSegment]):
        self._segments = sorted(segments, key=lambda s: (s.start, s.end))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SimulatedTranscriptSource":
        raw = data.get("segmentos")
        if not isinstance(raw, list):
            raise TranscriptFormatError("Campo 'segmentos' ausente ou não é uma lista.")
        segments = []
        for pos, item in enumerate(raw):
            try:
                segments.append(
                    TranscriptSegment(
                        speaker=str(item["interlocutor"]),
                        start=float(item["inicio"]),
                        end=float(item["fim"]),
                        text=str(item["texto"]),
                        confidence=item.get("confianca"),
                        uncertain=bool(item.get("incerto", False)),
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise TranscriptFormatError(f"Segmento {pos} inválido: {exc}") from exc
        return cls(segments)

    @classmethod
    def from_file(cls, path: str | Path) -> "SimulatedTranscriptSource":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise TranscriptFormatError(f"JSON inválido em {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise TranscriptFormatError("O arquivo deve conter um objeto JSON.")
        return cls.from_dict(data)

    def segments(self) -> Iterator[TranscriptSegment]:
        yield from self._segments
