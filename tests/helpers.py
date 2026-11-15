"""Utilitários de teste. Todos os dados são fictícios."""

from __future__ import annotations

import json

from assistente_consulta.llm import LLMError
from assistente_consulta.models import TextBlock, TranscriptSegment


class FakeLLM:
    """LLM determinístico para testes: devolve respostas pré-definidas em ordem."""

    def __init__(self, *responses, model: str = "fake"):
        self.model = model
        self.responses = list(responses)
        self.calls: list[dict] = []

    def generate(self, prompt: str, *, system: str = "", json_output: bool = False) -> str:
        self.calls.append({"prompt": prompt, "system": system, "json_output": json_output})
        if not self.responses:
            raise LLMError("sem respostas configuradas")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response if isinstance(response, str) else json.dumps(response, ensure_ascii=False)


def seg(speaker: str, start: float, end: float, text: str) -> TranscriptSegment:
    return TranscriptSegment(speaker, start, end, text)


def block(*texts: str, index: int = 0, keywords: dict | None = None) -> TextBlock:
    segments = [seg("PACIENTE", i * 2.0, i * 2.0 + 1.5, t) for i, t in enumerate(texts)]
    return TextBlock(index=index, segments=segments, keywords=keywords or {})
