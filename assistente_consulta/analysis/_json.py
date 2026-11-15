"""Extração tolerante de objetos JSON a partir de respostas de LLM."""

from __future__ import annotations

import json
import re
from typing import Any


class ResponseFormatError(ValueError):
    pass


def parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ResponseFormatError("Resposta do modelo não contém JSON.")
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ResponseFormatError(f"JSON inválido na resposta do modelo: {exc}") from exc
    if not isinstance(data, dict):
        raise ResponseFormatError("Resposta do modelo não é um objeto JSON.")
    return data


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "sim", "yes", "1", "verdadeiro"}
    return bool(value)
