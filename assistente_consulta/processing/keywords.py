"""Detecção de palavras-chave clínicas (etapa (d)/(e); cronograma 02/27).

O léxico é externo ao código (arquivo JSON) para que possa ser revisado e
ampliado sem alterações no software. O léxico padrão distribuído com o projeto
é PRELIMINAR e não passou por validação clínica.
"""

from __future__ import annotations

import json
import re
import unicodedata
from importlib import resources
from pathlib import Path


def normalize_for_matching(text: str) -> str:
    """Minúsculas e sem acentos, para comparação tolerante a variações."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


class KeywordDetector:
    def __init__(self, lexicon: dict[str, list[str]]):
        if not lexicon:
            raise ValueError("Léxico de palavras-chave vazio.")
        self._patterns: dict[str, list[tuple[str, re.Pattern[str]]]] = {}
        for category, terms in lexicon.items():
            compiled = []
            for term in terms:
                norm = normalize_for_matching(term.strip())
                if not norm:
                    continue
                # Fronteira de palavra; espaços internos aceitam múltiplos espaços.
                body = r"\s+".join(re.escape(part) for part in norm.split())
                compiled.append((term, re.compile(rf"(?<!\w){body}(?!\w)")))
            self._patterns[category] = compiled

    @classmethod
    def from_file(cls, path: str | Path) -> "KeywordDetector":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(_extract_categories(data))

    @classmethod
    def default(cls) -> "KeywordDetector":
        text = (
            resources.files("assistente_consulta.data")
            .joinpath("palavras_chave.json")
            .read_text(encoding="utf-8")
        )
        return cls(_extract_categories(json.loads(text)))

    def detect(self, text: str) -> dict[str, list[str]]:
        """Retorna {categoria: [termos encontrados]} apenas para categorias com ocorrência."""
        norm = normalize_for_matching(text)
        found: dict[str, list[str]] = {}
        for category, patterns in self._patterns.items():
            hits = [term for term, pattern in patterns if pattern.search(norm)]
            if hits:
                found[category] = hits
        return found


def _extract_categories(data: dict) -> dict[str, list[str]]:
    categories = data.get("categorias", data)
    if not isinstance(categories, dict):
        raise ValueError("Léxico deve ser um objeto {categoria: [termos]}.")
    return {k: list(v) for k, v in categories.items() if isinstance(v, list)}
