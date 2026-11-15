"""Interface de recuperação de evidências (RAG) — cronograma 04/27.

A base de conhecimento médica, o método de indexação e o banco vetorial ainda
NÃO foram definidos no Projeto de Pesquisa. Este módulo fixa apenas o contrato:
toda evidência retornada deve identificar sua fonte (``Evidence.source``) para
garantir rastreabilidade. ``NullRetriever`` é usado enquanto não houver base.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..models import Evidence, TextBlock


@runtime_checkable
class Retriever(Protocol):
    def retrieve(self, block: TextBlock, *, limit: int = 3) -> list[Evidence]:
        ...


class NullRetriever:
    """Recuperador vazio: indica explicitamente ausência de base de conhecimento."""

    def retrieve(self, block: TextBlock, *, limit: int = 3) -> list[Evidence]:
        return []


__all__ = ["NullRetriever", "Retriever"]
