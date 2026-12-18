"""Interface de recuperação de evidências (RAG) — cronograma 04/27.

Este módulo fixa o contrato: toda evidência retornada deve identificar sua
fonte (``Evidence.source``) para garantir rastreabilidade. ``NullRetriever`` é
usado quando não há base. ``LexicalRetriever`` (BM25) busca no acervo de
diretrizes de cardiologia já limpo; a busca vetorial (BGE-M3 + Qdrant) entrará
como outra implementação do mesmo contrato.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..models import Evidence, TextBlock
from .lexical import KnowledgeChunk, LexicalRetriever, load_chunks


@runtime_checkable
class Retriever(Protocol):
    def retrieve(self, block: TextBlock, *, limit: int = 3) -> list[Evidence]:
        ...


class NullRetriever:
    """Recuperador vazio: indica explicitamente ausência de base de conhecimento."""

    def retrieve(self, block: TextBlock, *, limit: int = 3) -> list[Evidence]:
        return []


__all__ = ["KnowledgeChunk", "LexicalRetriever", "NullRetriever", "Retriever", "load_chunks"]
