"""Recuperador lexical (BM25) sobre o acervo de diretrizes limpas (cronograma 03/27 e 04/27).

Lê os trechos gerados por ``scripts/preparar_fontes_rag.py`` (um JSONL por
documento, com metadados de fonte) e implementa o contrato ``Retriever``.

É uma base de referência, com dependências apenas da biblioteca padrão, que
funciona sem baixar modelos. Serve de linha de base para comparar com a busca
vetorial (BGE-M3 + Qdrant, tarefas #23, #24 e #33) e de alternativa quando o
índice vetorial não estiver disponível. Como ambos seguem ``Retriever``, a
troca não altera o restante do pipeline.

Regras do projeto aplicadas aqui:
  * RN08: toda evidência identifica a fonte (instituição, documento, ano, DOI)
    e o local (seção e páginas);
  * RN13/RN14: trechos marcados com posologia (``tem_posologia``) não são
    recuperados por padrão, porque o sistema não apresenta doses nem prescrição.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from ..models import Evidence, TextBlock
from ..processing.keywords import normalize_for_matching

_TOKEN = re.compile(r"[a-z0-9]{3,}")
_MARKDOWN = re.compile(r"[*_#`]+|^\s*>\s?", re.MULTILINE)
# Restos de cabeçalho corrido ("Autor et al. Diretriz...") e comentários HTML
# que a conversão deixou dentro de alguns trechos.
_RUNNING_HEADER = re.compile(r"^.*\bet al\.\s+(Diretriz|Arq Bras).*$", re.MULTILINE)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_TAG = re.compile(r"</?(br|sup|sub|b|i)\s*/?>", re.IGNORECASE)

# Palavras funcionais do português que não ajudam a distinguir trechos.
_STOPWORDS = frozenset(
    """
    para com por uma uns umas dos das nos nas aos como mais mas que quando onde
    sua seu suas seus este esta estes estas esse essa esses essas isso isto
    pelo pela pelos pelas entre sobre sem ate apos ser sao foi eram esta estao
    tem tinha ter vai vou voce nao sim muito muita tambem ainda depois antes
    porque pois entao assim aqui ali la ele ela eles elas meu minha meus minhas
    """.split()
)

MIN_CHUNK_CHARS = 200  # descarta rodapés e cabeçalhos soltos
CONTENT_LIMIT = 700  # tamanho máximo do texto exibido como evidência


@dataclass(frozen=True)
class KnowledgeChunk:
    """Trecho de uma fonte oficial, com os metadados exigidos pela RN08."""

    id: str
    text: str
    document: str
    institution: str
    year: int | None
    doi: str
    url: str
    section: str
    first_page: int | None
    last_page: int | None
    has_dosage: bool

    @classmethod
    def from_record(cls, record: dict) -> "KnowledgeChunk":
        return cls(
            id=str(record["id"]),
            text=str(record["texto"]),
            document=str(record.get("documento", "")),
            institution=str(record.get("instituicao", "")),
            year=record.get("ano"),
            doi=str(record.get("doi", "")),
            url=str(record.get("url", "")),
            section=str(record.get("secao", "")),
            first_page=record.get("pagina_inicial"),
            last_page=record.get("pagina_final"),
            has_dosage=bool(record.get("tem_posologia", False)),
        )

    @property
    def source(self) -> str:
        parts = [self.institution, f"{self.document}" + (f" ({self.year})" if self.year else "")]
        if self.doi:
            parts.append(f"DOI {self.doi}")
        return ". ".join(p for p in parts if p)

    @property
    def reference(self) -> str:
        if self.first_page is None:
            return self.section
        pages = (
            f"p. {self.first_page}"
            if self.last_page in (None, self.first_page)
            else f"p. {self.first_page}–{self.last_page}"
        )
        return f"{self.section}, {pages}" if self.section else pages


def load_chunks(directory: str | Path) -> list[KnowledgeChunk]:
    """Carrega todos os ``*.jsonl`` de uma pasta de trechos limpos."""
    folder = Path(directory)
    files = sorted(folder.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"Nenhum arquivo .jsonl de trechos em {folder}")
    chunks: list[KnowledgeChunk] = []
    for path in files:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                chunks.append(KnowledgeChunk.from_record(json.loads(line)))
            except (ValueError, KeyError) as exc:
                raise ValueError(f"{path.name}, linha {number}: registro inválido ({exc})") from exc
    return chunks


def tokenize(text: str) -> list[str]:
    """Minúsculas, sem acentos, sem palavras funcionais e com plural simplificado."""
    tokens = []
    for token in _TOKEN.findall(normalize_for_matching(text)):
        if token in _STOPWORDS:
            continue
        if len(token) > 5 and token.endswith(("oes", "aes")):
            token = token[:-3] + "ao"
        elif len(token) > 4 and token.endswith("s"):
            token = token[:-1]
        tokens.append(token)
    return tokens


class LexicalRetriever:
    """BM25 com índice invertido em memória.

    ``max_per_document`` evita que um só documento domine o resultado, já que as
    diretrizes de hipertensão, dislipidemias e síndrome coronariana crônica se
    sobrepõem em parte. ``min_matches`` exige termos distintos em comum, para
    não devolver trechos que só compartilham uma palavra genérica.
    """

    def __init__(
        self,
        chunks: Iterable[KnowledgeChunk],
        *,
        include_dosage: bool = False,
        max_per_document: int = 2,
        min_matches: int = 2,
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.include_dosage = include_dosage
        self.max_per_document = max_per_document
        self.min_matches = min_matches
        self.k1, self.b = k1, b

        self._chunks: list[KnowledgeChunk] = []
        self._lengths: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.excluded_dosage = 0
        self.excluded_short = 0

        for chunk in chunks:
            if chunk.has_dosage and not include_dosage:
                self.excluded_dosage += 1
                continue
            clean = _clean(chunk.text)
            if len(clean) < MIN_CHUNK_CHARS:
                self.excluded_short += 1
                continue
            tokens = tokenize(f"{_leaf_section(chunk.section)} {clean}")
            position = len(self._chunks)
            self._chunks.append(chunk)
            self._lengths.append(len(tokens))
            for term, freq in Counter(tokens).items():
                self._postings[term].append((position, freq))

        if not self._chunks:
            raise ValueError("Nenhum trecho utilizável na base de conhecimento.")
        self._avg_length = sum(self._lengths) / len(self._lengths)

    @classmethod
    def from_directory(cls, directory: str | Path, **options) -> "LexicalRetriever":
        return cls(load_chunks(directory), **options)

    def __len__(self) -> int:
        return len(self._chunks)

    # ------------------------------------------------------------------
    def retrieve(self, block: TextBlock, *, limit: int = 3) -> list[Evidence]:
        return self.search(_query_for(block), limit=limit)

    def search(self, query: str, *, limit: int = 3) -> list[Evidence]:
        terms = Counter(tokenize(query))
        if not terms or limit <= 0:
            return []

        n_docs = len(self._chunks)
        scores: dict[int, float] = defaultdict(float)
        matched: dict[int, set[str]] = defaultdict(set)
        for term, query_freq in terms.items():
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = math.log(1 + (n_docs - len(postings) + 0.5) / (len(postings) + 0.5))
            for position, freq in postings:
                norm = 1 - self.b + self.b * self._lengths[position] / self._avg_length
                scores[position] += idf * freq * (self.k1 + 1) / (freq + self.k1 * norm) * (
                    1 + math.log(query_freq)
                )
                matched[position].add(term)

        ranked = sorted(
            (p for p in scores if len(matched[p]) >= self.min_matches),
            key=lambda p: scores[p],
            reverse=True,
        )

        per_document: Counter[str] = Counter()
        results: list[Evidence] = []
        for position in ranked:
            chunk = self._chunks[position]
            if per_document[chunk.document] >= self.max_per_document:
                continue
            per_document[chunk.document] += 1
            results.append(
                Evidence(
                    id=chunk.id,
                    content=_excerpt(chunk.text),
                    source=chunk.source,
                    reference=chunk.reference,
                    score=round(scores[position], 3),
                )
            )
            if len(results) >= limit:
                break
        return results


def _query_for(block: TextBlock) -> str:
    """Texto do bloco, com as palavras-chave encontradas em dobro (maior peso)."""
    terms = [t for found in block.keywords.values() for t in found]
    return " ".join([block.plain_text, *terms, *terms])


def _clean(text: str) -> str:
    text = _HTML_COMMENT.sub(" ", text)
    text = _RUNNING_HEADER.sub(" ", text)
    text = _HTML_TAG.sub(" ", text)
    return " ".join(_MARKDOWN.sub(" ", text).split())


def _leaf_section(section: str) -> str:
    """Só os dois últimos níveis do título, para o caminho longo não pesar demais."""
    return " ".join(section.split(" > ")[-2:])


def _excerpt(text: str, limit: int = CONTENT_LIMIT) -> str:
    clean = _clean(text)
    if len(clean) <= limit:
        return clean
    cut = clean[:limit]
    end = max(cut.rfind(". "), cut.rfind("; "))
    return (cut[: end + 1] if end > limit // 2 else cut.rstrip()) + " […]"
