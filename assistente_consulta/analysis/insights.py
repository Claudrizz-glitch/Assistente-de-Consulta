"""Geração de insights clínicos contextualizados (cronograma 05/27).

O modelo "especializado em domínio médico" previsto no Projeto de Pesquisa
ainda não foi selecionado; o gerador recebe qualquer ``LLMClient``, e o modelo
é definido por configuração.

Garantias implementadas:
  * separação entre RELATO (dito na consulta), EVIDÊNCIA (recuperada de fonte
    identificada, nunca produzida pelo LLM) e INFERÊNCIA (hipótese da IA);
  * RAG contextual: evidências só são buscadas quando a decisão de relevância
    indicar necessidade;
  * referências de inferências a evidências são validadas (ids existentes);
  * comunicação de incertezas e de insuficiência de evidências;
  * salvaguardas determinísticas contra prescrição/dosagem/conduta/diagnóstico.
"""

from __future__ import annotations

from typing import Any, Sequence

from ..llm import LLMClient, LLMError
from ..models import Evidence, Insight, InsightItem, InsightKind, RelevanceDecision, TextBlock
from ..processing.keywords import normalize_for_matching
from ..retrieval import NullRetriever, Retriever
from ._json import ResponseFormatError, as_bool, parse_json_object
from .safety import DISCLAIMER, find_violations

SYSTEM_PROMPT = (
    "Você auxilia um médico durante uma consulta, como ferramenta de APOIO. "
    "Regras obrigatórias: (1) NÃO faça diagnóstico; apresente no máximo "
    "hipóteses a considerar, sempre como possibilidades. (2) NÃO prescreva "
    "medicamentos nem doses. (3) NÃO determine tratamentos, exames ou "
    "encaminhamentos. (4) Separe o que foi RELATADO na consulta do que é "
    "INFERÊNCIA sua. (5) Use apenas as evidências fornecidas, citando seus ids; "
    "não invente fontes. (6) Declare incertezas e limitações. Seja breve. "
    "Responda SOMENTE com um objeto JSON."
)

PROMPT_TEMPLATE = """{context_section}Trecho da consulta:
\"\"\"
{block}
\"\"\"

Evidências disponíveis:
{evidence}

Responda em JSON com exatamente estes campos:
{{"relatos": [{{"conteudo": "informação clínica relatada", "trecho": "citação literal do trecho"}}],
  "inferencias": [{{"conteudo": "observação ou hipótese a considerar", "referencias": ["ids de evidências usadas"]}}],
  "incertezas": ["limitações e informações ausentes"],
  "evidencias_insuficientes": true ou false}}

Relatos devem vir somente do "Trecho da consulta" (não do contexto anterior),
com citação literal. No máximo 3 relatos e 3 inferências."""


class InsightGenerator:
    def __init__(
        self,
        llm: LLMClient,
        retriever: Retriever | None = None,
        *,
        evidence_limit: int = 3,
        always_retrieve: bool = False,
    ):
        # always_retrieve ignora ``needs_evidence``: útil quando o modelo de
        # relevância não indica a necessidade de evidências (observado no 3B).
        self.always_retrieve = always_retrieve
        self.llm = llm
        self.retriever = retriever or NullRetriever()
        self.evidence_limit = evidence_limit

    def build_prompt(
        self, block: TextBlock, evidence: Sequence[Evidence], context: Sequence[TextBlock] = ()
    ) -> str:
        context_section = ""
        if context:
            joined = "\n".join(b.text for b in context)
            context_section = f"Contexto anterior:\n\"\"\"\n{joined}\n\"\"\"\n\n"
        if evidence:
            ev_text = "\n".join(f"[{e.id}] ({e.source}) {e.content}" for e in evidence)
        else:
            ev_text = "Nenhuma evidência recuperada. Não cite fontes."
        return PROMPT_TEMPLATE.format(
            context_section=context_section, block=block.text, evidence=ev_text
        )

    def generate(
        self,
        block: TextBlock,
        decision: RelevanceDecision,
        context: Sequence[TextBlock] = (),
    ) -> Insight:
        insight = Insight(block_index=block.index, disclaimer=DISCLAIMER, model=self.llm.model)

        if decision.needs_evidence or self.always_retrieve:
            try:
                insight.evidence = list(self.retriever.retrieve(block, limit=self.evidence_limit))
            except Exception as exc:  # falha na recuperação não deve derrubar a consulta
                insight.warnings.append(f"Falha na recuperação de evidências: {exc}")

        try:
            raw = self.llm.generate(
                self.build_prompt(block, insight.evidence, context),
                system=SYSTEM_PROMPT,
                json_output=True,
            )
            data = parse_json_object(raw)
        except (LLMError, ResponseFormatError) as exc:
            insight.error = str(exc)
            return insight

        self._fill(insight, block, data)
        return insight

    # ------------------------------------------------------------------
    def _fill(self, insight: Insight, block: TextBlock, data: dict[str, Any]) -> None:
        block_norm = " ".join(normalize_for_matching(block.plain_text).split())
        evidence_ids = {e.id for e in insight.evidence}

        # Um RELATO só é aceito se o trecho citado existir literalmente no bloco
        # analisado: garante rastreabilidade e evita atribuir ao paciente algo
        # que não foi dito (ou que foi dito em outro momento da consulta).
        for item in _as_list(data.get("relatos")):
            content, quote = _field(item, "conteudo"), _field(item, "trecho")
            if not content:
                continue
            # Modelos menores às vezes omitem "trecho" e põem a citação literal
            # no próprio conteúdo; ela é aceita só se estiver literalmente no bloco.
            quote_norm = _normalize_quote(quote)
            if not (quote_norm and quote_norm in block_norm):
                if _normalize_quote(content) in block_norm:
                    quote, quote_norm = content, _normalize_quote(content)
            if not quote_norm or quote_norm not in block_norm:
                insight.warnings.append(
                    f"Relato descartado por não ter trecho verificável no bloco: {content!r}"
                )
                continue
            self._add(insight, InsightItem(InsightKind.REPORTED, content, (f"trecho: {quote.strip()}",)))

        for item in _as_list(data.get("inferencias")):
            content = _field(item, "conteudo")
            if not content:
                continue
            refs = []
            for ref in _as_list(item.get("referencias") if isinstance(item, dict) else None):
                ref = str(ref).strip()
                if ref in evidence_ids:
                    refs.append(ref)
                elif ref:
                    insight.warnings.append(f"Referência inexistente descartada: {ref!r}")
            self._add(insight, InsightItem(InsightKind.INFERENCE, content, tuple(refs)))

        insight.uncertainties = [str(u).strip() for u in _as_list(data.get("incertezas")) if str(u).strip()]
        insight.insufficient_evidence = not insight.evidence or as_bool(
            data.get("evidencias_insuficientes", False)
        )
        if not insight.evidence:
            insight.uncertainties.append(
                "Nenhuma evidência de base de conhecimento foi utilizada; inferências "
                "baseiam-se apenas no modelo de linguagem."
            )

    def _add(self, insight: Insight, item: InsightItem) -> None:
        violations = find_violations(item.content)
        if violations:
            insight.blocked_items.append(f"[{', '.join(violations)}] {item.content}")
        else:
            insight.items.append(item)


def _normalize_quote(text: str) -> str:
    return " ".join(normalize_for_matching(text).split()).strip(" .,\"'?!")


def _as_list(value: Any) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _field(item: Any, key: str) -> str:
    if isinstance(item, dict):
        return str(item.get(key, "") or "").strip()
    if isinstance(item, str) and key == "conteudo":
        return item.strip()
    return ""
