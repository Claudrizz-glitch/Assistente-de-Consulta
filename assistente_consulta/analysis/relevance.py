"""Decisão de relevância clínica por modelo de linguagem (cronograma 03/27).

Recebe apenas blocos aprovados pela política de seleção determinística. O
modelo decide se o bloco tem valor informacional para gerar insight e se a
consulta a evidências (RAG) é necessária — tornando o uso de RAG contextual,
e não automático para todo bloco.

Em caso de falha (modelo indisponível, resposta inválida), a decisão é
conservadora: o bloco é considerado NÃO relevante e o erro fica registrado.
"""

from __future__ import annotations

from typing import Sequence

from ..llm import LLMClient, LLMError
from ..models import RelevanceDecision, TextBlock
from ._json import ResponseFormatError, as_bool, parse_json_object

SYSTEM_PROMPT = (
    "Você é um filtro de triagem de informações em um sistema de APOIO a "
    "consultas médicas. Sua única tarefa é decidir se um trecho transcrito de "
    "consulta contém informação clínica com potencial valor para apoiar o "
    "raciocínio do médico (sintomas, sinais, evolução, histórico, medicamentos "
    "em uso, alergias). Conversas sociais, administrativas ou repetições sem "
    "informação nova NÃO são relevantes. Você não faz diagnósticos nem "
    "recomendações. Responda SOMENTE com um objeto JSON."
)

PROMPT_TEMPLATE = """{context_section}Trecho a avaliar:
\"\"\"
{block}
\"\"\"

Palavras-chave detectadas: {keywords}

Responda em JSON com exatamente estes campos:
{{"relevante": true ou false,
  "motivo": "justificativa curta",
  "necessita_evidencias": true ou false}}

"necessita_evidencias" deve ser true apenas se consultar uma base de
conhecimento médica puder acrescentar informação útil a este trecho."""


class RelevanceClassifier:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def build_prompt(self, block: TextBlock, context: Sequence[TextBlock] = ()) -> str:
        context_section = ""
        if context:
            joined = "\n".join(b.text for b in context)
            context_section = (
                f"Contexto anterior da consulta (apenas referência):\n\"\"\"\n{joined}\n\"\"\"\n\n"
            )
        keywords = ", ".join(t for terms in block.keywords.values() for t in terms) or "nenhuma"
        return PROMPT_TEMPLATE.format(
            context_section=context_section, block=block.text, keywords=keywords
        )

    def classify(self, block: TextBlock, context: Sequence[TextBlock] = ()) -> RelevanceDecision:
        try:
            raw = self.llm.generate(
                self.build_prompt(block, context), system=SYSTEM_PROMPT, json_output=True
            )
            data = parse_json_object(raw)
        except (LLMError, ResponseFormatError) as exc:
            return RelevanceDecision(
                relevant=False,
                reason="Falha na avaliação de relevância; bloco não encaminhado.",
                model=self.llm.model,
                error=str(exc),
            )
        if "relevante" not in data:
            return RelevanceDecision(
                relevant=False,
                reason="Resposta do modelo sem o campo 'relevante'.",
                model=self.llm.model,
                error=f"Resposta: {data}",
            )
        return RelevanceDecision(
            relevant=as_bool(data["relevante"]),
            reason=str(data.get("motivo", "")).strip(),
            needs_evidence=as_bool(data.get("necessita_evidencias", False)),
            model=self.llm.model,
        )
