"""Configuração do assistente, com valores padrão e sobrescrita por ambiente.

Variáveis de ambiente:
  ASSISTENTE_OLLAMA_URL          URL do servidor Ollama local
  ASSISTENTE_MODELO_RELEVANCIA   modelo de decisão de relevância
  ASSISTENTE_MODELO_INSIGHTS     modelo de geração de insights
  ASSISTENTE_PALAVRAS_CHAVE      caminho de um léxico JSON alternativo

Os modelos padrão usam ``llama3`` (família Llama, infraestrutura inicial já
instalada). A escolha definitiva — em especial do modelo especializado em
domínio médico para insights — permanece pendente.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from .llm import DEFAULT_OLLAMA_URL
from .processing import CleaningConfig, SegmentationConfig, SelectionConfig

DEFAULT_MODEL = "llama3"


@dataclass
class Settings:
    ollama_url: str = DEFAULT_OLLAMA_URL
    relevance_model: str = DEFAULT_MODEL
    insight_model: str = DEFAULT_MODEL
    keywords_path: str | None = None
    llm_timeout: float = 120.0
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ
        return cls(
            ollama_url=env.get("ASSISTENTE_OLLAMA_URL", DEFAULT_OLLAMA_URL),
            relevance_model=env.get("ASSISTENTE_MODELO_RELEVANCIA", DEFAULT_MODEL),
            insight_model=env.get("ASSISTENTE_MODELO_INSIGHTS", DEFAULT_MODEL),
            keywords_path=env.get("ASSISTENTE_PALAVRAS_CHAVE") or None,
        )
