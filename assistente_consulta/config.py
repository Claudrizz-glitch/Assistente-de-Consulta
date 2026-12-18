"""Configuração do assistente, com valores padrão e sobrescrita por ambiente.

Variáveis de ambiente:
  ASSISTENTE_OLLAMA_URL          URL do servidor Ollama local
  ASSISTENTE_MODELO_RELEVANCIA   modelo de decisão de relevância
  ASSISTENTE_MODELO_INSIGHTS     modelo de geração de insights
  ASSISTENTE_PALAVRAS_CHAVE      caminho de um léxico JSON alternativo
  ASSISTENTE_BASE_CONHECIMENTO   pasta com os trechos limpos das diretrizes (*.jsonl)
  ASSISTENTE_MODELO_STT          modelo faster-whisper (padrão: small)
  ASSISTENTE_STT_DISPOSITIVO     cpu | cuda (padrão: cpu)
  ASSISTENTE_STT_PRECISAO        compute_type do CTranslate2 (padrão: int8)
  ASSISTENTE_MODELO_DIARIZACAO   pipeline pyannote.audio
  HF_TOKEN                       token Hugging Face (download do modelo pyannote)

O modelo padrão é ``llama3.2:3b``, o "modelo Llama inicial" definido na stack
do Projeto de Pesquisa (português oficialmente suportado e menor custo
computacional). O modelo médico especializado não é obrigatório na V1.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from .llm import DEFAULT_OLLAMA_URL
from .processing import CleaningConfig, SegmentationConfig, SelectionConfig
from .transcription.speakers import DEFAULT_DIARIZATION_MODEL
from .transcription.stt import WhisperConfig

DEFAULT_MODEL = "llama3.2:3b"


@dataclass
class Settings:
    ollama_url: str = DEFAULT_OLLAMA_URL
    relevance_model: str = DEFAULT_MODEL
    insight_model: str = DEFAULT_MODEL
    keywords_path: str | None = None
    knowledge_base_path: str | None = None
    llm_timeout: float = 120.0
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    stt: WhisperConfig = field(default_factory=WhisperConfig)
    diarization_model: str = DEFAULT_DIARIZATION_MODEL
    hf_token: str | None = None
    # numpy só é necessário para captura de áudio; criado sob demanda.
    _chunking: object = field(default=None, repr=False)

    @property
    def chunking(self):
        if self._chunking is None:
            from .audio.chunking import ChunkingConfig  # noqa: PLC0415

            self._chunking = ChunkingConfig()
        return self._chunking

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ
        stt = WhisperConfig()
        stt.model = env.get("ASSISTENTE_MODELO_STT", stt.model)
        stt.device = env.get("ASSISTENTE_STT_DISPOSITIVO", stt.device)
        stt.compute_type = env.get("ASSISTENTE_STT_PRECISAO", stt.compute_type)
        return cls(
            ollama_url=env.get("ASSISTENTE_OLLAMA_URL", DEFAULT_OLLAMA_URL),
            relevance_model=env.get("ASSISTENTE_MODELO_RELEVANCIA", DEFAULT_MODEL),
            insight_model=env.get("ASSISTENTE_MODELO_INSIGHTS", DEFAULT_MODEL),
            keywords_path=env.get("ASSISTENTE_PALAVRAS_CHAVE") or None,
            knowledge_base_path=env.get("ASSISTENTE_BASE_CONHECIMENTO") or None,
            stt=stt,
            diarization_model=env.get("ASSISTENTE_MODELO_DIARIZACAO", DEFAULT_DIARIZATION_MODEL),
            hf_token=env.get("HF_TOKEN") or None,
        )
