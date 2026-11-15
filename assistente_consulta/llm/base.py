"""Interface de modelo de linguagem, independente do provedor.

Permite substituir o backend (hoje Ollama local) sem alterar os módulos de
análise, conforme a diretriz de arquitetura modular.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


class LLMError(RuntimeError):
    """Falha ao obter resposta do modelo de linguagem."""


@runtime_checkable
class LLMClient(Protocol):
    model: str

    def generate(self, prompt: str, *, system: str = "", json_output: bool = False) -> str:
        """Retorna o texto gerado. Deve lançar ``LLMError`` em caso de falha."""
        ...
