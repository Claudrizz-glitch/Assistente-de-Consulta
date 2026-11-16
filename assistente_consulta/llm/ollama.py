"""Cliente para o Ollama local, via ``ollama-python`` (cliente oficial).

Stack definida no Projeto de Pesquisa: runtime Ollama, cliente
``ollama-python``. A saída em JSON estruturado (``format="json"``) e a
temperatura 0 (respostas mais reprodutíveis, RNF13) são mantidas. O
processamento permanece local (padrão ``http://localhost:11434``).

Erros do cliente (servidor inacessível, modelo inexistente, resposta
inválida) são convertidos em ``LLMError``, preservando o contrato de
``LLMClient`` usado pelos módulos de análise.
"""

from __future__ import annotations

from .base import LLMError

DEFAULT_OLLAMA_URL = "http://localhost:11434"


class OllamaClient:
    def __init__(
        self,
        model: str,
        base_url: str = DEFAULT_OLLAMA_URL,
        *,
        temperature: float = 0.0,
        timeout: float = 120.0,
    ):
        try:
            import ollama  # noqa: PLC0415
        except ImportError as exc:
            raise LLMError("ollama-python não instalado: pip install ollama") from exc
        self._ollama = ollama
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self._client = ollama.Client(host=self.base_url, timeout=timeout)

    def generate(self, prompt: str, *, system: str = "", json_output: bool = False) -> str:
        try:
            response = self._client.generate(
                model=self.model,
                prompt=prompt,
                system=system or None,
                format="json" if json_output else None,
                options={"temperature": self.temperature},
                stream=False,
            )
        except self._ollama.ResponseError as exc:
            raise LLMError(f"Ollama retornou HTTP {exc.status_code}: {exc.error}") from exc
        except ConnectionError as exc:
            raise LLMError(f"Não foi possível acessar o Ollama em {self.base_url}: {exc}") from exc
        except Exception as exc:  # timeouts e erros de transporte do httpx
            raise LLMError(f"Falha na chamada ao Ollama: {exc}") from exc
        return str(response.response or "")

    def is_available(self) -> bool:
        """Verifica se o servidor responde e se o modelo está instalado."""
        try:
            models = self._client.list().models
        except Exception:
            return False
        names = {m.model for m in models}
        return self.model in names or f"{self.model}:latest" in names
