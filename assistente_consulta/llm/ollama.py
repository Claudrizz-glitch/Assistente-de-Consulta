"""Cliente para o Ollama local (infraestrutura inicial de LLM do projeto).

Usa a API HTTP do Ollama (``/api/generate``) apenas com a biblioteca padrão.
Em relação ao protótipo ``chamallm.py`` (que invocava ``ollama run`` via
subprocesso), a API HTTP permite: saída em JSON estruturado, temperatura
controlada (respostas mais reprodutíveis) e tratamento de erros explícito.
O processamento permanece local (padrão ``http://localhost:11434``).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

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
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout = timeout

    def generate(self, prompt: str, *, system: str = "", json_output: bool = False) -> str:
        payload: dict = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        if system:
            payload["system"] = system
        if json_output:
            payload["format"] = "json"
        request = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise LLMError(f"Ollama retornou HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LLMError(
                f"Não foi possível acessar o Ollama em {self.base_url}: {exc}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise LLMError(f"Resposta inválida do Ollama: {exc}") from exc
        if "error" in body:
            raise LLMError(f"Ollama: {body['error']}")
        return str(body.get("response", ""))

    def is_available(self) -> bool:
        """Verifica se o servidor responde e se o modelo está instalado."""
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=5) as resp:
                tags = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            return False
        names = {m.get("name", "") for m in tags.get("models", [])}
        return self.model in names or f"{self.model}:latest" in names
