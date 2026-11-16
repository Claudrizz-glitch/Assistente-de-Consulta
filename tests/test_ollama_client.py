"""Testa o cliente Ollama (ollama-python) contra um servidor HTTP local simulado."""
# Requer o pacote ``ollama`` (dependência do projeto).

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from assistente_consulta.llm import LLMError, OllamaClient


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, status, body):
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        # Mesmo formato do /api/tags do Ollama real (campos "name" e "model").
        self._send(200, {"models": [{"name": "llama3:latest", "model": "llama3:latest"}]})

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.last_payload = payload
        if payload["model"] == "inexistente":
            self._send(404, {"error": "model not found"})
        else:
            self._send(200, {"response": '{"ok": true}'})


class OllamaClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), _Handler)
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_generate_sends_expected_payload(self):
        client = OllamaClient("llama3", self.url)
        self.assertEqual(client.generate("p", system="s", json_output=True), '{"ok": true}')
        payload = self.server.last_payload
        self.assertEqual(payload["format"], "json")
        self.assertEqual(payload["system"], "s")
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["options"]["temperature"], 0.0)

    def test_http_error_raises_llm_error(self):
        with self.assertRaises(LLMError):
            OllamaClient("inexistente", self.url).generate("p")

    def test_unreachable_server_raises_llm_error(self):
        with self.assertRaises(LLMError):
            OllamaClient("llama3", "http://127.0.0.1:9", timeout=2).generate("p")

    def test_is_available(self):
        self.assertTrue(OllamaClient("llama3", self.url).is_available())
        self.assertFalse(OllamaClient("outro", self.url).is_available())


if __name__ == "__main__":
    unittest.main()
