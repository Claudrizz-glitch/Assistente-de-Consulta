"""Servidor web local para demonstrar o pipeline no navegador.

Uso::

    python -m assistente_consulta.web            # http://127.0.0.1:8765
    python -m assistente_consulta.web --porta 9000

O servidor roda **somente na máquina local** (127.0.0.1): o áudio enviado é
processado com faster-whisper e Ollama locais, sem serviços externos, e o
arquivo temporário é apagado ao final. Serve a pasta ``site/`` e expõe:

  GET  /api/estado      disponibilidade do Ollama, modelos e diarização
  GET  /api/dispositivos          microfones disponíveis
  POST /api/microfone/iniciar     grava do microfone e transcreve ao vivo
                                  (NDJSON: status, gravando, nivel, segmento)
  POST /api/microfone/parar       encerra a gravação; o restante é transcrito
  POST /api/processar   corpo = bytes do áudio; resposta em NDJSON (uma linha
                        JSON por evento: status, segmento, evento, bloco, fim)

É uma ferramenta de demonstração/desenvolvimento; a interface do profissional
de saúde está prevista para 06/27. Não use com dados reais de pacientes.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import queue
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .analysis import InsightGenerator, RelevanceClassifier
from .config import Settings
from .llm import OllamaClient
from .pipeline import ConsultationPipeline

SAMPLE_RATE = 16_000  # mesmo valor de audio.base (evita importar numpy aqui)
SITE_DIR = Path(__file__).resolve().parent.parent / "site"
MAX_UPLOAD = 200 * 1024 * 1024
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm", ".mp4", ".aac"}

_lock = threading.Lock()  # um processamento por vez (CPU/modelo compartilhados)
_recognizer = None
_mic = None  # fonte do microfone em gravação, se houver
MIC_MAX_SECONDS = 15 * 60  # limite de segurança para gravação esquecida aberta


class _BackgroundCapture:
    """Lê o áudio em outra thread, para a captura não esperar o STT."""

    def __init__(self, source):
        self.source = source

    def chunks(self):
        fila: queue.Queue = queue.Queue()

        def capturar():
            try:
                for chunk in self.source.chunks():
                    fila.put(chunk)
                fila.put(None)
            except Exception as exc:  # dispositivo indisponível/desconectado
                fila.put(exc)

        thread = threading.Thread(target=capturar, daemon=True)
        thread.start()
        try:
            while (item := fila.get()) is not None:
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            self.source.close()
            thread.join(timeout=5)

    def close(self):
        self.source.close()


def _get_recognizer(settings: Settings):
    global _recognizer
    if _recognizer is None:
        from .transcription.stt import FasterWhisperTranscriber  # noqa: PLC0415

        _recognizer = FasterWhisperTranscriber(settings.stt)
    return _recognizer


def _llm_clients(settings: Settings):
    relevance_llm = OllamaClient(settings.relevance_model, settings.ollama_url, timeout=settings.llm_timeout)
    if not relevance_llm.is_available():
        return None
    insight_llm = OllamaClient(settings.insight_model, settings.ollama_url, timeout=settings.llm_timeout)
    return RelevanceClassifier(relevance_llm), InsightGenerator(insight_llm)


class Handler(BaseHTTPRequestHandler):
    server_version = "AssistenteConsultaDemo"

    def log_message(self, fmt, *args):  # silencioso: evita registrar nomes de arquivos
        pass

    # ------------------------------------------------------------ helpers
    def _json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _emit(self, obj):
        self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
        self.wfile.flush()

    def _origem_local(self) -> bool:
        """Impede que outros sites acionem o microfone ou leiam respostas.

        Confere o ``Host`` (contra DNS rebinding) e, quando o navegador envia,
        o ``Origin`` (contra requisições vindas de outra página).
        """
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (
            origin is None or origin in {f"http://{h}" for h in hosts}
        )

    # --------------------------------------------------------- microfone
    def _dispositivos(self):
        try:
            from .audio.pyav_source import list_input_devices  # noqa: PLC0415

            self._json({"dispositivos": list_input_devices()})
        except Exception as exc:
            self._json({"dispositivos": [], "erro": str(exc)})

    def _gravar(self, dispositivo: str):
        global _mic
        if not _lock.acquire(blocking=False):
            return self._json({"erro": "há outro processamento em andamento"}, 409)
        iniciou = False
        try:
            from .audio.pyav_source import MicrophoneSource, list_input_devices  # noqa: PLC0415

            settings = Settings.from_env()
            if dispositivo and dispositivo not in list_input_devices():
                return self._json({"erro": "dispositivo não encontrado"}, 400)
            _mic = MicrophoneSource(dispositivo or None, settings.chunking)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            iniciou = True
            self._transmitir_microfone(_mic, settings)
        except (BrokenPipeError, ConnectionError):
            pass
        except Exception as exc:
            if not iniciou:
                self._json({"erro": f"{type(exc).__name__}: {exc}"}, 500)
        finally:
            if _mic is not None:
                _mic.close()
            _mic = None
            _lock.release()

    def _transmitir_microfone(self, source, settings: Settings):
        t0 = time.perf_counter()
        escrita = threading.Lock()  # a captura e o STT escrevem em paralelo

        def emit(tipo, **kw):
            kw["tipo"] = tipo
            kw["t"] = round(time.perf_counter() - t0, 2)
            with escrita:
                self._emit(kw)

        janela = {"amostras": 0, "total": 0, "pico": 0.0}

        def medir(samples):
            primeira = janela["total"] == 0
            janela["total"] += len(samples)
            janela["amostras"] += len(samples)
            if len(samples):
                janela["pico"] = max(janela["pico"], float(abs(samples).max()))
            try:
                if primeira:
                    emit("gravando", dispositivo=source.device)
                if janela["amostras"] >= SAMPLE_RATE // 4:
                    emit(
                        "nivel",
                        pico=round(janela["pico"], 3),
                        segundos=round(janela["total"] / SAMPLE_RATE, 1),
                    )
                    janela["amostras"], janela["pico"] = 0, 0.0
            except OSError:  # página fechada: não deixar o microfone aberto
                source.close()
            if janela["total"] >= MIC_MAX_SECONDS * SAMPLE_RATE:
                source.close()

        try:
            from .transcription.streaming import StreamingTranscriptSource  # noqa: PLC0415

            emit("status", msg=f"Carregando o modelo '{settings.stt.model}'... aguarde antes de falar.")
            recognizer = _get_recognizer(settings)
            source.on_samples = medir
            transcritor = StreamingTranscriptSource(
                _BackgroundCapture(source),
                recognizer,
                None,
                on_event=lambda e: emit("evento", **e.to_dict()),
            )
            total = 0
            for seg in transcritor.segments():
                total += 1
                emit(
                    "segmento",
                    speaker=seg.speaker,
                    start=seg.start,
                    end=seg.end,
                    text=seg.text,
                    confidence=seg.confidence,
                    uncertain=seg.uncertain,
                )
            emit("fim", segmentos=total, gravado=round(janela["total"] / SAMPLE_RATE, 1))
        except (BrokenPipeError, ConnectionError):
            raise
        except Exception as exc:
            emit("erro", msg=f"{type(exc).__name__}: {exc}")

    # ---------------------------------------------------------------- GET
    def do_GET(self):
        path = urlparse(self.path).path
        if not self._origem_local():
            return self._json({"erro": "origem não permitida"}, 403)
        if path == "/api/estado":
            return self._estado()
        if path == "/api/dispositivos":
            return self._dispositivos()
        rel = "index.html" if path in ("", "/") else path.lstrip("/")
        target = (SITE_DIR / rel).resolve()
        if SITE_DIR.resolve() not in target.parents or not target.is_file():
            return self._json({"erro": "não encontrado"}, 404)
        data = target.read_bytes()
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/json", "application/javascript"):
            ctype += "; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _estado(self):
        settings = Settings.from_env()
        ollama = OllamaClient(settings.relevance_model, settings.ollama_url, timeout=5).is_available()
        self._json(
            {
                "servidor_local": True,
                "ollama": ollama,
                "modelo_llm": settings.relevance_model,
                "modelo_stt": settings.stt.model,
                "diarizacao": bool(settings.hf_token),
            }
        )

    # --------------------------------------------------------------- POST
    def do_POST(self):
        url = urlparse(self.path)
        if not self._origem_local():
            return self._json({"erro": "origem não permitida"}, 403)
        if url.path == "/api/microfone/iniciar":
            return self._gravar(parse_qs(url.query).get("dispositivo", [""])[0])
        if url.path == "/api/microfone/parar":
            source = _mic
            if source is not None:
                source.close()
            return self._json({"parando": source is not None})
        if url.path != "/api/processar":
            return self._json({"erro": "não encontrado"}, 404)
        query = parse_qs(url.query)
        usar_llm = query.get("llm", ["1"])[0] != "0"
        ext = os.path.splitext(query.get("nome", [""])[0])[1].lower()
        if ext not in AUDIO_EXT:
            ext = ".wav"
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_UPLOAD:
            return self._json({"erro": "arquivo ausente ou maior que 200 MB"}, 400)
        if not _lock.acquire(blocking=False):
            return self._json({"erro": "há outro processamento em andamento"}, 409)
        tmp = None
        try:
            fd, tmp = tempfile.mkstemp(suffix=ext)
            with os.fdopen(fd, "wb") as fh:
                remaining = length
                while remaining > 0:
                    chunk = self.rfile.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    fh.write(chunk)
                    remaining -= len(chunk)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self._processar(tmp, usar_llm)
            except (BrokenPipeError, ConnectionResetError):
                pass
        finally:
            _lock.release()
            if tmp and os.path.exists(tmp):
                os.remove(tmp)

    def _processar(self, path: str, usar_llm: bool):
        t0 = time.perf_counter()

        def emit(tipo, **kw):
            kw["tipo"] = tipo
            kw["t"] = round(time.perf_counter() - t0, 2)
            self._emit(kw)

        try:
            settings = Settings.from_env()
            from .audio.pyav_source import FileAudioSource  # noqa: PLC0415
            from .transcription.streaming import StreamingTranscriptSource  # noqa: PLC0415

            emit("status", msg=f"Carregando modelo de transcrição '{settings.stt.model}'...")
            recognizer = _get_recognizer(settings)

            diarizer = None
            if settings.hf_token:
                from .transcription.speakers import DiarizationError, PyannoteDiarizer  # noqa: PLC0415

                try:
                    diarizer = PyannoteDiarizer(settings.diarization_model, settings.hf_token)
                except DiarizationError as exc:
                    emit("aviso", msg=f"Diarização indisponível: {exc}")
            else:
                emit("aviso", msg="Sem HF_TOKEN: interlocutores ficam como DESCONHECIDO.")

            relevance = insights = None
            if usar_llm:
                clients = _llm_clients(settings)
                if clients is None:
                    emit("aviso", msg="Ollama indisponível: executando só as etapas determinísticas.")
                else:
                    relevance, insights = clients
                    emit("status", msg=f"LLM local pronto ({settings.relevance_model}).")

            source = StreamingTranscriptSource(
                FileAudioSource(path, settings.chunking),
                recognizer,
                diarizer,
                on_event=lambda e: emit("evento", **e.to_dict()),
            )
            pipeline = ConsultationPipeline.from_settings(settings, relevance=relevance, insights=insights)

            def segmentos():
                for seg in source.segments():
                    emit(
                        "segmento",
                        speaker=seg.speaker,
                        start=seg.start,
                        end=seg.end,
                        text=seg.text,
                        confidence=seg.confidence,
                        uncertain=seg.uncertain,
                    )
                    yield seg

            emit("status", msg="Transcrevendo...")
            total = 0
            for result in pipeline.stream(segmentos()):
                total += 1
                emit("bloco", resultado=result.to_dict())
            emit("fim", blocos=total, llm=relevance is not None)
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception as exc:  # erro de decodificação, modelo, etc.
            emit("erro", msg=f"{type(exc).__name__}: {exc}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="assistente_consulta.web", description=__doc__.splitlines()[0])
    parser.add_argument("--porta", type=int, default=8765)
    args = parser.parse_args(argv)
    server = ThreadingHTTPServer(("127.0.0.1", args.porta), Handler)
    print(f"Demonstração em http://127.0.0.1:{args.porta}  (Ctrl+C encerra)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
