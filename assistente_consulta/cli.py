"""Interface de linha de comando para executar consultas simuladas.

Exemplos::

    python -m assistente_consulta exemplos/consulta_cardiologia.json --sem-llm
    python -m assistente_consulta exemplos/consulta_cardiologia.json
    python -m assistente_consulta exemplos/consulta_cardiologia.json --json saida.json
    python -m assistente_consulta --audio consulta.wav --somente-transcricao
    python -m assistente_consulta --microfone --sem-llm
    python -m assistente_consulta --listar-dispositivos

Esta CLI é uma ferramenta de desenvolvimento e avaliação; a interface de
usuário para o profissional de saúde está prevista para 06/27.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import signal
import sys
from pathlib import Path

from .analysis import InsightGenerator, RelevanceClassifier
from .config import Settings
from .llm import OllamaClient
from .models import InsightKind
from .pipeline import BlockResult, ConsultationPipeline
from .retrieval import LexicalRetriever
from .transcription import SimulatedTranscriptSource, TranscriptFormatError

_KIND_LABEL = {
    InsightKind.REPORTED: "RELATO DA CONSULTA",
    InsightKind.EVIDENCE: "EVIDÊNCIA",
    InsightKind.INFERENCE: "HIPÓTESE DA IA (não confirmada)",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="assistente_consulta",
        description="Processa uma consulta médica (transcrição simulada, arquivo de áudio ou microfone).",
    )
    entrada = parser.add_mutually_exclusive_group(required=True)
    entrada.add_argument("transcricao", nargs="?", help="arquivo JSON de transcrição simulada")
    entrada.add_argument("--audio", metavar="ARQUIVO", help="transcreve um arquivo de áudio (wav, mp3, m4a...)")
    entrada.add_argument(
        "--microfone", nargs="?", const="", metavar="DISPOSITIVO",
        help="captura contínua do microfone (padrão: primeiro dispositivo); Ctrl+C encerra",
    )
    entrada.add_argument("--listar-dispositivos", action="store_true", help="lista os microfones disponíveis")
    parser.add_argument("--sem-llm", action="store_true", help="executa apenas as etapas determinísticas")
    parser.add_argument("--somente-transcricao", action="store_true", help="apenas captura e transcreve (sem blocos/LLM)")
    parser.add_argument("--modelo-stt", metavar="NOME", help="modelo faster-whisper (tiny, base, small, medium...)")
    parser.add_argument("--sem-diarizacao", action="store_true", help="não identifica interlocutores")
    parser.add_argument("--salvar-transcricao", metavar="ARQUIVO", help="grava a transcrição em JSON (formato simulado)")
    parser.add_argument("--json", metavar="ARQUIVO", help="grava o registro completo em JSON")
    parser.add_argument(
        "--base-conhecimento", metavar="PASTA",
        help="pasta com os trechos limpos das diretrizes (*.jsonl); ativa a recuperação de evidências",
    )
    parser.add_argument(
        "--sempre-recuperar", action="store_true",
        help="busca evidências em todo bloco relevante, mesmo sem indicação do modelo de relevância",
    )
    parser.add_argument(
        "--incluir-posologia", action="store_true",
        help="inclui trechos com doses na recuperação (padrão: excluídos, RN13/RN14)",
    )
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    settings = Settings.from_env()
    if args.base_conhecimento:
        settings.knowledge_base_path = args.base_conhecimento
    if args.modelo_stt:
        settings.stt.model = args.modelo_stt

    if args.listar_dispositivos:
        from .audio.pyav_source import list_input_devices  # noqa: PLC0415

        for name in list_input_devices():
            print(name)
        return 0

    live = None
    if args.transcricao:
        try:
            source = SimulatedTranscriptSource.from_file(args.transcricao)
        except (OSError, TranscriptFormatError) as exc:
            print(f"Erro ao ler transcrição: {exc}", file=sys.stderr)
            return 2
    else:
        try:
            live = _build_live_source(args, settings)
        except Exception as exc:  # erros de dependência, modelo ou dispositivo
            print(f"Erro ao preparar a transcrição: {exc}", file=sys.stderr)
            return 2
        source = live

    try:
        with _graceful_interrupt(live):
            if args.somente_transcricao:
                for seg in source.segments():
                    _print_segment(seg)
                return _finish_transcription(args, live)
            return _run_pipeline(args, settings, source, live)
    except KeyboardInterrupt:
        print("\nCaptura encerrada pelo usuário.", file=sys.stderr)
        if live is not None:
            live.close()
        return _finish_transcription(args, live)


@contextlib.contextmanager
def _graceful_interrupt(live):
    """No áudio ao vivo, o 1º Ctrl+C só encerra a captura.

    Assim o trecho ainda no buffer é transcrito e processado antes de sair.
    Um 2º Ctrl+C aborta imediatamente (comportamento padrão).
    """
    if live is None:
        yield
        return

    def handler(signum, frame):
        signal.signal(signal.SIGINT, signal.default_int_handler)
        print(
            "\nEncerrando a captura e processando o áudio restante "
            "(Ctrl+C novamente para abortar)...",
            file=sys.stderr,
        )
        live.close()

    previous = signal.signal(signal.SIGINT, handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def _build_live_source(args, settings: Settings):
    from .audio.pyav_source import FileAudioSource, MicrophoneSource  # noqa: PLC0415
    from .transcription.speakers import DiarizationError, PyannoteDiarizer  # noqa: PLC0415
    from .transcription.streaming import StreamingTranscriptSource  # noqa: PLC0415
    from .transcription.stt import FasterWhisperTranscriber  # noqa: PLC0415

    if args.audio:
        audio = FileAudioSource(args.audio, settings.chunking)
    else:
        audio = MicrophoneSource(args.microfone or None, settings.chunking)
        print(f"Capturando áudio de: {audio.device} (Ctrl+C para encerrar)", file=sys.stderr)

    print(f"Carregando modelo STT '{settings.stt.model}'...", file=sys.stderr)
    recognizer = FasterWhisperTranscriber(settings.stt)
    diarizer = None
    if not args.sem_diarizacao:
        try:
            diarizer = PyannoteDiarizer(settings.diarization_model, settings.hf_token)
        except DiarizationError as exc:
            print(f"Aviso: diarização indisponível; falantes ficarão como DESCONHECIDO. {exc}", file=sys.stderr)

    def on_event(event):
        print(f"[{event.kind}] {event.start:.1f}s–{event.end:.1f}s: {event.detail}", file=sys.stderr)

    return StreamingTranscriptSource(audio, recognizer, diarizer, on_event=on_event)


def _print_segment(seg) -> None:
    flag = " [incerto]" if seg.uncertain else ""
    conf = f" (conf. {seg.confidence:.2f})" if seg.confidence is not None else ""
    print(f"[{seg.start:7.2f}–{seg.end:7.2f}] {seg.speaker}: {seg.text}{conf}{flag}")


def _finish_transcription(args, live) -> int:
    if live is not None and args.salvar_transcricao:
        from .transcription.streaming import transcript_to_dict  # noqa: PLC0415

        data = transcript_to_dict(live.transcript, "Transcrição gerada pelo STT local.")
        data["eventos"] = [e.to_dict() for e in live.events]
        Path(args.salvar_transcricao).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Transcrição gravada em {args.salvar_transcricao}", file=sys.stderr)
    return 0


def _run_pipeline(args, settings: Settings, source, live) -> int:
    relevance = insights = None
    if not args.sem_llm:
        relevance_llm = OllamaClient(settings.relevance_model, settings.ollama_url, timeout=settings.llm_timeout)
        if not relevance_llm.is_available():
            print(
                f"Ollama indisponível em {settings.ollama_url} ou modelo "
                f"'{settings.relevance_model}' não instalado. Use --sem-llm para "
                "executar apenas as etapas determinísticas.",
                file=sys.stderr,
            )
            return 3
        insight_llm = OllamaClient(settings.insight_model, settings.ollama_url, timeout=settings.llm_timeout)
        retriever = None
        if settings.knowledge_base_path:
            try:
                retriever = LexicalRetriever.from_directory(
                    settings.knowledge_base_path, include_dosage=args.incluir_posologia
                )
            except (OSError, ValueError) as exc:
                print(f"Erro ao carregar a base de conhecimento: {exc}", file=sys.stderr)
                return 2
            print(
                f"Base de conhecimento: {len(retriever)} trechos "
                f"({retriever.excluded_dosage} com posologia excluídos).",
                file=sys.stderr,
            )
        relevance = RelevanceClassifier(relevance_llm)
        insights = InsightGenerator(insight_llm, retriever, always_retrieve=args.sempre_recuperar)

    pipeline = ConsultationPipeline.from_settings(settings, relevance=relevance, insights=insights)
    results = []
    for result in pipeline.stream(source.segments()):
        results.append(result)
        _print_result(result)

    sent = sum(r.selected for r in results)
    print(f"\nResumo: {len(results)} blocos; {sent} encaminhados ao modelo de relevância.")
    if args.json:
        Path(args.json).write_text(
            json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Registro gravado em {args.json}")
    return _finish_transcription(args, live)


def _print_result(r: BlockResult) -> None:
    b = r.block
    print(f"\n=== Bloco {b.index} [{b.start:.1f}s–{b.end:.1f}s] encerrado por: {b.closed_by}")
    print(b.text)
    if b.keywords:
        print("Palavras-chave:", "; ".join(f"{c}: {', '.join(t)}" for c, t in b.keywords.items()))
    if not r.selected:
        print(f"-> Não encaminhado ({r.skip_reason}).")
        return
    if r.decision is None:
        print("-> Selecionado para análise (LLM desativado).")
        return
    d = r.decision
    status = "RELEVANTE" if d.relevant else "não relevante"
    print(f"-> Relevância: {status} — {d.reason}" + (f" [erro: {d.error}]" if d.error else ""))
    if r.insight is None:
        return
    ins = r.insight
    if ins.error:
        print(f"   Insight não gerado: {ins.error}")
        return
    for item in ins.items:
        refs = f" (refs: {', '.join(item.references)})" if item.references else ""
        print(f"   • {_KIND_LABEL[item.kind]}: {item.content}{refs}")
    for ev in ins.evidence:
        where = f" ({ev.reference})" if ev.reference else ""
        print(f"   • EVIDÊNCIA [{ev.id}] {ev.content} — fonte: {ev.source}{where}")
    for u in ins.uncertainties:
        print(f"   ? Incerteza: {u}")
    if ins.insufficient_evidence:
        print("   ! Evidências insuficientes.")
    for w in ins.warnings:
        print(f"   ! Aviso: {w}")
    if ins.blocked_items:
        print(f"   ✗ {len(ins.blocked_items)} item(ns) bloqueado(s) pelas salvaguardas clínicas.")
    print(f"   ({ins.disclaimer})")


if __name__ == "__main__":
    raise SystemExit(main())
