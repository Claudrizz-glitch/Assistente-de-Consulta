"""Interface de linha de comando para executar consultas simuladas.

Exemplos::

    python -m assistente_consulta exemplos/consulta_simulada.json --sem-llm
    python -m assistente_consulta exemplos/consulta_simulada.json
    python -m assistente_consulta exemplos/consulta_simulada.json --json saida.json

Esta CLI é uma ferramenta de desenvolvimento e avaliação; a interface de
usuário para o profissional de saúde está prevista para 06/27.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .analysis import InsightGenerator, RelevanceClassifier
from .config import Settings
from .llm import OllamaClient
from .models import InsightKind
from .pipeline import BlockResult, ConsultationPipeline
from .transcription import SimulatedTranscriptSource, TranscriptFormatError

_KIND_LABEL = {
    InsightKind.REPORTED: "RELATO DA CONSULTA",
    InsightKind.EVIDENCE: "EVIDÊNCIA",
    InsightKind.INFERENCE: "HIPÓTESE DA IA (não confirmada)",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="assistente_consulta",
        description="Processa uma transcrição simulada de consulta médica.",
    )
    parser.add_argument("transcricao", help="arquivo JSON da transcrição simulada")
    parser.add_argument("--sem-llm", action="store_true", help="executa apenas as etapas determinísticas")
    parser.add_argument("--json", metavar="ARQUIVO", help="grava o registro completo em JSON")
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    settings = Settings.from_env()
    try:
        source = SimulatedTranscriptSource.from_file(args.transcricao)
    except (OSError, TranscriptFormatError) as exc:
        print(f"Erro ao ler transcrição: {exc}", file=sys.stderr)
        return 2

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
        relevance = RelevanceClassifier(relevance_llm)
        insights = InsightGenerator(insight_llm)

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
    return 0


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
        print(f"   • EVIDÊNCIA [{ev.id}] {ev.content} — fonte: {ev.source}")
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
