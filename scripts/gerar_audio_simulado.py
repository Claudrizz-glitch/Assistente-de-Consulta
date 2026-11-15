"""Gera áudio FICTÍCIO de consulta a partir de uma transcrição simulada (JSON).

Cada fala é sintetizada localmente com as vozes pt-BR do Windows (uma voz por
interlocutor) e concatenada com as pausas originais. Também grava a
transcrição de referência com os tempos reais do áudio gerado, para medir
WER/DER nos testes do STT (cronograma 12/26).

Uso (Windows):
    python scripts/gerar_audio_simulado.py exemplos/consulta_simulada.json saidas/consulta
    -> saidas/consulta.wav e saidas/consulta.referencia.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

VOZES_PADRAO = {"MEDICO": "Daniel", "PACIENTE": "Maria"}
SCRIPT_PS = Path(__file__).with_name("sintetizar_fala.ps1")


def sintetizar(texto: str, voz: str, saida: Path) -> None:
    subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(SCRIPT_PS),
         "-Texto", texto, "-Voz", voz, "-Saida", str(saida)],
        check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("transcricao", type=Path)
    parser.add_argument("prefixo_saida", type=Path)
    parser.add_argument("--pausa-min", type=float, default=0.3, help="pausa mínima entre falas (s)")
    args = parser.parse_args()

    dados = json.loads(args.transcricao.read_text(encoding="utf-8"))
    segmentos = dados["segmentos"]
    args.prefixo_saida.parent.mkdir(parents=True, exist_ok=True)

    params = None
    frames: list[bytes] = []
    referencia = []
    posicao = 0.0  # s
    fim_anterior_original = None
    with tempfile.TemporaryDirectory() as tmp:
        for i, seg in enumerate(segmentos):
            voz = VOZES_PADRAO.get(seg["interlocutor"])
            if voz is None:
                print(f"Interlocutor sem voz definida: {seg['interlocutor']}", file=sys.stderr)
                return 2
            # Pausa: preserva a pausa original da transcrição simulada.
            if fim_anterior_original is not None:
                pausa = max(args.pausa_min, seg["inicio"] - fim_anterior_original)
            else:
                pausa = 0.5
            fim_anterior_original = seg["fim"]

            arquivo = Path(tmp) / f"{i}.wav"
            sintetizar(seg["texto"], voz, arquivo)
            with wave.open(str(arquivo)) as w:
                p = (w.getnchannels(), w.getsampwidth(), w.getframerate())
                if params is None:
                    params = p
                elif p != params:
                    print(f"Formato de áudio divergente entre vozes: {p} != {params}", file=sys.stderr)
                    return 2
                dados_fala = w.readframes(w.getnframes())
                duracao = w.getnframes() / w.getframerate()

            channels, width, rate = params
            frames.append(b"\x00" * int(pausa * rate) * width * channels)
            posicao += pausa
            frames.append(dados_fala)
            referencia.append({
                "interlocutor": seg["interlocutor"],
                "inicio": round(posicao, 3),
                "fim": round(posicao + duracao, 3),
                "texto": seg["texto"],
            })
            posicao += duracao

    wav_path = args.prefixo_saida.with_suffix(".wav")
    with wave.open(str(wav_path), "wb") as out:
        out.setnchannels(params[0])
        out.setsampwidth(params[1])
        out.setframerate(params[2])
        out.writeframes(b"".join(frames))
    ref_path = args.prefixo_saida.with_suffix(".referencia.json")
    ref_path.write_text(json.dumps({
        "descricao": "Referência do áudio sintético FICTÍCIO gerado a partir de " + args.transcricao.name,
        "vozes": VOZES_PADRAO,
        "segmentos": referencia,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{wav_path} ({posicao:.1f}s) e {ref_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
