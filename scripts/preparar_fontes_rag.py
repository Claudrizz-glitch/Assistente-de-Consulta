"""Limpeza e padronização das fontes do RAG (tarefa #21).

Entrada : <pasta>/md_bruto/<doc>.jsonl  (uma linha por página, Markdown do PDF)
Saída   : <pasta>/limpo/<doc>.jsonl     (uma linha por trecho, com metadados)
          <pasta>/limpo/_relatorio.json  (contagens por documento)

Cada trecho traz o que a rastreabilidade (RN08) exige: documento, instituição,
ano, URL, seção, páginas e texto. Regras aplicadas:

* remove cabeçalhos e rodapés repetidos (título da diretriz, autores, "Arq Bras
  Cardiol", número de página);
* remove a lista de referências bibliográficas (o RAG deve citar a diretriz, não
  as referências dela);
* mantém tabelas em Markdown;
* **marca** (não apaga) trechos com posologia, pelo campo `tem_posologia`, porque
  o sistema não prescreve nem sugere doses (RN13, RN14): o recuperador deve
  excluir trechos marcados ou usá-los só como contexto, nunca devolver a dose.

Uso: python -X utf8 scripts/preparar_fontes_rag.py saidas/fontes_rag
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

INSTITUICAO = "Sociedade Brasileira de Cardiologia (SBC)"

# nome do arquivo -> metadados do documento
DOCUMENTOS = {
    "sbc_hipertensao_2025": {
        "titulo": "Diretriz Brasileira de Hipertensão Arterial – 2025",
        "ano": 2025,
        "doi": "10.36660/abc.20250624",
        "url": "https://abccardiol.org/wp-content/uploads/articles_xml/0066-782X-abc-122-09-e20250624/0066-782X-abc-122-09-e20250624.x27928.pdf",
    },
    "sbc_dislipidemias_2025": {
        "titulo": "Diretriz Brasileira de Dislipidemias e Prevenção da Aterosclerose – 2025",
        "ano": 2025,
        "doi": "10.36660/abc.20250640",
        "url": "https://abccardiol.org/wp-content/uploads/articles_xml/0066-782X-abc-122-09-e20250640/0066-782X-abc-122-09-e20250640.x27928.pdf",
    },
    "sbc_sindrome_coronariana_cronica_2025": {
        "titulo": "Diretriz de Síndrome Coronariana Crônica – 2025",
        "ano": 2025,
        "doi": "10.36660/abc.20250619",
        "url": "https://abccardiol.org/wp-content/uploads/articles_xml/0066-782X-abc-122-09-e20250619/0066-782X-abc-122-09-e20250619.x74770.pdf",
    },
    "sbc_dor_toracica_emergencia_2025": {
        "titulo": "Diretriz Brasileira de Atendimento à Dor Torácica na Unidade de Emergência – 2025",
        "ano": 2025,
        "doi": "10.36660/abc.20250620",
        "url": "https://abccardiol.org/wp-content/uploads/articles_xml/0066-782X-abc-122-09-e20250620/0066-782X-abc-122-09-e20250620.x74770.pdf",
    },
    "sbc_fibrilacao_atrial_2025": {
        "titulo": "Diretriz Brasileira de Fibrilação Atrial – 2025",
        "ano": 2025,
        "doi": "10.36660/abc.20250618",
        "url": "https://abccardiol.org/wp-content/uploads/articles_xml/0066-782X-abc-122-09-e20250618/0066-782X-abc-122-09-e20250618.x96239.pdf",
    },
    "sbc_insuficiencia_cardiaca_2026": {
        "titulo": "Diretriz Brasileira de Insuficiência Cardíaca – 2026",
        "ano": 2026,
        "doi": "10.36660/abc.20260830",
        "url": "https://abccardiol.org/wp-content/uploads/articles_xml/0066-782x-abc-123-10-e20260830/0066-782x-abc-123-10-e20260830.x69353.pdf",
    },
}

POSOLOGIA = re.compile(
    r"\b\d+(?:[.,]\d+)?\s?(?:mg|mcg|µg|ug|g|UI|mL|ml)(?:\s?/\s?(?:dia|kg|h|dose|min))?\b(?!\s?/\s?d?L\b)"
    r"|\b(?:\d+\s?x\s?/?\s?dia|\d+\s?vezes\s+ao\s+dia|dose\s+(?:inicial|m[áa]xima|de\s+manuten[çc][ãa]o|alvo|usual))\b",
    re.IGNORECASE,
)
REFERENCIAS = re.compile(r"^\W*(?:\*\*)?\s*Refer[êe]ncias(?:\s+Bibliogr[áa]ficas)?\s*(?:\*\*)?\s*$", re.IGNORECASE)
CABECALHO_ARQ = re.compile(r"^\W*(?:\*\*)?\d*(?:\*\*)?\s*Arq Bras Cardiol\.?\s*20\d\d;\s*\d+\(\d+\):e\d+\W*(?:\*\*)?\d*(?:\*\*)?\W*$")
SO_NUMERO = re.compile(r"^\W*(?:\*\*)?\d{1,3}(?:\*\*)?\W*$")
AUTORES = re.compile(r"^\W*(?:\*\*)?[A-ZÀ-Ú][\w\- ]+ et al\.?(?:\*\*)?\W*$")
TITULO_SECAO = re.compile(r"^(#{1,6})\s+(.*)$")


def limpar_pagina(texto: str, titulo_doc: str) -> list[str]:
    linhas = []
    for linha in texto.splitlines():
        s = linha.strip()
        plano = re.sub(r"[*_#`]", "", s).strip()
        if not plano:
            linhas.append("")
            continue
        if CABECALHO_ARQ.match(s) or SO_NUMERO.match(s) or AUTORES.match(s):
            continue
        if plano in {"Diretrizes", "Diretriz"}:
            continue
        # cabeçalho corrido: "Autor et al. Título da diretriz" (às vezes cortado)
        if re.match(r"^[A-ZÀ-Ú][\w\- ]+ et al\.?\s+(?:Diretriz|Guideline)", plano) and len(plano) < 220:
            continue
        if plano.lower().replace("–", "-") == titulo_doc.lower().replace("–", "-"):
            continue
        linhas.append(linha.rstrip())
    return linhas


def processar(nome: str, meta: dict, origem: Path, destino: Path) -> dict:
    secao: list[str] = []
    nivel_atual: list[tuple[int, str]] = []
    trechos = []
    buffer: list[str] = []
    pag_ini = pag_fim = 0
    em_referencias = False
    removidas_refs = 0

    def fechar():
        nonlocal buffer
        texto = re.sub(r"\n{3,}", "\n\n", "\n".join(buffer)).strip()
        ultimo = nivel_atual[-1][1].lower() if nivel_atual else ""
        ruido = (
            ultimo in {"sumário", "agradecimentos", "preâmbulo"}
            or "declaração financeira" in texto.lower()
            or "declaração de potencial conflito" in texto.lower()
        )
        if len(texto) >= 80 and not ruido:
            trechos.append(
                {
                    "documento": meta["titulo"],
                    "instituicao": INSTITUICAO,
                    "ano": meta["ano"],
                    "doi": meta["doi"],
                    "url": meta["url"],
                    "secao": " > ".join(t for _, t in nivel_atual) or "(sem título)",
                    "pagina_inicial": pag_ini,
                    "pagina_final": pag_fim,
                    "tem_posologia": bool(POSOLOGIA.search(texto)),
                    "texto": texto,
                }
            )
        buffer = []

    for linha_json in origem.read_text(encoding="utf-8").splitlines():
        reg = json.loads(linha_json)
        pagina = reg["pagina"]
        for linha in limpar_pagina(reg["texto"], meta["titulo"]):
            plano = re.sub(r"[*_#`]", "", linha).strip()
            if REFERENCIAS.match(plano) and pagina > 5:
                fechar()
                em_referencias = True
            if em_referencias:
                if linha.strip():
                    removidas_refs += 1
                continue
            m = TITULO_SECAO.match(linha)
            if m:
                fechar()
                nivel = len(m.group(1))
                titulo = re.sub(r"[*_`]", "", m.group(2)).strip()
                num = re.match(r"^(\d+(?:\.\d+)*)\.?\s", titulo)
                if num:  # a numeração do próprio texto define a hierarquia
                    nivel = num.group(1).count(".") + 1
                while nivel_atual and nivel_atual[-1][0] >= nivel:
                    nivel_atual.pop()
                nivel_atual.append((nivel, titulo))
                pag_ini = pagina
            if not buffer:
                pag_ini = pagina
            pag_fim = pagina
            buffer.append(linha)
            if sum(len(b) for b in buffer) > 3500 and not linha.strip():
                fechar()
    fechar()

    destino.mkdir(exist_ok=True)
    with open(destino / f"{nome}.jsonl", "w", encoding="utf-8") as f:
        for i, t in enumerate(trechos):
            t["id"] = f"{nome}#{i:04d}"
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    return {
        "trechos": len(trechos),
        "palavras": sum(len(t["texto"].split()) for t in trechos),
        "trechos_com_posologia": sum(t["tem_posologia"] for t in trechos),
        "linhas_de_referencias_removidas": removidas_refs,
        "secoes_distintas": len({t["secao"] for t in trechos}),
    }


def main() -> None:
    base = Path(sys.argv[1])
    relatorio = {}
    for nome, meta in DOCUMENTOS.items():
        origem = base / "md_bruto" / f"{nome}.jsonl"
        if origem.exists():
            relatorio[nome] = processar(nome, meta, origem, base / "limpo")
            print(nome, relatorio[nome])
    (base / "limpo" / "_relatorio.json").write_text(
        json.dumps(relatorio, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
