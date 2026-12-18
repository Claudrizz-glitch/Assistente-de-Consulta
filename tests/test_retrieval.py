import json
import tempfile
import unittest
from pathlib import Path

from assistente_consulta.analysis import InsightGenerator
from assistente_consulta.models import RelevanceDecision
from assistente_consulta.retrieval import (
    KnowledgeChunk,
    LexicalRetriever,
    Retriever,
    load_chunks,
)
from assistente_consulta.retrieval.lexical import tokenize

from .helpers import FakeLLM, block

_FILLER = " Texto de apoio fictício para atingir o tamanho mínimo de um trecho útil." * 4


def record(id_, text, *, document="Diretriz A", section="1. Seção", dosage=False, pages=(10, 10), pad=True):
    return {
        "id": id_,
        "texto": text + (_FILLER if pad else ""),
        "documento": document,
        "instituicao": "Sociedade Fictícia de Cardiologia",
        "ano": 2025,
        "doi": "10.0000/teste",
        "url": "https://exemplo.invalid/diretriz.pdf",
        "secao": section,
        "pagina_inicial": pages[0],
        "pagina_final": pages[1],
        "tem_posologia": dosage,
    }


CORPUS = [
    record("a#1", "A medida da pressão arterial no consultório exige técnica correta e manguito adequado."),
    record("a#2", "A dor torácica típica é retroesternal, em aperto, e irradia para o braço esquerdo.",
           section="2. Dor torácica", pages=(20, 21)),
    record("b#1", "O colesterol LDL elevado aumenta o risco cardiovascular.", document="Diretriz B"),
    record("b#2", "Dose inicial de 10 mg por dia de estatina para colesterol elevado.",
           document="Diretriz B", dosage=True),
    record("b#3", "curto", document="Diretriz B", pad=False),
]


def make_retriever(records=CORPUS, **options) -> LexicalRetriever:
    return LexicalRetriever([KnowledgeChunk.from_record(r) for r in records], **options)


class TokenizeTests(unittest.TestCase):
    def test_ignores_accents_case_and_stopwords(self):
        self.assertEqual(tokenize("A Pressão ARTERIAL para os pacientes"), ["pressao", "arterial", "paciente"])

    def test_simplifies_plural_forms(self):
        self.assertEqual(tokenize("palpitações"), ["palpitacao"])
        self.assertEqual(tokenize("palpitação"), ["palpitacao"])


class LexicalRetrieverTests(unittest.TestCase):
    def test_satisfies_retriever_contract(self):
        self.assertIsInstance(make_retriever(), Retriever)

    def test_finds_relevant_chunk_with_traceable_source(self):
        results = make_retriever().search("aperto no peito que irradia para o braço esquerdo", limit=2)
        self.assertEqual(results[0].id, "a#2")
        self.assertIn("Sociedade Fictícia de Cardiologia", results[0].source)
        self.assertIn("Diretriz A (2025)", results[0].source)
        self.assertIn("DOI 10.0000/teste", results[0].source)
        self.assertEqual(results[0].reference, "2. Dor torácica, p. 20–21")
        self.assertGreater(results[0].score, 0)

    def test_excludes_dosage_chunks_by_default(self):
        retriever = make_retriever()
        self.assertEqual(retriever.excluded_dosage, 1)
        ids = [e.id for e in retriever.search("colesterol elevado estatina", limit=5)]
        self.assertNotIn("b#2", ids)
        self.assertIn("b#1", ids)

    def test_can_include_dosage_chunks_when_requested(self):
        retriever = make_retriever(include_dosage=True)
        ids = [e.id for e in retriever.search("estatina colesterol elevado", limit=5)]
        self.assertIn("b#2", ids)

    def test_discards_short_chunks(self):
        retriever = make_retriever()
        self.assertEqual(retriever.excluded_short, 1)
        self.assertEqual(len(retriever), 3)

    def test_requires_minimum_distinct_matches(self):
        # só "pressão" coincide: com min_matches=2 nada é devolvido
        self.assertEqual(make_retriever().search("pressão"), [])
        self.assertEqual(len(make_retriever(min_matches=1).search("pressão")), 1)

    def test_limits_results_per_document(self):
        records = [
            record(f"a#{i}", "A pressão arterial elevada exige medida correta no consultório.")
            for i in range(5)
        ]
        results = make_retriever(records, max_per_document=2).search("pressão arterial consultório", limit=5)
        self.assertEqual(len(results), 2)

    def test_empty_query_returns_nothing(self):
        self.assertEqual(make_retriever().search("   "), [])
        self.assertEqual(make_retriever().search("pressão arterial", limit=0), [])

    def test_retrieve_uses_block_text_and_keywords(self):
        b = block("Sinto um aperto no peito que vai para o braço.",
                  keywords={"sintomas": ["aperto no peito"]})
        results = make_retriever().retrieve(b, limit=1)
        self.assertEqual([e.id for e in results], ["a#2"])

    def test_content_is_clean_and_truncated(self):
        long_text = "**Título** " + "Frase clínica de teste sobre pressão arterial. " * 60
        retriever = make_retriever([record("a#1", long_text)])
        content = retriever.search("pressão arterial clínica", limit=1)[0].content
        self.assertNotIn("**", content)
        self.assertLessEqual(len(content), 710)
        self.assertTrue(content.endswith("[…]"))

    def test_removes_running_header_and_html_comments(self):
        text = ("Autor e Silva et al. Diretriz Fictícia – 2025\n<!-- imagem -->\n"
                "A medida da<br>pressão arterial<sup>15</sup> deve seguir técnica padronizada.")
        content = make_retriever([record("a#1", text)]).search("pressão arterial técnica", limit=1)[0].content
        self.assertNotIn("et al.", content)
        self.assertNotIn("<!--", content)
        self.assertNotIn("<br>", content)
        self.assertNotIn("<sup>", content)

    def test_empty_base_is_an_error(self):
        with self.assertRaises(ValueError):
            LexicalRetriever([])


class LoadChunksTests(unittest.TestCase):
    def test_loads_jsonl_files_from_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "a.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in CORPUS[:2]) + "\n", encoding="utf-8"
            )
            chunks = load_chunks(path)
            self.assertEqual([c.id for c in chunks], ["a#1", "a#2"])
            self.assertEqual(len(LexicalRetriever.from_directory(path)), 2)

    def test_missing_files_and_invalid_records_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_chunks(tmp)
            (Path(tmp) / "x.jsonl").write_text('{"sem": "campos"}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_chunks(tmp)


class InsightWithRetrievalTests(unittest.TestCase):
    def test_insight_uses_real_retriever_and_cites_valid_id(self):
        b = block("Sinto um aperto no peito que irradia para o braço esquerdo.",
                  keywords={"sintomas": ["aperto no peito"]})
        llm = FakeLLM({
            "relatos": [{"conteudo": "Aperto no peito irradiado",
                         "trecho": "aperto no peito que irradia para o braço esquerdo"}],
            "inferencias": [{"conteudo": "Característica compatível com dor torácica típica.",
                             "referencias": ["a#2", "zzz"]}],
            "incertezas": [],
            "evidencias_insuficientes": False,
        })
        decision = RelevanceDecision(True, "sintoma", needs_evidence=True)
        insight = InsightGenerator(llm, make_retriever()).generate(b, decision)

        self.assertEqual(insight.evidence[0].id, "a#2")
        self.assertIn("[a#2]", llm.calls[0]["prompt"])
        inference = [i for i in insight.items if i.kind.value == "inferencia"][0]
        self.assertEqual(inference.references, ("a#2",))
        self.assertTrue(any("zzz" in w for w in insight.warnings))
        self.assertFalse(insight.insufficient_evidence)

    def test_retrieval_depends_on_decision_unless_forced(self):
        b = block("Sinto um aperto no peito que irradia para o braço esquerdo.")
        decision = RelevanceDecision(True, "sintoma", needs_evidence=False)
        empty = {"relatos": [], "inferencias": [], "incertezas": []}

        skipped = InsightGenerator(FakeLLM(empty), make_retriever()).generate(b, decision)
        self.assertEqual(skipped.evidence, [])

        forced = InsightGenerator(FakeLLM(empty), make_retriever(), always_retrieve=True).generate(b, decision)
        self.assertEqual(forced.evidence[0].id, "a#2")


if __name__ == "__main__":
    unittest.main()
