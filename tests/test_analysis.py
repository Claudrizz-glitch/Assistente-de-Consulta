import unittest

from assistente_consulta.analysis import InsightGenerator, RelevanceClassifier, find_violations
from assistente_consulta.llm import LLMError
from assistente_consulta.models import Evidence, InsightKind, RelevanceDecision

from .helpers import FakeLLM, block

BLOCK = block("Estou com tosse seca há duas semanas e falta de ar ao subir escadas.",
              keywords={"sintomas": ["tosse", "falta de ar"]})


class StaticRetriever:
    def __init__(self, evidence):
        self.evidence = evidence
        self.calls = 0

    def retrieve(self, block, *, limit=3):
        self.calls += 1
        return self.evidence[:limit]


class RelevanceClassifierTests(unittest.TestCase):
    def test_parses_decision(self):
        llm = FakeLLM({"relevante": True, "motivo": "sintomas", "necessita_evidencias": "true"})
        d = RelevanceClassifier(llm).classify(BLOCK)
        self.assertTrue(d.relevant)
        self.assertTrue(d.needs_evidence)
        self.assertTrue(llm.calls[0]["json_output"])
        self.assertIn("tosse", llm.calls[0]["prompt"])

    def test_accepts_fenced_json(self):
        d = RelevanceClassifier(FakeLLM('```json\n{"relevante": false, "motivo": "social"}\n```')).classify(BLOCK)
        self.assertFalse(d.relevant)
        self.assertIsNone(d.error)

    def test_llm_failure_is_conservative(self):
        d = RelevanceClassifier(FakeLLM(LLMError("offline"))).classify(BLOCK)
        self.assertFalse(d.relevant)
        self.assertIn("offline", d.error)

    def test_invalid_response_is_conservative(self):
        for raw in ("sem json aqui", '{"motivo": "x"}'):
            d = RelevanceClassifier(FakeLLM(raw)).classify(BLOCK)
            self.assertFalse(d.relevant)
            self.assertIsNotNone(d.error)

    def test_context_included_in_prompt(self):
        llm = FakeLLM({"relevante": False, "motivo": ""})
        RelevanceClassifier(llm).classify(BLOCK, [block("Contexto anterior fictício")])
        self.assertIn("Contexto anterior fictício", llm.calls[0]["prompt"])


class SafetyTests(unittest.TestCase):
    def test_blocks_prescription_and_dosage(self):
        self.assertIn("dosagem", find_violations("Tomar 500 mg a cada 8 horas"))
        self.assertIn("posologia", find_violations("usar 3 vezes ao dia"))
        self.assertIn("prescricao", find_violations("Prescrever antibiótico"))

    def test_blocks_confirmed_diagnosis_and_conduct(self):
        self.assertIn("diagnostico_confirmado", find_violations("O diagnóstico é pneumonia"))
        self.assertIn("diagnostico_confirmado", find_violations("Certamente se trata de asma"))
        self.assertIn("conduta", find_violations("O paciente deve ser internado"))

    def test_allows_hypothesis_language(self):
        self.assertEqual(find_violations("Hipótese a considerar: quadro respiratório; avaliar história."), [])


class InsightGeneratorTests(unittest.TestCase):
    def response(self, **overrides):
        data = {
            "relatos": [{"conteudo": "Tosse seca há duas semanas", "trecho": "tosse seca há duas semanas"}],
            "inferencias": [{"conteudo": "Possível quadro respiratório a investigar", "referencias": []}],
            "incertezas": ["Sem dados de exame físico"],
            "evidencias_insuficientes": False,
        }
        data.update(overrides)
        return data

    def test_separates_reported_and_inferred(self):
        ins = InsightGenerator(FakeLLM(self.response())).generate(BLOCK, RelevanceDecision(True, "ok"))
        kinds = [i.kind for i in ins.items]
        self.assertEqual(kinds, [InsightKind.REPORTED, InsightKind.INFERENCE])
        self.assertTrue(ins.items[0].references[0].startswith("trecho:"))
        self.assertTrue(ins.disclaimer)

    def test_reported_item_without_verifiable_quote_is_discarded(self):
        resp = self.response(relatos=[{"conteudo": "Febre alta", "trecho": "febre alta"},
                                      {"conteudo": "Sem trecho"}])
        ins = InsightGenerator(FakeLLM(resp)).generate(BLOCK, RelevanceDecision(True, "ok"))
        self.assertNotIn(InsightKind.REPORTED, [i.kind for i in ins.items])
        self.assertEqual(len(ins.warnings), 2)

    def test_literal_content_accepted_as_quote(self):
        resp = self.response(relatos=[{"conteudo": "falta de ar ao subir escadas"},
                                      {"conteudo": "falta de ar em repouso"}])
        ins = InsightGenerator(FakeLLM(resp)).generate(BLOCK, RelevanceDecision(True, "ok"))
        reported = [i for i in ins.items if i.kind == InsightKind.REPORTED]
        self.assertEqual([i.content for i in reported], ["falta de ar ao subir escadas"])
        self.assertEqual(reported[0].references, ("trecho: falta de ar ao subir escadas",))
        self.assertEqual(len(ins.warnings), 1)

    def test_rag_is_contextual(self):
        ev = [Evidence("E1", "Conteúdo fictício", source="base-teste")]
        retriever = StaticRetriever(ev)
        gen = InsightGenerator(FakeLLM(self.response(), self.response()), retriever)
        gen.generate(BLOCK, RelevanceDecision(True, "ok", needs_evidence=False))
        self.assertEqual(retriever.calls, 0)
        ins = gen.generate(BLOCK, RelevanceDecision(True, "ok", needs_evidence=True))
        self.assertEqual(retriever.calls, 1)
        self.assertEqual(ins.evidence, ev)

    def test_evidence_references_are_validated(self):
        ev = [Evidence("E1", "Conteúdo fictício", source="base-teste")]
        resp = self.response(inferencias=[{"conteudo": "Hipótese a considerar", "referencias": ["E1", "E9"]}])
        llm = FakeLLM(resp)
        ins = InsightGenerator(llm, StaticRetriever(ev)).generate(BLOCK, RelevanceDecision(True, "ok", True))
        self.assertEqual(ins.items[-1].references, ("E1",))
        self.assertTrue(any("E9" in w for w in ins.warnings))
        self.assertIn("[E1] (base-teste)", llm.calls[0]["prompt"])
        self.assertFalse(ins.insufficient_evidence)

    def test_without_evidence_flags_insufficiency(self):
        ins = InsightGenerator(FakeLLM(self.response())).generate(BLOCK, RelevanceDecision(True, "ok", True))
        self.assertTrue(ins.insufficient_evidence)
        self.assertTrue(any("Nenhuma evidência" in u for u in ins.uncertainties))

    def test_unsafe_items_are_blocked(self):
        resp = self.response(inferencias=[{"conteudo": "Prescrever xarope 10 ml 3 vezes ao dia"},
                                          {"conteudo": "O diagnóstico é bronquite"}])
        ins = InsightGenerator(FakeLLM(resp)).generate(BLOCK, RelevanceDecision(True, "ok"))
        self.assertEqual([i.kind for i in ins.items], [InsightKind.REPORTED])
        self.assertEqual(len(ins.blocked_items), 2)

    def test_llm_failure_recorded(self):
        ins = InsightGenerator(FakeLLM(LLMError("timeout"))).generate(BLOCK, RelevanceDecision(True, "ok"))
        self.assertEqual(ins.items, [])
        self.assertIn("timeout", ins.error)

    def test_retriever_failure_does_not_break_generation(self):
        class Broken:
            def retrieve(self, block, *, limit=3):
                raise RuntimeError("índice indisponível")

        ins = InsightGenerator(FakeLLM(self.response()), Broken()).generate(
            BLOCK, RelevanceDecision(True, "ok", True)
        )
        self.assertIsNone(ins.error)
        self.assertTrue(any("índice indisponível" in w for w in ins.warnings))


if __name__ == "__main__":
    unittest.main()
