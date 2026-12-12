import json
import tempfile
import unittest
from pathlib import Path

from assistente_consulta.analysis import InsightGenerator, RelevanceClassifier
from assistente_consulta.config import Settings
from assistente_consulta.pipeline import ConsultationPipeline
from assistente_consulta.transcription import SimulatedTranscriptSource, TranscriptFormatError

from .helpers import FakeLLM

EXAMPLE = Path(__file__).resolve().parent.parent / "exemplos" / "consulta_simulada.json"
EXAMPLE_CARDIO = Path(__file__).resolve().parent.parent / "exemplos" / "consulta_cardiologia.json"


class SimulatedSourceTests(unittest.TestCase):
    def test_loads_example(self):
        segments = list(SimulatedTranscriptSource.from_file(EXAMPLE).segments())
        self.assertGreater(len(segments), 5)
        self.assertEqual({s.speaker for s in segments}, {"MEDICO", "PACIENTE"})

    def test_invalid_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.json"
            path.write_text(json.dumps({"segmentos": [{"texto": "sem tempo"}]}), encoding="utf-8")
            with self.assertRaises(TranscriptFormatError):
                SimulatedTranscriptSource.from_file(path)


class PipelineTests(unittest.TestCase):
    def segments(self):
        return list(SimulatedTranscriptSource.from_file(EXAMPLE).segments())

    def test_deterministic_only(self):
        results = ConsultationPipeline.from_settings(Settings()).run(self.segments())
        self.assertEqual([r.selected for r in results], [False, True, True, False])
        self.assertTrue(all(r.decision is None for r in results))

    def test_stream_matches_batch(self):
        batch = ConsultationPipeline.from_settings(Settings()).run(self.segments())
        stream = list(ConsultationPipeline.from_settings(Settings()).stream(self.segments()))
        self.assertEqual([r.block.text for r in batch], [r.block.text for r in stream])

    def test_llm_called_only_for_selected_blocks(self):
        relevance_llm = FakeLLM(
            {"relevante": True, "motivo": "sintomas", "necessita_evidencias": False},
            {"relevante": False, "motivo": "sem informação nova"},
        )
        insight_llm = FakeLLM(
            {"relatos": [{"conteudo": "Náusea pela manhã", "trecho": "náusea, principalmente de manhã"}],
             "inferencias": [], "incertezas": [], "evidencias_insuficientes": True}
        )
        pipeline = ConsultationPipeline.from_settings(
            Settings(),
            relevance=RelevanceClassifier(relevance_llm),
            insights=InsightGenerator(insight_llm),
        )
        results = pipeline.run(self.segments())
        self.assertEqual(len(relevance_llm.calls), 2)  # apenas blocos selecionados
        self.assertEqual(len(insight_llm.calls), 1)  # apenas o bloco relevante
        self.assertIsNotNone(results[1].insight)
        self.assertIsNone(results[2].insight)
        json.dumps([r.to_dict() for r in results], ensure_ascii=False)  # serializável


class CardiologyExampleTests(unittest.TestCase):
    """Cenário fictício de cardiologia (escopo clínico atual do projeto)."""

    def setUp(self):
        segments = list(SimulatedTranscriptSource.from_file(EXAMPLE_CARDIO).segments())
        self.results = ConsultationPipeline.from_settings(Settings()).run(segments)

    def test_selection(self):
        self.assertEqual([r.selected for r in self.results], [False, True, True, True])

    def test_cardiology_keywords_detected(self):
        found = self.results[1].block.keywords
        self.assertIn("aperto no peito", found["sintomas"])
        self.assertIn("infarto", self.results[2].block.keywords["historico"])


if __name__ == "__main__":
    unittest.main()
