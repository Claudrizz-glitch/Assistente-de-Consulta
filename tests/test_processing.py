import unittest

from assistente_consulta.processing import (
    BlockBuilder,
    KeywordDetector,
    SegmentationConfig,
    SelectionConfig,
    SelectionPolicy,
    TextCleaner,
)
from assistente_consulta.processing.selection import SKIP_DUPLICATE, SKIP_NO_KEYWORD, SKIP_TOO_SHORT

from .helpers import block, seg


class TextCleanerTests(unittest.TestCase):
    def setUp(self):
        self.cleaner = TextCleaner()

    def test_removes_fillers_and_ellipsis(self):
        self.assertEqual(self.cleaner.clean_text("Hum, ééé... eu tenho febre"), "eu tenho febre")

    def test_removes_immediate_repetitions(self):
        self.assertEqual(self.cleaner.clean_text("uma dor dor de cabeça"), "uma dor de cabeça")
        self.assertEqual(self.cleaner.clean_text("eu tenho eu tenho tosse"), "eu tenho tosse")
        self.assertEqual(self.cleaner.clean_text("uma dor-dor de cabeça"), "uma dor de cabeça")
        self.assertEqual(self.cleaner.clean_text("guarda-chuva"), "guarda-chuva")

    def test_does_not_remove_meaningful_words(self):
        text = "A humidade piorou a tosse."
        self.assertEqual(self.cleaner.clean_text(text), text)

    def test_merges_fragments_of_same_speaker(self):
        out = self.cleaner.clean_segments(
            [
                seg("P", 0.0, 1.0, "estou com dor"),
                seg("P", 1.3, 2.0, "no peito."),
                seg("M", 2.2, 3.0, "Desde quando?"),
            ]
        )
        self.assertEqual([s.text for s in out], ["estou com dor no peito.", "Desde quando?"])
        self.assertEqual((out[0].start, out[0].end), (0.0, 2.0))

    def test_does_not_merge_after_terminal_punctuation_or_long_pause(self):
        out = self.cleaner.clean_segments(
            [seg("P", 0, 1, "Tenho tosse."), seg("P", 1.2, 2, "E febre"), seg("P", 5, 6, "à noite")]
        )
        self.assertEqual(len(out), 3)

    def test_drops_segments_with_only_noise(self):
        self.assertEqual(self.cleaner.clean_segments([seg("P", 0, 1, "hum... ééé")]), [])


class KeywordDetectorTests(unittest.TestCase):
    def test_accent_and_case_insensitive(self):
        det = KeywordDetector({"sintomas": ["náusea", "falta de ar"]})
        self.assertEqual(det.detect("Sinto NAUSEA e falta  de ar"), {"sintomas": ["náusea", "falta de ar"]})

    def test_whole_word_only(self):
        det = KeywordDetector({"sintomas": ["dor"]})
        self.assertEqual(det.detect("o doutor chegou"), {})

    def test_default_lexicon_loads(self):
        self.assertIn("sintomas", KeywordDetector.default().detect("tenho febre"))

    def test_empty_lexicon_rejected(self):
        with self.assertRaises(ValueError):
            KeywordDetector({})


class BlockBuilderTests(unittest.TestCase):
    def test_closes_on_pause(self):
        builder = BlockBuilder(SegmentationConfig(pause_threshold=2.0))
        blocks = builder.build([seg("M", 0, 1, "a"), seg("P", 1.5, 2, "b"), seg("M", 5, 6, "c")])
        self.assertEqual([len(b.segments) for b in blocks], [2, 1])
        self.assertEqual([b.closed_by for b in blocks], ["pausa", "fim_da_transcricao"])

    def test_closes_on_size(self):
        builder = BlockBuilder(SegmentationConfig(max_chars=15))
        blocks = builder.build([seg("M", 0, 1, "0123456789"), seg("P", 1.1, 2, "0123456789")])
        self.assertEqual(blocks[0].closed_by, "tamanho")

    def test_closes_on_time(self):
        builder = BlockBuilder(SegmentationConfig(max_duration=10, pause_threshold=100))
        blocks = builder.build([seg("M", 0, 6, "a"), seg("P", 7, 12, "b")])
        self.assertEqual(blocks[0].closed_by, "tempo")

    def test_annotates_keywords_and_indexes(self):
        builder = BlockBuilder(keyword_detector=KeywordDetector({"s": ["febre"]}))
        blocks = builder.build([seg("P", 0, 1, "Tive febre"), seg("P", 10, 11, "Obrigado")])
        self.assertEqual([b.index for b in blocks], [0, 1])
        self.assertTrue(blocks[0].has_keywords)
        self.assertFalse(blocks[1].has_keywords)


class SelectionPolicyTests(unittest.TestCase):
    def test_requires_keyword(self):
        res = SelectionPolicy().evaluate(block("Bom dia, tudo bem com o senhor hoje?"))
        self.assertEqual((res.selected, res.reason), (False, SKIP_NO_KEYWORD))

    def test_min_chars(self):
        res = SelectionPolicy(SelectionConfig(min_chars=50)).evaluate(block("febre", keywords={"s": ["febre"]}))
        self.assertEqual(res.reason, SKIP_TOO_SHORT)

    def test_duplicate_not_resent(self):
        policy = SelectionPolicy()
        kw = {"s": ["febre"]}
        self.assertTrue(policy.evaluate(block("Tenho febre desde ontem à noite", keywords=kw)).selected)
        res = policy.evaluate(block("tenho  FEBRE desde ontem a noite", index=1, keywords=kw))
        self.assertEqual(res.reason, SKIP_DUPLICATE)

    def test_context_includes_previous_blocks(self):
        policy = SelectionPolicy(SelectionConfig(context_blocks=1))
        first = block("Bom dia, doutor, tudo bem por aqui")
        policy.evaluate(first)
        res = policy.evaluate(block("Estou com tosse há uma semana", index=1, keywords={"s": ["tosse"]}))
        self.assertEqual(res.context, (first,))


if __name__ == "__main__":
    unittest.main()
