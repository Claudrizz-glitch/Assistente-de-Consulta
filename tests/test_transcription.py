"""Testes da atribuição de falantes e da transcrição contínua (sem modelos reais)."""

import importlib.util
import unittest

from assistente_consulta.audio import AudioChunk
from assistente_consulta.models import UNKNOWN_SPEAKER
from assistente_consulta.transcription.speakers import (
    DiarizationError,
    SpeakerRegistry,
    SpeakerTurn,
    assign_speakers,
)
from assistente_consulta.transcription.streaming import StreamingTranscriptSource, transcript_to_dict
from assistente_consulta.transcription.stt import RecognizedSegment, RecognizedWord, TranscriptionError

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def words(*items):
    return tuple(RecognizedWord(s, e, t) for s, e, t in items)


SEG = RecognizedSegment(
    10.0, 14.0, "Tem febre? Não, febre não.", confidence=0.8,
    words=words((10.0, 10.4, "Tem"), (10.4, 11.0, "febre?"), (12.0, 12.5, "Não,"),
                (12.5, 13.0, "febre"), (13.0, 14.0, "não.")),
)
TURNS = [SpeakerTurn(9.8, 11.2, "FALANTE_1"), SpeakerTurn(11.8, 14.1, "FALANTE_2")]


class AssignSpeakersTests(unittest.TestCase):
    def test_splits_segment_on_speaker_change(self):
        out = assign_speakers([SEG], TURNS)
        self.assertEqual([(s.speaker, s.text) for s in out],
                         [("FALANTE_1", "Tem febre?"), ("FALANTE_2", "Não, febre não.")])
        self.assertEqual((out[1].start, out[1].end), (12.0, 14.0))
        self.assertEqual(out[0].confidence, 0.8)

    def test_without_diarization_speaker_is_unknown(self):
        out = assign_speakers([SEG], [])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].speaker, UNKNOWN_SPEAKER)
        self.assertEqual(out[0].text, SEG.text)

    def test_segment_without_words_uses_overlap(self):
        seg = RecognizedSegment(12.0, 13.5, "Não.")
        self.assertEqual(assign_speakers([seg], TURNS)[0].speaker, "FALANTE_2")

    def test_word_outside_turns(self):
        seg = RecognizedSegment(20.0, 21.0, "Ok.", words=words((20.0, 21.0, "Ok.")))
        self.assertEqual(assign_speakers([seg], TURNS)[0].speaker, UNKNOWN_SPEAKER)
        near = RecognizedSegment(14.2, 14.5, "Sim.", words=words((14.2, 14.5, "Sim.")))
        self.assertEqual(assign_speakers([near], TURNS)[0].speaker, "FALANTE_2")

    def test_uncertain_flag_preserved(self):
        seg = RecognizedSegment(10.0, 11.0, "Tem", uncertain=True, words=words((10.0, 11.0, "Tem")))
        self.assertTrue(assign_speakers([seg], TURNS)[0].uncertain)


@unittest.skipUnless(HAS_NUMPY, "numpy não instalado")
class SpeakerRegistryTests(unittest.TestCase):
    def test_labels_are_stable_across_chunks(self):
        reg = SpeakerRegistry(similarity_threshold=0.8)
        a, b = [1.0, 0.0, 0.1], [0.0, 1.0, 0.1]
        self.assertEqual(reg.resolve(["SPEAKER_00", "SPEAKER_01"], [a, b]),
                         {"SPEAKER_00": "FALANTE_1", "SPEAKER_01": "FALANTE_2"})
        # No fragmento seguinte, o pyannote inverte os rótulos locais.
        self.assertEqual(reg.resolve(["SPEAKER_00", "SPEAKER_01"], [[0.05, 0.98, 0.1], [0.97, 0.02, 0.1]]),
                         {"SPEAKER_00": "FALANTE_2", "SPEAKER_01": "FALANTE_1"})
        self.assertEqual(reg.speakers, ["FALANTE_1", "FALANTE_2"])

    def test_new_speaker_when_dissimilar(self):
        reg = SpeakerRegistry(similarity_threshold=0.8)
        reg.resolve(["S0"], [[1.0, 0.0, 0.0]])
        self.assertEqual(reg.resolve(["S0"], [[0.0, 0.0, 1.0]]), {"S0": "FALANTE_2"})

    def test_same_global_not_reused_within_chunk(self):
        reg = SpeakerRegistry(similarity_threshold=0.5)
        reg.resolve(["S0"], [[1.0, 0.0]])
        mapping = reg.resolve(["S0", "S1"], [[1.0, 0.0], [0.9, 0.1]])
        self.assertEqual(sorted(mapping.values()), ["FALANTE_1", "FALANTE_2"])

    def test_invalid_embedding_gives_unknown(self):
        reg = SpeakerRegistry()
        self.assertEqual(reg.resolve(["S0"], [[float("nan"), 0.0]]), {"S0": UNKNOWN_SPEAKER})


class _Chunks:
    def __init__(self, chunks):
        self._chunks = chunks
        self.closed = False

    def chunks(self):
        yield from self._chunks

    def close(self):
        self.closed = True


class _Recognizer:
    def __init__(self, results):
        self.results = list(results)

    def transcribe(self, chunk):
        r = self.results.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class _Diarizer:
    def __init__(self, result):
        self.result = result

    def diarize(self, chunk):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def chunk(start, duration, warnings=()):
    c = AudioChunk(samples=[0.0] * int(duration * 16000), start=start)
    c.warnings.extend(warnings)
    return c


class StreamingSourceTests(unittest.TestCase):
    def test_yields_segments_with_speakers(self):
        src = StreamingTranscriptSource(_Chunks([chunk(9.0, 6.0)]), _Recognizer([[SEG]]), _Diarizer(TURNS))
        out = list(src.segments())
        self.assertEqual([s.speaker for s in out], ["FALANTE_1", "FALANTE_2"])
        self.assertEqual(src.transcript, out)
        self.assertEqual(src.events, [])

    def test_stt_failure_records_gap_and_continues(self):
        events = []
        src = StreamingTranscriptSource(
            _Chunks([chunk(0, 5), chunk(9.0, 6.0)]),
            _Recognizer([TranscriptionError("falhou"), [SEG]]),
            on_event=events.append,
        )
        out = list(src.segments())
        self.assertEqual(len(out), 1)
        self.assertEqual(events[0].kind, "lacuna")
        self.assertEqual((events[0].start, events[0].end), (0, 5.0))

    def test_diarization_failure_keeps_text(self):
        src = StreamingTranscriptSource(
            _Chunks([chunk(9.0, 6.0)]), _Recognizer([[SEG]]), _Diarizer(DiarizationError("x"))
        )
        out = list(src.segments())
        self.assertEqual(out[0].speaker, UNKNOWN_SPEAKER)
        self.assertEqual(src.events[0].kind, "falante_indefinido")

    def test_quality_and_delay_events(self):
        ticks = iter([0.0, 30.0])
        src = StreamingTranscriptSource(
            _Chunks([chunk(0, 5, ["saturação"])]), _Recognizer([[]]), clock=lambda: next(ticks)
        )
        list(src.segments())
        self.assertEqual([e.kind for e in src.events], ["qualidade", "atraso"])

    def test_close_and_serialization(self):
        audio = _Chunks([chunk(9.0, 6.0)])
        src = StreamingTranscriptSource(audio, _Recognizer([[SEG]]))
        list(src.segments())
        src.close()
        self.assertTrue(audio.closed)
        data = transcript_to_dict(src.transcript)
        self.assertEqual(data["segmentos"][0]["interlocutor"], UNKNOWN_SPEAKER)

    def test_feeds_consultation_pipeline(self):
        from assistente_consulta.config import Settings
        from assistente_consulta.pipeline import ConsultationPipeline

        src = StreamingTranscriptSource(_Chunks([chunk(9.0, 6.0)]), _Recognizer([[SEG]]), _Diarizer(TURNS))
        results = list(ConsultationPipeline.from_settings(Settings()).stream(src.segments()))
        self.assertEqual(len(results), 1)
        self.assertIn("febre", results[0].block.keywords.get("sintomas", []))


if __name__ == "__main__":
    unittest.main()
