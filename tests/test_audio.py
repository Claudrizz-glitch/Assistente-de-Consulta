"""Testes da captura/fragmentação de áudio. Requerem numpy (e PyAV para arquivos)."""

import contextlib
import importlib.util
import io
import signal
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_AV = importlib.util.find_spec("av") is not None

if HAS_NUMPY:
    import numpy as np

    from assistente_consulta.audio import SAMPLE_RATE
    from assistente_consulta.audio.chunking import ChunkingConfig, SilenceChunker


def tone(seconds, amp=0.3):
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds):
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


@unittest.skipUnless(HAS_NUMPY, "numpy não instalado")
class SilenceChunkerTests(unittest.TestCase):
    def config(self):
        return ChunkingConfig(min_seconds=2.0, max_seconds=6.0, silence_seconds=0.4)

    def test_cuts_inside_silence_after_min_duration(self):
        chunker = SilenceChunker(self.config())
        chunks = chunker.feed(np.concatenate([tone(3), silence(1), tone(1)]))
        self.assertEqual(len(chunks), 1)
        self.assertGreater(chunks[0].duration, 3.0)
        self.assertLess(chunks[0].duration, 4.0)
        rest = chunker.flush()
        self.assertAlmostEqual(rest[0].start, chunks[0].end, places=6)

    def test_chunks_never_shorter_than_min_except_last(self):
        chunker = SilenceChunker(self.config())
        chunks = chunker.feed(silence(9)) + chunker.flush()
        self.assertTrue(all(c.duration >= 2.0 for c in chunks[:-1]))

    def test_ignores_silence_before_min_duration(self):
        chunks = SilenceChunker(self.config()).feed(np.concatenate([tone(0.5), silence(1), tone(1)]))
        self.assertEqual(chunks, [])

    def test_forced_cut_at_max_duration(self):
        chunks = SilenceChunker(self.config()).feed(tone(13))
        self.assertEqual([round(c.duration, 3) for c in chunks], [6.0, 6.0])
        self.assertEqual([c.start for c in chunks], [0.0, 6.0])

    def test_incremental_feed_matches_single_feed(self):
        audio = np.concatenate([tone(3), silence(1), tone(3), silence(1), tone(2)])
        a = SilenceChunker(self.config())
        whole = a.feed(audio) + a.flush()
        b = SilenceChunker(self.config())
        parts = []
        for i in range(0, len(audio), 1600):
            parts += b.feed(audio[i : i + 1600])
        parts += b.flush()
        self.assertEqual([c.start for c in whole], [c.start for c in parts])

    def test_clipping_warning(self):
        chunks = SilenceChunker(self.config()).feed(np.ones(int(7 * SAMPLE_RATE), dtype=np.float32))
        self.assertTrue(chunks[0].warnings)

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            ChunkingConfig(min_seconds=1, max_seconds=0.5)


@unittest.skipUnless(HAS_NUMPY, "numpy não instalado")
class DshowParsingTests(unittest.TestCase):
    def test_parses_audio_devices_only(self):
        from assistente_consulta.audio.pyav_source import parse_dshow_device_list

        text = (
            '"Integrated Camera" (video)\n  Alternative name "@device_pnp_x"\n'
            '"Microfone (Exemplo(R) Audio)" (audio)\n  Alternative name "@device_cm_y"\n'
        )
        self.assertEqual(parse_dshow_device_list(text), ["Microfone (Exemplo(R) Audio)"])


@unittest.skipUnless(HAS_NUMPY and HAS_AV, "numpy/PyAV não instalados")
class FileAudioSourceTests(unittest.TestCase):
    def test_decodes_resamples_and_chunks(self):
        from assistente_consulta.audio.pyav_source import FileAudioSource

        audio = np.concatenate([tone(3), silence(1), tone(2)])
        stereo_44k = np.repeat(np.interp(np.linspace(0, len(audio), int(len(audio) * 44100 / SAMPLE_RATE)),
                                         np.arange(len(audio)), audio)[:, None], 2, axis=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.wav"
            with wave.open(str(path), "wb") as w:
                w.setnchannels(2)
                w.setsampwidth(2)
                w.setframerate(44100)
                w.writeframes((stereo_44k * 32767).astype("<i2").tobytes())
            cfg = ChunkingConfig(min_seconds=2.0, max_seconds=6.0, silence_seconds=0.4)
            chunks = list(FileAudioSource(str(path), cfg).chunks())
        self.assertEqual(len(chunks), 2)
        total = sum(c.duration for c in chunks)
        self.assertAlmostEqual(total, 6.0, delta=0.05)
        self.assertEqual(chunks[0].samples.dtype, np.float32)

    def test_missing_file_raises_capture_error(self):
        from assistente_consulta.audio import AudioCaptureError
        from assistente_consulta.audio.pyav_source import FileAudioSource

        with self.assertRaises(AudioCaptureError):
            list(FileAudioSource("nao_existe.wav").chunks())


@unittest.skipUnless(HAS_NUMPY and HAS_AV, "numpy/PyAV não instalados")
class CtrlCTests(unittest.TestCase):
    def test_first_ctrl_c_keeps_buffered_audio(self):
        """Regressão: Ctrl+C descartava o áudio ainda não fragmentado."""
        from assistente_consulta.audio import pyav_source
        from assistente_consulta.cli import _graceful_interrupt

        def microfone_falso(container, stop=None):
            for second in range(10):
                if stop.is_set():
                    return
                yield tone(1)
                if second == 2:  # usuário aperta Ctrl+C após 3 s de fala
                    signal.raise_signal(signal.SIGINT)

        class Fonte(pyav_source.FileAudioSource):
            def _open(self):
                return mock.Mock()

        source = Fonte("ignorado")
        previous = signal.getsignal(signal.SIGINT)
        with mock.patch.object(pyav_source, "_decode", microfone_falso):
            with contextlib.redirect_stderr(io.StringIO()), _graceful_interrupt(source):
                chunks = list(source.chunks())
        self.assertEqual(len(chunks), 1)
        self.assertAlmostEqual(chunks[0].duration, 3.0, delta=0.01)
        self.assertIs(signal.getsignal(signal.SIGINT), previous)


if __name__ == "__main__":
    unittest.main()
