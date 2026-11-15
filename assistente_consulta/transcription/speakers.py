"""Identificação de interlocutores (diarização) e atribuição de falantes.

Tecnologia definida na stack do Projeto de Pesquisa: pyannote.audio, com
pipeline executado localmente. Os pesos do modelo são distribuídos no Hugging
Face sob termos de uso: é preciso aceitá-los na página do modelo e informar um
token de acesso pela variável de ambiente ``HF_TOKEN`` (apenas para o
download; a inferência é local).

Na transcrição contínua cada fragmento é diarizado separadamente e o pyannote
rotula os falantes de forma local ao fragmento ("SPEAKER_00" pode ser pessoas
diferentes em fragmentos diferentes). O ``SpeakerRegistry`` resolve isso
comparando o embedding de voz de cada falante local com os falantes já
conhecidos na consulta (similaridade de cosseno), produzindo rótulos globais
estáveis: FALANTE_1, FALANTE_2, ...
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

from ..audio.base import SAMPLE_RATE, AudioChunk
from ..models import UNKNOWN_SPEAKER, TranscriptSegment
from .stt import RecognizedSegment, RecognizedWord

DEFAULT_DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"


class DiarizationError(RuntimeError):
    pass


@dataclass(frozen=True)
class SpeakerTurn:
    start: float
    end: float
    speaker: str


@runtime_checkable
class Diarizer(Protocol):
    def diarize(self, chunk: AudioChunk) -> list[SpeakerTurn]:
        """Turnos de fala com rótulos GLOBAIS e tempos absolutos."""
        ...


# --------------------------------------------------------------------------
# Rótulos globais entre fragmentos
# --------------------------------------------------------------------------
class SpeakerRegistry:
    def __init__(self, similarity_threshold: float = 0.5, prefix: str = "FALANTE_"):
        self.similarity_threshold = similarity_threshold
        self.prefix = prefix
        self._centroids: list = []  # numpy arrays normalizados
        self._counts: list[int] = []

    @property
    def speakers(self) -> list[str]:
        return [f"{self.prefix}{i + 1}" for i in range(len(self._centroids))]

    def resolve(self, local_labels: Sequence[str], embeddings) -> dict[str, str]:
        """Mapeia rótulos locais de um fragmento para rótulos globais.

        Cada falante local é associado ao falante global mais similar (sem
        repetir o mesmo global no fragmento); se nenhum superar o limiar,
        um novo falante global é criado.
        """
        import numpy as np  # noqa: PLC0415

        mapping: dict[str, str] = {}
        used: set[int] = set()
        vectors = [_normalize(np.asarray(e, dtype=np.float64)) for e in embeddings]
        # Associa primeiro os pares mais similares (atribuição gulosa).
        candidates = []
        for li, vec in enumerate(vectors):
            if vec is None:
                continue
            for gi, centroid in enumerate(self._centroids):
                candidates.append((float(vec @ centroid), li, gi))
        assigned_local: set[int] = set()
        for sim, li, gi in sorted(candidates, reverse=True):
            if sim < self.similarity_threshold or li in assigned_local or gi in used:
                continue
            mapping[local_labels[li]] = self._update(gi, vectors[li])
            assigned_local.add(li)
            used.add(gi)
        for li, label in enumerate(local_labels):
            if li in assigned_local:
                continue
            if vectors[li] is None:
                mapping[label] = UNKNOWN_SPEAKER
                continue
            self._centroids.append(vectors[li])
            self._counts.append(1)
            mapping[label] = f"{self.prefix}{len(self._centroids)}"
        return mapping

    def _update(self, gi: int, vec) -> str:
        n = self._counts[gi]
        self._centroids[gi] = _normalize(self._centroids[gi] * n + vec)
        self._counts[gi] = n + 1
        return f"{self.prefix}{gi + 1}"


def _normalize(vec):
    import numpy as np  # noqa: PLC0415

    if vec is None or not np.all(np.isfinite(vec)):
        return None
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else None


# --------------------------------------------------------------------------
# pyannote.audio
# --------------------------------------------------------------------------
class PyannoteDiarizer:
    def __init__(
        self,
        model: str = DEFAULT_DIARIZATION_MODEL,
        token: str | None = None,
        *,
        registry: SpeakerRegistry | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ):
        try:
            import torch  # noqa: PLC0415
            from pyannote.audio import Pipeline  # noqa: PLC0415
        except ImportError as exc:
            raise DiarizationError(
                "pyannote.audio não instalado. Instale: pip install -e .[diarizacao]"
            ) from exc
        try:
            pipeline = Pipeline.from_pretrained(model, token=token)
        except Exception as exc:
            raise DiarizationError(
                f"Não foi possível carregar '{model}'. Aceite os termos do modelo no "
                f"Hugging Face e defina HF_TOKEN. Detalhe: {exc}"
            ) from exc
        if pipeline is None:
            raise DiarizationError(
                f"Acesso negado a '{model}'. Aceite os termos no Hugging Face e defina HF_TOKEN."
            )
        self._torch = torch
        self._pipeline = pipeline
        self.registry = registry or SpeakerRegistry()
        self.min_speakers = min_speakers
        self.max_speakers = max_speakers

    def diarize(self, chunk: AudioChunk) -> list[SpeakerTurn]:
        waveform = self._torch.from_numpy(chunk.samples).unsqueeze(0)
        try:
            output = self._pipeline(
                {"waveform": waveform, "sample_rate": SAMPLE_RATE},
                min_speakers=self.min_speakers,
                max_speakers=self.max_speakers,
            )
        except Exception as exc:
            raise DiarizationError(f"Falha na diarização: {exc}") from exc
        annotation = getattr(output, "exclusive_speaker_diarization", output)
        labels = list(output.speaker_diarization.labels()) if hasattr(output, "speaker_diarization") else []
        embeddings = getattr(output, "speaker_embeddings", None)
        if labels and embeddings is not None and len(embeddings) == len(labels):
            mapping = self.registry.resolve(labels, embeddings)
        else:
            mapping = {}
        return [
            SpeakerTurn(chunk.start + seg.start, chunk.start + seg.end, mapping.get(label, UNKNOWN_SPEAKER))
            for seg, _, label in annotation.itertracks(yield_label=True)
        ]


# --------------------------------------------------------------------------
# Atribuição de falantes às palavras/segmentos reconhecidos
# --------------------------------------------------------------------------
def _speaker_for(start: float, end: float, turns: Sequence[SpeakerTurn], tolerance: float = 0.5) -> str:
    best, best_overlap = UNKNOWN_SPEAKER, 0.0
    for t in turns:
        overlap = min(end, t.end) - max(start, t.start)
        if overlap > best_overlap:
            best, best_overlap = t.speaker, overlap
    if best_overlap > 0:
        return best
    # Palavra fora de qualquer turno (ex.: borda): usa o turno mais próximo.
    mid = (start + end) / 2
    nearest = min(turns, key=lambda t: min(abs(mid - t.start), abs(mid - t.end)), default=None)
    if nearest and min(abs(mid - nearest.start), abs(mid - nearest.end)) <= tolerance:
        return nearest.speaker
    return UNKNOWN_SPEAKER


def assign_speakers(
    segments: Sequence[RecognizedSegment], turns: Sequence[SpeakerTurn]
) -> list[TranscriptSegment]:
    """Converte segmentos do STT em ``TranscriptSegment`` com falante.

    Com marcação temporal por palavra, um segmento do STT que contenha falas de
    pessoas diferentes é dividido nas trocas de falante. Sem diarização, o
    falante fica como ``UNKNOWN_SPEAKER`` (CSU03 A3).
    """
    out: list[TranscriptSegment] = []
    for seg in segments:
        if not turns:
            out.append(_to_transcript(seg, UNKNOWN_SPEAKER, seg.start, seg.end, seg.text))
            continue
        if not seg.words:
            out.append(_to_transcript(seg, _speaker_for(seg.start, seg.end, turns), seg.start, seg.end, seg.text))
            continue
        group: list[RecognizedWord] = []
        group_speaker = None
        for word in seg.words:
            speaker = _speaker_for(word.start, word.end, turns)
            if group and speaker != group_speaker:
                out.append(_from_words(seg, group_speaker, group))
                group = []
            group.append(word)
            group_speaker = speaker
        if group:
            out.append(_from_words(seg, group_speaker, group))
    return out


def _from_words(seg: RecognizedSegment, speaker: str, words: list[RecognizedWord]) -> TranscriptSegment:
    text = " ".join(w.text for w in words)
    return _to_transcript(seg, speaker, words[0].start, words[-1].end, text)


def _to_transcript(seg: RecognizedSegment, speaker: str, start: float, end: float, text: str) -> TranscriptSegment:
    return TranscriptSegment(
        speaker=speaker,
        start=round(start, 3),
        end=round(max(end, start), 3),
        text=text.strip(),
        confidence=seg.confidence,
        uncertain=seg.uncertain,
    )
