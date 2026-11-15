"""Interface do módulo de transcrição de fala (STT).

O Projeto de Pesquisa prevê STT local com suporte a múltiplos interlocutores
(etapas (a) e (b) de "Materiais e Métodos"; cronograma 11/26 e 12/26). A
tecnologia de STT e de captura de áudio ainda é objeto da etapa de seleção de
tecnologias (10/26) e, por isso, NÃO é fixada aqui: qualquer motor deve apenas
produzir ``TranscriptSegment`` com interlocutor e marcação temporal.
"""

from __future__ import annotations

from typing import Iterator, Protocol, runtime_checkable

from ..models import TranscriptSegment


@runtime_checkable
class TranscriptSource(Protocol):
    """Fonte de segmentos transcritos, em ordem temporal.

    Implementações futuras (motor STT local com diarização) devem emitir os
    segmentos à medida que forem reconhecidos, permitindo processamento
    contínuo pelo restante do pipeline.
    """

    def segments(self) -> Iterator[TranscriptSegment]:
        ...
