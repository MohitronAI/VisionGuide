from typing import Protocol, runtime_checkable

from app.models import AudioData


@runtime_checkable
class TextToSpeech(Protocol):
    """Provider-independent contract for converting text into audio."""

    def synthesize(self, text: str) -> AudioData:
        ...
