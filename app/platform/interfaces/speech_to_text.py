from typing import Protocol, runtime_checkable

from app.models import AudioData, SpeechToTextResult


@runtime_checkable
class SpeechToText(Protocol):
    """Provider-independent contract for converting audio into text."""

    def transcribe(self, audio: AudioData) -> SpeechToTextResult:
        ...
