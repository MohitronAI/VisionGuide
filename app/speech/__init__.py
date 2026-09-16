"""Speech input adapters."""

from .faster_whisper_engine import (
    FasterWhisperError,
    FasterWhisperSTTAdapter,
    STTAudioFormatError,
    STTBackendError,
    STTTranscriptionError,
)

__all__ = [
    "FasterWhisperError",
    "FasterWhisperSTTAdapter",
    "STTAudioFormatError",
    "STTBackendError",
    "STTTranscriptionError",
]
