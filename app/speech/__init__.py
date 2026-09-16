"""Speech adapters."""

from .faster_whisper_engine import (
    FasterWhisperError,
    FasterWhisperSTTAdapter,
    STTAudioFormatError,
    STTBackendError,
    STTTranscriptionError,
)
from .windows_sapi_engine import (
    TTSAudioFormatError,
    TTSBackendError,
    TTSInputError,
    TextToSpeechError,
    WindowsSAPITextToSpeech,
)

__all__ = [
    "FasterWhisperError",
    "FasterWhisperSTTAdapter",
    "STTAudioFormatError",
    "STTBackendError",
    "STTTranscriptionError",
    "TTSAudioFormatError",
    "TTSBackendError",
    "TTSInputError",
    "TextToSpeechError",
    "WindowsSAPITextToSpeech",
]
