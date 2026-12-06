"""faster-whisper speech-to-text adapter."""

from collections.abc import Callable
import logging
from typing import Any

import numpy as np

from app.models import AudioData, SpeechToTextResult

LOGGER = logging.getLogger("visionguide.speech.faster_whisper")


class FasterWhisperError(RuntimeError):
    """Base error for faster-whisper failures."""


class STTBackendError(FasterWhisperError):
    """Raised when the Whisper model cannot load or run."""


class STTTranscriptionError(FasterWhisperError):
    """Raised when transcription produces no usable text."""


class STTAudioFormatError(FasterWhisperError, ValueError):
    """Raised when audio is not supported by the faster-whisper adapter."""


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _resolve_compute_type(compute_type: str, device: str) -> str:
    if compute_type != "auto":
        return compute_type
    return "float16" if device == "cuda" else "int8"


class FasterWhisperSTTAdapter:
    """Reusable provider adapter that converts PCM audio to text."""

    def __init__(
        self,
        model_size: str = "base.en",
        device: str = "auto",
        compute_type: str = "auto",
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        if not model_size.strip():
            raise ValueError("model_size must not be empty")
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError(f"unsupported STT device: {device}")
        if compute_type not in {
            "auto",
            "int8",
            "int8_float16",
            "float16",
            "float32",
        }:
            raise ValueError(f"unsupported STT compute type: {compute_type}")
        self.model_size = model_size
        self.device = _resolve_device(device)
        self.compute_type = _resolve_compute_type(compute_type, self.device)
        factory = model_factory or self._default_model_factory
        try:
            self._model = factory(
                model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
        except Exception as error:
            raise STTBackendError("faster-whisper model failed to load") from error

    @staticmethod
    def _default_model_factory(model_size: str, **kwargs: Any) -> Any:
        from faster_whisper import WhisperModel

        return WhisperModel(model_size, **kwargs)

    def transcribe(self, audio: AudioData) -> SpeechToTextResult:
        """Transcribe validated PCM audio and return a shared result model."""
        if not isinstance(audio, AudioData):
            raise STTAudioFormatError("audio must be an AudioData instance")
        if audio.sample_rate != 16000:
            raise STTAudioFormatError(
                "faster-whisper requires audio at a 16000 Hz sample rate"
            )
        if audio.channels != 1:
            raise STTAudioFormatError(
                "faster-whisper requires mono audio with one channel"
            )
        if not audio.samples:
            raise STTAudioFormatError("faster-whisper requires non-empty audio")
        if len(audio.samples) % 2 != 0:
            raise STTAudioFormatError(
                "faster-whisper requires complete signed 16-bit PCM samples"
            )
        samples = np.frombuffer(audio.samples, dtype="<i2").astype(np.float32) / 32768.0
        try:
            segments, info = self._model.transcribe(
                samples,
                language="en",
                beam_size=5,
            )
            text = " ".join(segment.text.strip() for segment in segments).strip()
        except Exception as error:
            raise STTBackendError("faster-whisper transcription failed") from error
        if not text:
            raise STTTranscriptionError("faster-whisper returned blank transcription")
        LOGGER.info("STT transcription completed: text=%r", text)
        language = getattr(info, "language", None)
        return SpeechToTextResult(text=text, language=language)
