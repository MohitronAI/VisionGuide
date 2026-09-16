from dataclasses import dataclass


@dataclass(frozen=True)
class AudioData:
    """Mono PCM audio suitable for speech-to-text processing."""

    samples: bytes
    sample_rate: int
    channels: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.samples, bytes) or not self.samples:
            raise ValueError("audio samples must be non-empty PCM bytes")
        if self.sample_rate <= 0:
            raise ValueError("audio sample rate must be positive")
        if self.channels <= 0:
            raise ValueError("audio channel count must be positive")
        if len(self.samples) % (2 * self.channels) != 0:
            raise ValueError("audio samples must contain complete 16-bit frames")

    @property
    def duration_seconds(self) -> float:
        """Return the duration represented by the PCM payload."""
        return len(self.samples) / (2 * self.channels * self.sample_rate)


@dataclass(frozen=True)
class InputDevice:
    """Description of an available audio input device."""

    index: int
    name: str
    channels: int


@dataclass(frozen=True)
class SpeechToTextResult:
    """Provider-independent speech transcription result."""

    text: str
    language: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("transcription text must not be blank")
        object.__setattr__(self, "text", self.text.strip())
