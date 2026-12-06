"""sounddevice-backed laptop audio output adapter."""

import logging
from typing import Any

import numpy as np
import sounddevice as sd

LOGGER_NAME = "visionguide.platform.laptop.audio"
LOGGER = logging.getLogger(LOGGER_NAME)


class LaptopAudioOutput:
    """Play mono or multi-channel signed 16-bit PCM through sounddevice."""

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        output_backend: Any = sd,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if channels <= 0:
            raise ValueError("channels must be positive")
        self.sample_rate = sample_rate
        self.channels = channels
        self._backend = output_backend

    def start(self) -> None:
        """Validate that the output backend is available."""
        info = self._backend.query_devices(kind="output")
        LOGGER.info("audio output started: device=%s", info.get("name", "unknown"))

    def set_format(self, sample_rate: int, channels: int) -> None:
        """Update playback format for the next PCM payload."""
        if sample_rate <= 0 or channels <= 0:
            raise ValueError("audio format values must be positive")
        self.sample_rate = sample_rate
        self.channels = channels

    def play(self, audio_data: bytes) -> None:
        """Play signed little-endian 16-bit PCM bytes synchronously."""
        if not isinstance(audio_data, bytes) or not audio_data:
            raise ValueError("audio_data must be non-empty PCM bytes")
        samples = np.frombuffer(audio_data, dtype="<i2")
        expected = samples.size % self.channels
        if expected:
            raise ValueError("audio_data does not contain complete channel frames")
        reshaped = samples.reshape(-1, self.channels) if self.channels > 1 else samples
        LOGGER.info(
            "audio playback started: duration=%.3fs, sample_rate=%s, channels=%s",
            samples.size / (self.channels * self.sample_rate),
            self.sample_rate,
            self.channels,
        )
        self._backend.play(reshaped, samplerate=self.sample_rate, blocking=True)
        LOGGER.info("audio playback completed")

    def stop(self) -> None:
        """Stop any active playback."""
        self._backend.stop()
