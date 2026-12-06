"""sounddevice-backed laptop microphone adapter."""

from collections.abc import Callable
import logging
from time import perf_counter
from typing import Any

import numpy as np
import sounddevice as sd

from app.models import AudioData, InputDevice

LOGGER = logging.getLogger("visionguide.platform.laptop.microphone")


class MicrophoneError(RuntimeError):
    """Base error for laptop microphone failures."""


class MicrophoneNotStartedError(MicrophoneError):
    """Raised when audio is requested before the microphone is started."""


class MicrophoneCaptureError(MicrophoneError):
    """Raised when audio capture fails."""


class LaptopMicrophone:
    """Capture mono 16-bit PCM audio from a Windows input device."""

    def __init__(
        self,
        device: int | str | None = None,
        sample_rate: int = 16000,
        channels: int = 1,
        capture_backend: Any = sd,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if channels != 1:
            raise ValueError("channels must be 1 for speech input")
        self.device = device
        self.sample_rate = sample_rate
        self.channels = channels
        self._backend = capture_backend
        self._device_index: int | None = None
        self._started = False

    @staticmethod
    def list_input_devices(backend: Any = sd) -> tuple[InputDevice, ...]:
        """Return input-capable devices exposed by the audio backend."""
        devices = backend.query_devices()
        return tuple(
            InputDevice(index=index, name=str(info["name"]), channels=int(info["max_input_channels"]))
            for index, info in enumerate(devices)
            if int(info["max_input_channels"]) > 0
        )

    def start(self) -> None:
        """Validate and select the requested/default input device."""
        if self._started:
            return
        try:
            if self.device is None:
                info = self._backend.query_devices(kind="input")
                self._device_index = int(info["index"])
            else:
                info = self._backend.query_devices(self.device, "input")
                self._device_index = int(info["index"])
            if int(info["max_input_channels"]) < self.channels:
                raise MicrophoneError(
                    f"microphone device {info['name']!r} has insufficient input channels"
                )
        except MicrophoneError:
            raise
        except Exception as error:
            raise MicrophoneError(
                f"microphone device {self.device!r} is unavailable"
            ) from error
        self._started = True
        LOGGER.info(
            "microphone started: device=%s (index=%s)",
            info["name"],
            self._device_index,
        )

    def capture_audio(self, duration_seconds: float = 3.0) -> AudioData:
        """Capture a blocking mono PCM recording of the requested duration."""
        if not self._started or self._device_index is None:
            raise MicrophoneNotStartedError(
                "cannot capture audio before the laptop microphone is started"
            )
        if duration_seconds <= 0:
            raise ValueError("duration_seconds must be positive")
        frames = round(duration_seconds * self.sample_rate)
        capture_started = perf_counter()
        LOGGER.info(
            "microphone capture started: expected_duration=%.3fs, frames=%s",
            duration_seconds,
            frames,
        )
        try:
            recording = self._backend.rec(
                frames,
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="float32",
                device=self._device_index,
            )
            self._backend.wait()
        except Exception as error:
            raise MicrophoneCaptureError("laptop microphone capture failed") from error
        if not isinstance(recording, np.ndarray) or recording.size == 0:
            raise MicrophoneCaptureError("laptop microphone returned no audio samples")
        clipped = np.clip(recording.reshape(-1), -1.0, 1.0)
        rms_level = float(np.sqrt(np.mean(np.square(clipped)))) if clipped.size else 0.0
        peak_level = float(np.max(np.abs(clipped))) if clipped.size else 0.0
        actual_duration = perf_counter() - capture_started
        LOGGER.info(
            "microphone capture completed: actual_duration=%.3fs, "
            "expected_duration=%.3fs, rms=%.6f, peak=%.6f, low_or_silent=%s",
            actual_duration,
            duration_seconds,
            rms_level,
            peak_level,
            rms_level < 0.01,
        )
        pcm = (clipped * 32767).astype("<i2").tobytes()
        try:
            return AudioData(pcm, self.sample_rate, self.channels)
        except ValueError as error:
            raise MicrophoneCaptureError("laptop microphone returned invalid audio") from error

    def stop(self) -> None:
        """Stop the adapter; sounddevice recordings are released after wait()."""
        self._started = False
        self._device_index = None
        LOGGER.info("laptop microphone stopped")
