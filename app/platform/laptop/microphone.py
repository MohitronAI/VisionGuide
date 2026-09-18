"""sounddevice-backed laptop microphone adapter."""

from collections.abc import Callable
from enum import Enum
import logging
import math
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


class AdaptiveRecordingState(Enum):
    WAITING_FOR_SPEECH = "waiting_for_speech"
    SPEECH_ACTIVE = "speech_active"
    STOPPED = "stopped"
    MAX_DURATION_REACHED = "max_duration_reached"


class LaptopMicrophone:
    """Capture mono 16-bit PCM audio from a Windows input device."""

    def __init__(
        self,
        device: int | str | None = None,
        sample_rate: int = 16000,
        channels: int = 1,
        capture_backend: Any = sd,
        adaptive_listening_enabled: bool = False,
        vad_rms_threshold: float = 0.003,
        vad_onset_chunks: int = 3,
        vad_min_duration_seconds: float = 0.7,
        vad_trailing_silence_seconds: float = 0.7,
        vad_max_duration_seconds: float = 3.0,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if channels != 1:
            raise ValueError("channels must be 1 for speech input")
        if not isinstance(adaptive_listening_enabled, bool):
            raise TypeError("adaptive_listening_enabled must be a bool")
        if not math.isfinite(vad_rms_threshold) or vad_rms_threshold <= 0:
            raise ValueError("vad_rms_threshold must be positive")
        if vad_onset_chunks < 1:
            raise ValueError("vad_onset_chunks must be at least 1")
        if not math.isfinite(vad_min_duration_seconds) or vad_min_duration_seconds <= 0:
            raise ValueError("vad_min_duration_seconds must be positive")
        if (
            not math.isfinite(vad_trailing_silence_seconds)
            or vad_trailing_silence_seconds <= 0
        ):
            raise ValueError("vad_trailing_silence_seconds must be positive")
        if not math.isfinite(vad_max_duration_seconds) or vad_max_duration_seconds <= 0:
            raise ValueError("vad_max_duration_seconds must be positive")
        if vad_min_duration_seconds > vad_max_duration_seconds:
            raise ValueError("vad_min_duration_seconds must not exceed maximum duration")
        if vad_trailing_silence_seconds >= vad_max_duration_seconds:
            raise ValueError("vad trailing silence must be less than maximum duration")
        self.device = device
        self.sample_rate = sample_rate
        self.channels = channels
        self._backend = capture_backend
        self.adaptive_listening_enabled = adaptive_listening_enabled
        self.vad_rms_threshold = float(vad_rms_threshold)
        self.vad_onset_chunks = int(vad_onset_chunks)
        self.vad_min_duration_seconds = float(vad_min_duration_seconds)
        self.vad_trailing_silence_seconds = float(vad_trailing_silence_seconds)
        self.vad_max_duration_seconds = float(vad_max_duration_seconds)
        self.last_adaptive_speech_detected = False
        self.last_adaptive_max_duration_reached = False
        self.last_adaptive_duration_seconds: float | None = None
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

    def capture_audio_adaptive(self) -> AudioData:
        """Capture audio until speech ends or the configured maximum is reached."""
        if not self._started or self._device_index is None:
            raise MicrophoneNotStartedError(
                "cannot capture audio before the laptop microphone is started"
            )

        chunk_frames = round(self.sample_rate * 0.020)
        max_frames = round(self.vad_max_duration_seconds * self.sample_rate)
        captured_chunks: list[np.ndarray] = []
        state = AdaptiveRecordingState.WAITING_FOR_SPEECH
        active_run = 0
        silence_started_at: float | None = None
        speech_detected = False
        stop_reason = AdaptiveRecordingState.MAX_DURATION_REACHED
        capture_started = perf_counter()
        LOGGER.info(
            "adaptive listening started: threshold=%.6f, onset_chunks=%s, "
            "minimum_duration=%.3fs, trailing_silence=%.3fs, maximum_duration=%.3fs",
            self.vad_rms_threshold,
            self.vad_onset_chunks,
            self.vad_min_duration_seconds,
            self.vad_trailing_silence_seconds,
            self.vad_max_duration_seconds,
        )
        try:
            with self._backend.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="float32",
                blocksize=chunk_frames,
                device=self._device_index,
            ) as stream:
                while len(captured_chunks) * chunk_frames < max_frames:
                    recording, overflowed = stream.read(chunk_frames)
                    if overflowed:
                        LOGGER.warning("adaptive microphone input overflow detected")
                    chunk = np.asarray(recording, dtype=np.float32).reshape(-1)
                    if chunk.size != chunk_frames:
                        raise MicrophoneCaptureError(
                            "adaptive microphone returned an incomplete audio chunk"
                        )
                    captured_chunks.append(np.clip(chunk, -1.0, 1.0))
                    elapsed = len(captured_chunks) * chunk_frames / self.sample_rate
                    rms_level = float(np.sqrt(np.mean(np.square(chunk))))
                    active = rms_level >= self.vad_rms_threshold

                    if state is AdaptiveRecordingState.WAITING_FOR_SPEECH:
                        active_run = active_run + 1 if active else 0
                        if active_run >= self.vad_onset_chunks:
                            speech_detected = True
                            state = AdaptiveRecordingState.SPEECH_ACTIVE
                            LOGGER.info("VAD speech detected: elapsed=%.3fs", elapsed)
                    else:
                        if active:
                            if silence_started_at is not None:
                                LOGGER.info(
                                    "VAD silence ended: duration=%.3fs",
                                    elapsed - silence_started_at,
                                )
                            silence_started_at = None
                        elif silence_started_at is None:
                            silence_started_at = elapsed - chunk_frames / self.sample_rate
                            LOGGER.info("VAD silence started: elapsed=%.3fs", elapsed)

                        if (
                            elapsed >= self.vad_min_duration_seconds
                            and silence_started_at is not None
                            and elapsed - silence_started_at
                            + 1e-9
                            >= self.vad_trailing_silence_seconds
                        ):
                            state = AdaptiveRecordingState.STOPPED
                            stop_reason = state
                            LOGGER.info(
                                "VAD silence threshold reached: elapsed=%.3fs",
                                elapsed,
                            )
                            break

                    if elapsed >= self.vad_max_duration_seconds:
                        state = AdaptiveRecordingState.MAX_DURATION_REACHED
                        stop_reason = state
                        break
        except MicrophoneCaptureError:
            raise
        except Exception as error:
            raise MicrophoneCaptureError(
                "adaptive laptop microphone capture failed"
            ) from error

        if not captured_chunks:
            raise MicrophoneCaptureError("adaptive microphone returned no audio")
        samples = np.concatenate(captured_chunks)
        pcm = (samples * 32767).astype("<i2").tobytes()
        actual_duration = len(samples) / self.sample_rate
        self.last_adaptive_speech_detected = speech_detected
        self.last_adaptive_max_duration_reached = (
            stop_reason is AdaptiveRecordingState.MAX_DURATION_REACHED
        )
        self.last_adaptive_duration_seconds = actual_duration
        LOGGER.info(
            "adaptive recording stopped: duration=%.3fs, speech_detected=%s, "
            "max_duration_reached=%s, state=%s",
            actual_duration,
            speech_detected,
            self.last_adaptive_max_duration_reached,
            state.value,
        )
        try:
            return AudioData(pcm, self.sample_rate, self.channels)
        except ValueError as error:
            raise MicrophoneCaptureError("adaptive microphone returned invalid audio") from error

    def stop(self) -> None:
        """Stop the adapter; sounddevice recordings are released after wait()."""
        self._started = False
        self._device_index = None
        LOGGER.info("laptop microphone stopped")
