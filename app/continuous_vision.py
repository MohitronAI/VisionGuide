"""Synchronous, rate-limited continuous object detection."""

from __future__ import annotations

from collections.abc import Callable
import logging
import time
from typing import Protocol

from app.models import (
    AudioData,
    CapabilityType,
    Detection,
    ExecutionDecision,
    Response,
)
from app.platform.interfaces import AudioOutput, TextToSpeech
from app.response_engine import ResponseEngine
from app.vision.frame_manager import FrameManager

LOGGER = logging.getLogger("visionguide.continuous_vision")


class ObjectDetector(Protocol):
    def detect(self, frame: object) -> list[Detection]:
        ...


class ContinuousVisionService:
    """Process camera frames synchronously at a controlled rate."""

    _OBJECT_DECISION = ExecutionDecision(
        capability=CapabilityType.OBJECT_DETECTION,
        requires_frame=True,
        requires_question=False,
        question=None,
    )

    def __init__(
        self,
        frame_manager: FrameManager,
        object_detector: ObjectDetector,
        response_engine: ResponseEngine,
        text_to_speech: TextToSpeech,
        audio_output: AudioOutput,
        interval_seconds: float = 0.5,
        duplicate_window_seconds: float = 3.0,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        if duplicate_window_seconds < 0:
            raise ValueError("duplicate_window_seconds must be non-negative")
        self.frame_manager = frame_manager
        self.object_detector = object_detector
        self.response_engine = response_engine
        self.text_to_speech = text_to_speech
        self.audio_output = audio_output
        self.interval_seconds = float(interval_seconds)
        self.duplicate_window_seconds = float(duplicate_window_seconds)
        self._clock = clock or time.monotonic
        self._sleeper = sleeper or time.sleep
        self._last_signature: tuple[tuple[str, int], ...] | None = None
        self._last_announced_at: float | None = None
        self._last_processed_at: float | None = None
        self._camera_started = False
        self._audio_started = False
        self._running = False

    def start(self) -> None:
        """Start the camera once; callers remain responsible for the loop."""
        if self._camera_started:
            return
        try:
            self.frame_manager.start()
            self._camera_started = True
            self.audio_output.start()
            self._audio_started = True
        except Exception:
            LOGGER.exception("continuous vision startup failed")
            try:
                self.frame_manager.stop()
            except Exception:
                LOGGER.exception("continuous vision startup cleanup failed")
            self.stop()
            raise

    def run(self, stop_requested: Callable[[], bool]) -> None:
        """Run until the injected stop predicate requests shutdown."""
        self._running = True
        try:
            try:
                self.start()
            except Exception:
                LOGGER.exception("continuous vision camera startup failed")
                return

            while self._running and not stop_requested():
                self.process_frame()
                self._sleeper(self.interval_seconds)
        finally:
            self.stop()

    def stop(self) -> None:
        """Stop the camera safely and idempotently."""
        self._running = False
        if not self._camera_started:
            return
        try:
            self.frame_manager.stop()
        except Exception:
            LOGGER.exception("continuous vision camera shutdown failed")
        finally:
            if self._audio_started:
                try:
                    self.audio_output.stop()
                except Exception:
                    LOGGER.exception("continuous vision audio shutdown failed")
                finally:
                    self._audio_started = False
            self._camera_started = False

    def process_frame(self) -> Response | None:
        """Process one due frame and announce only non-suppressed results."""
        now = self._clock()
        if (
            self._last_processed_at is not None
            and now - self._last_processed_at < self.interval_seconds
        ):
            return None
        self._last_processed_at = now

        try:
            frame = self.frame_manager.capture_frame()
        except Exception:
            LOGGER.exception("continuous vision frame capture failed")
            return None

        try:
            detections = self.object_detector.detect(frame)
        except Exception:
            LOGGER.exception("continuous vision object detection failed")
            return None

        try:
            signature = self.detection_signature(detections)
            if not self._should_announce(signature, now):
                return None
            response = self.response_engine.respond(
                self._OBJECT_DECISION,
                result=detections,
            )
        except Exception:
            LOGGER.exception("continuous vision response preparation failed")
            return None
        self._speak(response)
        self._last_signature = signature
        self._last_announced_at = now
        return response

    @staticmethod
    def detection_signature(
        detections: list[Detection],
    ) -> tuple[tuple[str, int], ...]:
        """Return sorted normalized label counts, ignoring geometry/confidence."""
        counts: dict[str, int] = {}
        for detection in detections:
            label = detection.label.strip().lower()
            if label:
                counts[label] = counts.get(label, 0) + 1
        return tuple(sorted(counts.items()))

    def _should_announce(
        self,
        signature: tuple[tuple[str, int], ...],
        now: float,
    ) -> bool:
        if self._last_signature is None:
            return bool(signature)
        if not signature and not self._last_signature:
            return False
        if signature != self._last_signature:
            return bool(signature) or bool(self._last_signature)
        if self._last_announced_at is None:
            return False
        return now - self._last_announced_at >= self.duplicate_window_seconds

    def _speak(self, response: Response) -> None:
        try:
            audio = self.text_to_speech.synthesize(response.text)
            if not isinstance(audio, AudioData):
                raise TypeError("text-to-speech must return AudioData")
            set_format = getattr(self.audio_output, "set_format", None)
            if callable(set_format):
                set_format(audio.sample_rate, audio.channels)
            self.audio_output.play(audio.samples)
        except Exception:
            LOGGER.exception("continuous vision speech or playback failed")
