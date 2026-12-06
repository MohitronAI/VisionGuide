"""One-request orchestration for the Question-Based VisionGuide runtime."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import threading
import time
from typing import Protocol

from app.command_router import CommandRouter
from app.decision_engine import DecisionEngine
from app.models import (
    AudioData,
    CapabilityType,
    CommandType,
    ExecutionDecision,
    Response,
    ResponseType,
)
from app.platform.interfaces import (
    AudioOutput,
    ImagePreprocessor,
    Microphone,
    OCR,
    SpeechToText,
    TextToSpeech,
    VisionUnderstanding,
)
from app.response_engine import ResponseEngine
from app.vision.frame_manager import FrameManager

LOGGER = logging.getLogger("visionguide.pipeline")


class ObjectDetection(Protocol):
    def detect(self, frame: object) -> list[object]:
        ...


@dataclass(frozen=True)
class PipelineResult:
    response: Response
    should_exit: bool = False


class VisionGuidePipeline:
    """Coordinate exactly one voice request at a time."""

    def __init__(
        self,
        microphone: Microphone,
        speech_to_text: SpeechToText,
        command_router: CommandRouter,
        decision_engine: DecisionEngine,
        frame_manager: FrameManager,
        object_detector: ObjectDetection,
        response_engine: ResponseEngine,
        text_to_speech: TextToSpeech,
        audio_output: AudioOutput,
        ocr: OCR | None = None,
        vision_understanding: VisionUnderstanding | None = None,
        image_preprocessor: ImagePreprocessor | None = None,
    ) -> None:
        self.microphone = microphone
        self.speech_to_text = speech_to_text
        self.command_router = command_router
        self.decision_engine = decision_engine
        self.frame_manager = frame_manager
        self.object_detector = object_detector
        self.ocr = ocr
        self.vision_understanding = vision_understanding
        self.image_preprocessor = image_preprocessor
        self.response_engine = response_engine
        self.text_to_speech = text_to_speech
        self.audio_output = audio_output
        self._started = False
        self._camera_started = False
        self._camera_enabled = True
        self._closing = threading.Event()
        self._camera_lifecycle_lock = threading.Lock()

    def start(self) -> None:
        """Start request-loop resources; the camera remains lazy."""
        if self._started:
            return
        with self._camera_lifecycle_lock:
            self._closing.clear()
        self.microphone.start()
        try:
            self.audio_output.start()
        except Exception:
            self._stop_quietly(self.microphone, "microphone")
            raise
        self._started = True

    def process_once(self) -> PipelineResult:
        """Capture, process, and optionally speak one user request."""
        request_started = time.perf_counter()
        request_id = time.monotonic_ns()
        timings: dict[str, float] = {}
        try:
            print("Listening...")
            microphone_started = time.perf_counter()
            adaptive_capture = (
                getattr(self.microphone, "capture_audio_adaptive", None)
                if getattr(self.microphone, "adaptive_listening_enabled", False)
                else None
            )
            try:
                if adaptive_capture is not None:
                    audio = adaptive_capture()
                else:
                    audio = self.microphone.capture_audio()
            finally:
                timings["microphone_capture"] = time.perf_counter() - microphone_started
            print("Processing...")
            stt_started = time.perf_counter()
            try:
                transcript = self.speech_to_text.transcribe(audio)
            finally:
                timings["speech_to_text"] = time.perf_counter() - stt_started
                LOGGER.debug(
                    "STT transcription elapsed_seconds=%.3f",
                    timings["speech_to_text"],
                )
            routing_started = time.perf_counter()
            try:
                command = self.command_router.route(transcript.text)
                decision = self.decision_engine.decide(command)
            finally:
                timings["command_routing"] = time.perf_counter() - routing_started

            if command.action is CommandType.CAMERA_ON:
                response = self._set_camera_enabled(True)
                self._speak(response, timings)
                return PipelineResult(response)
            if command.action is CommandType.CAMERA_OFF:
                response = self._set_camera_enabled(False)
                self._speak(response, timings)
                return PipelineResult(response)

            if command.action in {
                CommandType.STATUS,
                CommandType.HELLO,
                CommandType.EXIT,
            }:
                response = self._lifecycle_response(command.action)
                self._speak(response, timings)
                return PipelineResult(response, command.action is CommandType.EXIT)

            if command.action is CommandType.UNKNOWN:
                response = self.response_engine.respond(decision)
                self._speak(response, timings)
                return PipelineResult(response)

            response = self._process_capability(decision, timings)
            self._speak(response, timings)
            return PipelineResult(response)
        except Exception as error:
            LOGGER.exception("request processing failed")
            response = self._safe_request_error(error)
            self._speak(response, timings)
            return PipelineResult(response)
        finally:
            timings["total"] = time.perf_counter() - request_started
            stages = " ".join(
                f"{stage}={elapsed:.3f}s"
                for stage, elapsed in timings.items()
                if stage != "total"
            )
            LOGGER.info(
                "request_timing id=%s %s total=%.3fs",
                request_id,
                stages,
                timings["total"],
            )
            LOGGER.debug(
                "complete request processing elapsed_seconds=%.3f",
                timings["total"],
            )

    def run(self) -> None:
        """Process requests until an EXIT command is received."""
        self.start()
        try:
            while True:
                result = self.process_once()
                if result.should_exit:
                    return
        finally:
            self.close()

    def close(self) -> None:
        """Release all owned resources, attempting each cleanup independently."""
        with self._camera_lifecycle_lock:
            self._closing.set()
            self._camera_enabled = False
            stop_camera = self._camera_started
            self._camera_started = False
        self._stop_quietly(self.microphone, "microphone")
        if stop_camera:
            self._stop_quietly(self.frame_manager, "camera")
        self._stop_quietly(self.audio_output, "audio output")
        self._started = False

    def _process_capability(
        self, decision: ExecutionDecision, timings: dict[str, float]
    ) -> Response:
        if not decision.requires_frame:
            return self.response_engine.respond(decision)
        if not self._camera_enabled or self._closing.is_set():
            return self._camera_off_response()
        if decision.capability is CapabilityType.OCR and self.ocr is None:
            LOGGER.warning("OCR capability is unavailable in this runtime")
            return self._ocr_unavailable()

        try:
            camera_start_started = time.perf_counter()
            try:
                self._start_camera()
            finally:
                timings["camera_startup"] = time.perf_counter() - camera_start_started
                LOGGER.debug(
                    "camera startup elapsed_seconds=%.3f",
                    timings["camera_startup"],
                )
            frame_capture_started = time.perf_counter()
            try:
                frame = self.frame_manager.capture_frame()
            finally:
                timings["camera_frame_acquisition"] = (
                    time.perf_counter() - frame_capture_started
                )
                LOGGER.debug(
                    "camera frame capture elapsed_seconds=%.3f",
                    timings["camera_frame_acquisition"],
                )
        except Exception as error:
            LOGGER.exception("frame acquisition failed")
            return self._camera_unavailable_response()

        try:
            processed_frame = frame
            if self.image_preprocessor is not None:
                preprocessing_started = time.perf_counter()
                try:
                    processed_frame = self.image_preprocessor.preprocess(frame)
                finally:
                    timings["image_preprocessing"] = (
                        time.perf_counter() - preprocessing_started
                    )
            result = self._dispatch(decision, processed_frame, timings)
        except Exception as error:
            LOGGER.exception("capability execution failed")
            if isinstance(error, TimeoutError):
                return self._request_timeout_response(decision)
            return self.response_engine.respond(decision, error=error)
        return self.response_engine.respond(decision, result=result)

    def _dispatch(
        self, decision: ExecutionDecision, frame: object, timings: dict[str, float]
    ) -> object:
        if decision.capability is CapabilityType.OBJECT_DETECTION:
            stage = "yolo_inference"
            started = time.perf_counter()
            try:
                return self.object_detector.detect(frame)
            finally:
                timings[stage] = time.perf_counter() - started
        if decision.capability is CapabilityType.OCR:
            if self.ocr is None:
                raise RuntimeError("OCR is unavailable in this runtime")
            started = time.perf_counter()
            try:
                return self.ocr.recognize(frame)
            finally:
                timings["ocr_processing"] = time.perf_counter() - started
        if decision.capability is CapabilityType.VISION_QUESTION:
            if self.vision_understanding is None:
                raise RuntimeError("vision understanding is unavailable")
            if not decision.question or not decision.question.strip():
                raise ValueError("vision question is required")
            started = time.perf_counter()
            try:
                return self.vision_understanding.analyze(
                    frame,
                    decision.question,
                    instruction=decision.instruction,
                )
            except TypeError as error:
                if decision.instruction is None or "instruction" not in str(error):
                    raise
                return self.vision_understanding.analyze(frame, decision.question)
            finally:
                timings["vision_provider"] = time.perf_counter() - started
        LOGGER.error("unsupported capability: %s", decision.capability)
        raise RuntimeError("requested capability is unavailable")

    @staticmethod
    def _ocr_unavailable() -> Response:
        return Response(
            text="Text reading is not available in this runtime.",
            response_type=ResponseType.ERROR,
            metadata={"capability": CapabilityType.OCR.value, "available": False},
        )

    def _start_camera(self) -> None:
        with self._camera_lifecycle_lock:
            if not self._camera_enabled or self._closing.is_set():
                raise RuntimeError("camera acquisition is disabled")
            if self._camera_started:
                return
            self.frame_manager.start()
            self._camera_started = True

    def _set_camera_enabled(self, enabled: bool) -> Response:
        with self._camera_lifecycle_lock:
            if enabled:
                if self._closing.is_set():
                    return self._camera_unavailable_response()
                self._camera_enabled = True
                try:
                    camera = self.frame_manager.camera
                    start_preview = getattr(camera, "start_preview", None)
                    if callable(start_preview):
                        start_preview()
                    else:
                        self.frame_manager.start()
                    self._camera_started = True
                except Exception:
                    self._camera_enabled = False
                    LOGGER.exception("camera could not be enabled")
                    return self._camera_unavailable_response()
                return Response(
                    text="Camera is on. You can ask me about what you see.",
                    response_type=ResponseType.INFO,
                    metadata={"command": CommandType.CAMERA_ON.value},
                )

            self._camera_enabled = False
            try:
                self.frame_manager.stop()
            except Exception:
                self._camera_started = False
                LOGGER.exception("camera did not stop cleanly")
                return Response(
                    text=(
                        "Camera is off for new captures, but its connection is "
                        "still stopping."
                    ),
                    response_type=ResponseType.ERROR,
                    metadata={"command": CommandType.CAMERA_OFF.value},
                )
            self._camera_started = False
            return Response(
                text="Camera is off. I won't capture images until you turn it on.",
                response_type=ResponseType.INFO,
                metadata={"command": CommandType.CAMERA_OFF.value},
            )

    def _speak(self, response: Response, timings: dict[str, float]) -> None:
        if self._closing.is_set():
            return
        try:
            LOGGER.info("TTS synthesis started: text=%r", response.text)
            synthesis_started = time.perf_counter()
            try:
                audio = self.text_to_speech.synthesize(response.text)
            finally:
                timings["tts_synthesis"] = time.perf_counter() - synthesis_started
                LOGGER.debug(
                    "TTS synthesis elapsed_seconds=%.3f",
                    timings["tts_synthesis"],
                )
            if not isinstance(audio, AudioData):
                raise TypeError("text-to-speech must return AudioData")
            LOGGER.info(
                "TTS synthesis completed: duration=%.3fs, sample_rate=%s, channels=%s",
                audio.duration_seconds,
                audio.sample_rate,
                audio.channels,
            )
            if self._closing.is_set():
                return
            set_format = getattr(self.audio_output, "set_format", None)
            if callable(set_format):
                set_format(audio.sample_rate, audio.channels)
            playback_started = time.perf_counter()
            try:
                self.audio_output.play(audio.samples)
            finally:
                timings["audio_playback"] = time.perf_counter() - playback_started
                LOGGER.debug(
                    "audio playback elapsed_seconds=%.3f",
                    timings["audio_playback"],
                )
        except Exception:
            LOGGER.exception("response speech or playback failed")

    @staticmethod
    def _lifecycle_response(action: CommandType) -> Response:
        messages = {
            CommandType.STATUS: "VisionGuide is running.",
            CommandType.HELLO: "Hi, I'm VisionGuide. How can I help you?",
            CommandType.EXIT: "VisionGuide is ready to stop.",
        }
        return Response(
            text=messages[action],
            response_type=(
                ResponseType.STATUS
                if action is CommandType.STATUS
                else ResponseType.INFO
            ),
            metadata={"command": action.value},
        )

    @staticmethod
    def _safe_request_error(error: BaseException) -> Response:
        LOGGER.error("request failure type: %s", type(error).__name__)
        return Response(
            text="I couldn't process that request right now.",
            response_type=ResponseType.ERROR,
            metadata={"stage": "request"},
        )

    @staticmethod
    def _camera_off_response() -> Response:
        return Response(
            text="The camera is off. Turn it on to ask me about what you see.",
            response_type=ResponseType.ERROR,
            metadata={"stage": "camera", "enabled": False},
        )

    @staticmethod
    def _camera_unavailable_response() -> Response:
        return Response(
            text=(
                "The camera is unavailable, so I can't answer visual questions "
                "right now."
            ),
            response_type=ResponseType.ERROR,
            metadata={"stage": "camera", "available": False},
        )

    @staticmethod
    def _request_timeout_response(decision: ExecutionDecision) -> Response:
        return Response(
            text="That visual request timed out. Please try again.",
            response_type=ResponseType.ERROR,
            metadata={"stage": "vision", "capability": decision.capability.value},
        )

    @staticmethod
    def _stop_quietly(resource: object, name: str) -> None:
        try:
            resource.stop()
        except Exception:
            LOGGER.exception("failed to stop %s", name)
