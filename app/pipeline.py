"""One-request orchestration for the Question-Based VisionGuide runtime."""

from __future__ import annotations

from dataclasses import dataclass
import logging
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

    def start(self) -> None:
        """Start request-loop resources; the camera remains lazy."""
        if self._started:
            return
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
        try:
            print("Listening...")
            adaptive_capture = (
                getattr(self.microphone, "capture_audio_adaptive", None)
                if getattr(self.microphone, "adaptive_listening_enabled", False)
                else None
            )
            if adaptive_capture is not None:
                audio = adaptive_capture()
            else:
                audio = self.microphone.capture_audio()
            print("Processing...")
            stt_started = time.perf_counter()
            try:
                transcript = self.speech_to_text.transcribe(audio)
            finally:
                LOGGER.debug(
                    "STT transcription elapsed_seconds=%.3f",
                    time.perf_counter() - stt_started,
                )
            command = self.command_router.route(transcript.text)
            decision = self.decision_engine.decide(command)

            if command.action in {
                CommandType.STATUS,
                CommandType.HELLO,
                CommandType.EXIT,
            }:
                response = self._lifecycle_response(command.action)
                self._speak(response)
                return PipelineResult(response, command.action is CommandType.EXIT)

            if command.action is CommandType.UNKNOWN:
                response = self.response_engine.respond(decision)
                self._speak(response)
                return PipelineResult(response)

            response = self._process_capability(decision)
            self._speak(response)
            return PipelineResult(response)
        except Exception as error:
            LOGGER.exception("request processing failed")
            response = self._safe_request_error(error)
            self._speak(response)
            return PipelineResult(response)
        finally:
            LOGGER.info(
                "complete request processing elapsed_seconds=%.3f",
                time.perf_counter() - request_started,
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
        self._stop_quietly(self.microphone, "microphone")
        if self._camera_started:
            self._stop_quietly(self.frame_manager, "camera")
            self._camera_started = False
        self._stop_quietly(self.audio_output, "audio output")
        self._started = False

    def _process_capability(self, decision: ExecutionDecision) -> Response:
        if not decision.requires_frame:
            return self.response_engine.respond(decision)
        if decision.capability is CapabilityType.OCR and self.ocr is None:
            LOGGER.warning("OCR capability is unavailable in this runtime")
            return self._ocr_unavailable()

        try:
            camera_start_started = time.perf_counter()
            try:
                self._start_camera()
            finally:
                LOGGER.debug(
                    "camera startup elapsed_seconds=%.3f",
                    time.perf_counter() - camera_start_started,
                )
            frame_capture_started = time.perf_counter()
            try:
                frame = self.frame_manager.capture_frame()
            finally:
                LOGGER.debug(
                    "camera frame capture elapsed_seconds=%.3f",
                    time.perf_counter() - frame_capture_started,
                )
        except Exception as error:
            LOGGER.exception("frame acquisition failed")
            return self.response_engine.respond(decision, error=error)

        try:
            processed_frame = frame
            if self.image_preprocessor is not None:
                preprocessing_started = time.perf_counter()
                try:
                    processed_frame = self.image_preprocessor.preprocess(frame)
                finally:
                    LOGGER.debug(
                        "image preprocessing elapsed_seconds=%.3f",
                        time.perf_counter() - preprocessing_started,
                    )
            result = self._dispatch(decision, processed_frame)
        except Exception as error:
            LOGGER.exception("capability execution failed")
            return self.response_engine.respond(decision, error=error)
        return self.response_engine.respond(decision, result=result)

    def _dispatch(self, decision: ExecutionDecision, frame: object) -> object:
        if decision.capability is CapabilityType.OBJECT_DETECTION:
            return self.object_detector.detect(frame)
        if decision.capability is CapabilityType.OCR:
            if self.ocr is None:
                raise RuntimeError("OCR is unavailable in this runtime")
            return self.ocr.recognize(frame)
        if decision.capability is CapabilityType.VISION_QUESTION:
            if self.vision_understanding is None:
                raise RuntimeError("vision understanding is unavailable")
            if not decision.question or not decision.question.strip():
                raise ValueError("vision question is required")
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
        if self._camera_started:
            return
        self.frame_manager.start()
        self._camera_started = True

    def _speak(self, response: Response) -> None:
        try:
            LOGGER.info("TTS synthesis started: text=%r", response.text)
            synthesis_started = time.perf_counter()
            try:
                audio = self.text_to_speech.synthesize(response.text)
            finally:
                LOGGER.debug(
                    "TTS synthesis elapsed_seconds=%.3f",
                    time.perf_counter() - synthesis_started,
                )
            if not isinstance(audio, AudioData):
                raise TypeError("text-to-speech must return AudioData")
            LOGGER.info(
                "TTS synthesis completed: duration=%.3fs, sample_rate=%s, channels=%s",
                audio.duration_seconds,
                audio.sample_rate,
                audio.channels,
            )
            set_format = getattr(self.audio_output, "set_format", None)
            if callable(set_format):
                set_format(audio.sample_rate, audio.channels)
            playback_started = time.perf_counter()
            try:
                self.audio_output.play(audio.samples)
            finally:
                LOGGER.debug(
                    "audio playback elapsed_seconds=%.3f",
                    time.perf_counter() - playback_started,
                )
        except Exception:
            LOGGER.exception("response speech or playback failed")

    @staticmethod
    def _lifecycle_response(action: CommandType) -> Response:
        messages = {
            CommandType.STATUS: "VisionGuide is running.",
            CommandType.HELLO: "VisionGuide is ready.",
            CommandType.EXIT: "VisionGuide is ready to stop.",
        }
        return Response(
            text=messages[action],
            response_type=ResponseType.STATUS if action is CommandType.STATUS else ResponseType.INFO,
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
    def _stop_quietly(resource: object, name: str) -> None:
        try:
            resource.stop()
        except Exception:
            LOGGER.exception("failed to stop %s", name)
