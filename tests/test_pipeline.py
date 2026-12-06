import unittest
import threading
from unittest.mock import patch

import cv2
import numpy as np

from app.command_router import CommandRouter
from app.decision_engine import DecisionEngine
from app.models import (
    AudioData,
    BoundingBox,
    Detection,
    Frame,
    OCRResult,
    SpeechToTextResult,
    VisionResult,
)
from app.pipeline import VisionGuidePipeline
from app.platform.esp32 import Esp32CameraService
from app.platform.esp32.camera import Esp32CameraNotStartedError
from app.response_engine import ResponseEngine
from app.vision import FrameManager


class FakeMicrophone:
    def __init__(self, should_raise=None):
        self.should_raise = should_raise
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True

    def capture_audio(self):
        if self.should_raise:
            raise self.should_raise
        return AudioData(b"\0\0", 16000)

    def stop(self):
        self.stopped = True


class AdaptiveFlaggedMicrophone(FakeMicrophone):
    adaptive_listening_enabled = False

    def capture_audio_adaptive(self):
        raise AssertionError("disabled adaptive mode must not use adaptive capture")


class EnabledAdaptiveMicrophone(FakeMicrophone):
    adaptive_listening_enabled = True

    def __init__(self):
        super().__init__()
        self.adaptive_calls = 0

    def capture_audio_adaptive(self):
        self.adaptive_calls += 1
        return AudioData(b"\0\0", 16000)


class FakeSpeechToText:
    def __init__(self, text="What is in front of me?", should_raise=None):
        self.text = text
        self.should_raise = should_raise
        self.audio = None

    def transcribe(self, audio):
        self.audio = audio
        if self.should_raise:
            raise self.should_raise
        return SpeechToTextResult(self.text)


class FakeCamera:
    def __init__(self, should_raise=None):
        self.should_raise = should_raise
        self.capture_calls = 0
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True

    def capture_frame(self):
        self.capture_calls += 1
        if self.should_raise:
            raise self.should_raise
        return Frame("test-frame")

    def stop(self):
        self.stopped = True


class FakeEsp32HttpClient:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def get(self, url, timeout_seconds):
        self.calls.append((url, timeout_seconds))
        return self.payload


class FakeMjpegStreamClient:
    def __init__(self):
        self.closed = threading.Event()
        self.urls = []

    def iter_jpegs(self, url, timeout_seconds):
        self.urls.append((url, timeout_seconds))
        while not self.closed.wait(0.01):
            continue
        if False:
            yield b""

    def close(self):
        self.closed.set()

    def reset(self):
        self.closed.clear()


class FakeDetector:
    def __init__(self, should_raise=None):
        self.should_raise = should_raise
        self.frames = []

    def detect(self, frame):
        self.frames.append(frame)
        if self.should_raise:
            raise self.should_raise
        return [Detection("person", 0.9, BoundingBox(0, 0, 1, 1))]


class FakeOCR:
    def __init__(self):
        self.frames = []

    def recognize(self, frame):
        self.frames.append(frame)
        return [OCRResult("STOP", 0.9)]


class FakeVision:
    def __init__(self):
        self.calls = []

    def analyze(self, frame, question, instruction=None):
        self.calls.append((frame, question, instruction))
        return VisionResult("There is a chair.")


class FakeImagePreprocessor:
    def __init__(self):
        self.frames = []

    def preprocess(self, frame):
        self.frames.append(frame)
        return Frame("processed-frame")


class FakeTTS:
    def __init__(self, should_raise=None):
        self.should_raise = should_raise
        self.texts = []

    def synthesize(self, text):
        self.texts.append(text)
        if self.should_raise:
            raise self.should_raise
        return AudioData(b"\x01\x00\x02\x00", 16000)


class FakeAudioOutput:
    def __init__(self, should_raise=None):
        self.should_raise = should_raise
        self.started = False
        self.stopped = False
        self.audio = []

    def start(self):
        self.started = True

    def play(self, audio_data):
        if self.should_raise:
            raise self.should_raise
        self.audio.append(audio_data)

    def stop(self):
        self.stopped = True


class PipelineTest(unittest.TestCase):
    def make_pipeline(self, text, detector=None, ocr=None, vision=None, camera=None,
                      microphone=None, stt=None, tts=None, output=None,
                      image_preprocessor=None):
        camera = camera or FakeCamera()
        microphone = microphone or FakeMicrophone()
        stt = stt or FakeSpeechToText(text)
        detector = detector or FakeDetector()
        tts = tts or FakeTTS()
        output = output or FakeAudioOutput()
        pipeline = VisionGuidePipeline(
            microphone,
            stt,
            CommandRouter(),
            DecisionEngine(),
            FrameManager(camera),
            detector,
            ResponseEngine(),
            tts,
            output,
            ocr=ocr,
            vision_understanding=vision,
            image_preprocessor=image_preprocessor,
        )
        pipeline.start()
        return pipeline, camera, microphone, stt, tts, output

    def test_object_query_end_to_end_and_audio_boundary(self):
        pipeline, camera, _, _, _, output = self.make_pipeline(
            "What is in front of me?"
        )
        result = pipeline.process_once()

        self.assertEqual(result.response.text, "I see: person.")
        self.assertEqual(camera.capture_calls, 1)
        self.assertEqual(output.audio, [b"\x01\x00\x02\x00"])

    def test_listening_and_processing_indications_surround_capture(self):
        pipeline, _, microphone, *_ = self.make_pipeline("hello")
        events = []
        original_capture = microphone.capture_audio

        def capture_audio():
            events.append("capture")
            return original_capture()

        microphone.capture_audio = capture_audio
        with patch("builtins.print", side_effect=lambda message: events.append(message)):
            pipeline.process_once()

        self.assertEqual(events[:3], ["Listening...", "capture", "Processing..."])

    def test_adaptive_capture_is_not_used_when_disabled(self):
        pipeline, _, _microphone, *_ = self.make_pipeline(
            "hello", microphone=AdaptiveFlaggedMicrophone()
        )

        result = pipeline.process_once()

        self.assertEqual(
            result.response.text,
            "Hi, I'm VisionGuide. How can I help you?",
        )

    def test_adaptive_capture_is_used_when_enabled(self):
        microphone = EnabledAdaptiveMicrophone()
        pipeline, _, _, *_ = self.make_pipeline("hello", microphone=microphone)

        pipeline.process_once()

        self.assertEqual(microphone.adaptive_calls, 1)

    def test_ocr_query_end_to_end(self):
        ocr = FakeOCR()
        pipeline, camera, *_ = self.make_pipeline("Read this", ocr=ocr)

        result = pipeline.process_once()

        self.assertEqual(result.response.text, "I read: STOP.")
        self.assertEqual(camera.capture_calls, 1)
        self.assertEqual(len(ocr.frames), 1)

    def test_optional_preprocessor_receives_raw_frame_before_detection(self):
        preprocessor = FakeImagePreprocessor()
        detector = FakeDetector()
        pipeline, _, *_ = self.make_pipeline(
            "What is in front of me?",
            detector=detector,
            image_preprocessor=preprocessor,
        )

        pipeline.process_once()

        self.assertEqual(len(preprocessor.frames), 1)
        self.assertEqual(preprocessor.frames[0].frame_id, "test-frame")
        self.assertEqual(detector.frames[0].frame_id, "processed-frame")

    def test_vision_question_is_forwarded_with_original_text_and_instruction(self):
        vision = FakeVision()
        pipeline, _, *_ = self.make_pipeline("What is this?", vision=vision)

        result = pipeline.process_once()

        self.assertEqual(result.response.text, "There is a chair.")
        self.assertEqual(vision.calls[0][1], "What is this?")
        self.assertIn("plain text", vision.calls[0][2])

    def test_esp32_jpeg_reaches_existing_vision_question_handler(self):
        success, encoded = cv2.imencode(
            ".jpg",
            np.full((16, 16, 3), 90, dtype=np.uint8),
        )
        self.assertTrue(success)
        jpeg = encoded.tobytes()
        http = FakeEsp32HttpClient(jpeg)
        camera = Esp32CameraService(
            "http://192.0.2.10",
            discovery_enabled=False,
            http_client=http,
        )
        vision = FakeVision()
        pipeline, *_ = self.make_pipeline(
            "Describe what you see.",
            camera=camera,
            vision=vision,
        )

        try:
            result = pipeline.process_once()
        finally:
            pipeline.close()

        self.assertEqual(result.response.text, "There is a chair.")
        self.assertEqual(http.calls[0][0], "http://192.0.2.10/capture")
        frame = vision.calls[0][0]
        self.assertEqual(frame.metadata["camera_source"], "esp32")
        self.assertEqual(frame.metadata["jpeg"], jpeg)
        self.assertIsInstance(frame.metadata["image"], np.ndarray)

    def test_lifecycle_commands_do_not_capture_frames(self):
        for text, expected in (
            ("status", "VisionGuide is running."),
            ("hello", "Hi, I'm VisionGuide. How can I help you?"),
            ("exit", "VisionGuide is ready to stop."),
        ):
            with self.subTest(text=text):
                pipeline, camera, *_ = self.make_pipeline(text)
                result = pipeline.process_once()
                self.assertEqual(result.response.text, expected)
                self.assertEqual(camera.capture_calls, 0)
                self.assertEqual(result.should_exit, text == "exit")

    def test_unknown_does_not_capture_a_frame(self):
        pipeline, camera, *_ = self.make_pipeline("play music")

        result = pipeline.process_once()

        self.assertEqual(result.response.text, "I didn't understand that request.")
        self.assertEqual(camera.capture_calls, 0)

    def test_each_frame_required_request_captures_once(self):
        for text in ("What is in front of me?", "Read this", "What is this?"):
            with self.subTest(text=text):
                pipeline, camera, *_ = self.make_pipeline(
                    text, ocr=FakeOCR(), vision=FakeVision()
                )
                pipeline.process_once()
                self.assertEqual(camera.capture_calls, 1)

    def test_stt_text_is_forwarded_to_router(self):
        pipeline, _, _, stt, *_ = self.make_pipeline("hello")
        result = pipeline.process_once()

        self.assertEqual(stt.text, "hello")
        self.assertEqual(
            result.response.text,
            "Hi, I'm VisionGuide. How can I help you?",
        )

    def test_camera_failure_is_safe(self):
        pipeline, _, *_ = self.make_pipeline(
            "What is in front of me?",
            camera=FakeCamera(RuntimeError("camera failed")),
        )

        result = pipeline.process_once()

        self.assertEqual(
            result.response.text,
            "The camera is unavailable, so I can't answer visual questions right now.",
        )

    def test_capability_failure_is_safe(self):
        pipeline, *_ = self.make_pipeline(
            "What is in front of me?",
            detector=FakeDetector(RuntimeError("detector failed")),
        )

        result = pipeline.process_once()

        self.assertEqual(result.response.text, "I couldn't identify objects right now.")

    def test_tts_failure_preserves_response(self):
        pipeline, *_ = self.make_pipeline(
            "What is in front of me?", tts=FakeTTS(RuntimeError("tts failed"))
        )

        result = pipeline.process_once()

        self.assertEqual(result.response.text, "I see: person.")

    def test_audio_output_failure_preserves_response(self):
        pipeline, *_ = self.make_pipeline(
            "What is in front of me?",
            output=FakeAudioOutput(RuntimeError("speaker failed")),
        )

        result = pipeline.process_once()

        self.assertEqual(result.response.text, "I see: person.")

    def test_ocr_without_capability_is_safe(self):
        pipeline, *_ = self.make_pipeline("Read this")

        result = pipeline.process_once()

        self.assertEqual(
            result.response.text, "Text reading is not available in this runtime."
        )

    def test_microphone_failure_is_safe(self):
        pipeline, *_ = self.make_pipeline(
            "hello", microphone=FakeMicrophone(RuntimeError("microphone failed"))
        )

        result = pipeline.process_once()

        self.assertEqual(result.response.text, "I couldn't process that request right now.")

    def test_stt_failure_is_safe(self):
        pipeline, *_ = self.make_pipeline(
            "hello", stt=FakeSpeechToText(should_raise=RuntimeError("stt failed"))
        )

        result = pipeline.process_once()

        self.assertEqual(result.response.text, "I couldn't process that request right now.")

    def test_cleanup_after_failure(self):
        pipeline, camera, microphone, _, _, output = self.make_pipeline(
            "What is in front of me?",
            camera=FakeCamera(RuntimeError("camera failed")),
        )
        pipeline.process_once()
        pipeline.close()

        self.assertTrue(microphone.stopped)
        self.assertTrue(camera.stopped)
        self.assertTrue(output.stopped)

    def test_close_stops_camera_after_successful_capture(self):
        pipeline, camera, *_ = self.make_pipeline("What is in front of me?")

        pipeline.process_once()
        pipeline.close()

        self.assertTrue(camera.stopped)

    def test_run_stops_after_exit(self):
        pipeline, camera, microphone, _, _, output = self.make_pipeline("exit")

        pipeline.run()

        self.assertTrue(microphone.stopped)
        self.assertTrue(output.stopped)
        self.assertFalse(camera.started)

    def test_audio_payload_is_exactly_the_synthesized_samples(self):
        pipeline, *_ = self.make_pipeline("hello")
        output = pipeline.audio_output

        pipeline.process_once()

        self.assertEqual(output.audio, [b"\x01\x00\x02\x00"])

    def test_start_and_close_manage_request_resources(self):
        pipeline, _, microphone, _, _, output = self.make_pipeline("hello")

        self.assertTrue(microphone.started)
        self.assertTrue(output.started)
        pipeline.close()
        self.assertTrue(microphone.stopped)
        self.assertTrue(output.stopped)

    def test_one_request_produces_one_response(self):
        pipeline, _, _, _, tts, _ = self.make_pipeline("hello")

        result = pipeline.process_once()

        self.assertIsNotNone(result.response)
        self.assertEqual(len(tts.texts), 1)

    def test_camera_off_blocks_stream_and_capture_fallback_until_enabled(self):
        success, encoded = cv2.imencode(
            ".jpg",
            np.full((16, 16, 3), 50, dtype=np.uint8),
        )
        self.assertTrue(success)
        http = FakeEsp32HttpClient(encoded.tobytes())
        stream = FakeMjpegStreamClient()
        camera = Esp32CameraService(
            "http://192.0.2.10",
            timeout_seconds=0.01,
            discovery_enabled=False,
            http_client=http,
            stream_client=stream,
        )
        vision = FakeVision()
        pipeline, *_ = self.make_pipeline(
            "Turn off the camera",
            camera=camera,
            vision=vision,
        )

        try:
            pipeline.process_once()
            pipeline.speech_to_text.text = "What can you see?"
            blocked_result = pipeline.process_once()

            self.assertIn("camera is off", blocked_result.response.text.lower())
            self.assertEqual(http.calls, [])
            self.assertEqual(vision.calls, [])
            with self.assertRaises(Esp32CameraNotStartedError):
                camera.capture_frame()

            pipeline.speech_to_text.text = "Enable vision"
            on_result = pipeline.process_once()
            self.assertIn("camera is on", on_result.response.text.lower())

            pipeline.speech_to_text.text = "What can you see?"
            pipeline.process_once()
            self.assertEqual(len(http.calls), 1)
            self.assertEqual(http.calls[0][0], "http://192.0.2.10/capture")
        finally:
            pipeline.close()

    def test_closed_pipeline_cannot_reenable_camera_acquisition(self):
        pipeline, camera, *_ = self.make_pipeline("hello")
        pipeline.close()

        result = pipeline._set_camera_enabled(True)

        self.assertIn("unavailable", result.text.lower())
        self.assertFalse(camera.started)

    def test_timeout_returns_clear_error_and_request_stage_summary(self):
        vision = FakeVision()

        def timeout(*_args, **_kwargs):
            raise TimeoutError("timed out")

        vision.analyze = timeout
        pipeline, *_ = self.make_pipeline("What is this?", vision=vision)

        with self.assertLogs("visionguide.pipeline", level="INFO") as logs:
            result = pipeline.process_once()

        self.assertEqual(
            result.response.text,
            "That visual request timed out. Please try again.",
        )
        summary = "\n".join(logs.output)
        for stage in (
            "microphone_capture=",
            "speech_to_text=",
            "command_routing=",
            "camera_frame_acquisition=",
            "vision_provider=",
            "tts_synthesis=",
            "audio_playback=",
            "total=",
        ):
            self.assertIn(stage, summary)


if __name__ == "__main__":
    unittest.main()
