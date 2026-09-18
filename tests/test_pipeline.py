import unittest
from unittest.mock import patch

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

    def analyze(self, frame, question):
        self.calls.append((frame, question))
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

        self.assertEqual(result.response.text, "VisionGuide is ready.")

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

    def test_vision_question_is_forwarded_unchanged(self):
        vision = FakeVision()
        pipeline, _, *_ = self.make_pipeline("What is this?", vision=vision)

        result = pipeline.process_once()

        self.assertEqual(result.response.text, "There is a chair.")
        self.assertEqual(vision.calls[0][1], "what is this")

    def test_lifecycle_commands_do_not_capture_frames(self):
        for text, expected in (
            ("status", "VisionGuide is running."),
            ("hello", "VisionGuide is ready."),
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
        self.assertEqual(result.response.text, "VisionGuide is ready.")

    def test_camera_failure_is_safe(self):
        pipeline, _, *_ = self.make_pipeline(
            "What is in front of me?",
            camera=FakeCamera(RuntimeError("camera failed")),
        )

        result = pipeline.process_once()

        self.assertEqual(result.response.text, "I couldn't identify objects right now.")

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


if __name__ == "__main__":
    unittest.main()
