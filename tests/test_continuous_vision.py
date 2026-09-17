import unittest

from app.continuous_vision import ContinuousVisionService
from app.models import AudioData, BoundingBox, Detection, Response
from app.response_engine import ResponseEngine
from app.vision import FrameManager


class FakeClock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


class FakeCamera:
    def __init__(self, frames=None, errors=None, start_error=None):
        self.frames = list(frames or [])
        self.errors = list(errors or [])
        self.start_error = start_error
        self.capture_calls = 0
        self.started = False
        self.stopped = False

    def start(self):
        if self.start_error:
            raise self.start_error
        self.started = True

    def capture_frame(self):
        self.capture_calls += 1
        if self.errors:
            error = self.errors.pop(0)
            if error:
                raise error
        if not self.frames:
            return f"frame-{self.capture_calls}"
        return self.frames.pop(0)

    def stop(self):
        self.stopped = True


class FakeDetector:
    def __init__(self, results=None, errors=None):
        self.results = list(results or [])
        self.errors = list(errors or [])
        self.frames = []
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        self.frames.append(frame)
        if self.errors:
            error = self.errors.pop(0)
            if error:
                raise error
        return self.results.pop(0) if self.results else []


class FakeTTS:
    def __init__(self, errors=None):
        self.errors = list(errors or [])
        self.texts = []

    def synthesize(self, text):
        self.texts.append(text)
        if self.errors:
            error = self.errors.pop(0)
            if error:
                raise error
        return AudioData(b"\x01\x00", 16000)


class FakeAudioOutput:
    def __init__(self, start_error=None, play_errors=None):
        self.start_error = start_error
        self.play_errors = list(play_errors or [])
        self.started = False
        self.stopped = False
        self.audio = []

    def start(self):
        if self.start_error:
            raise self.start_error
        self.started = True

    def play(self, audio_data):
        if self.play_errors:
            error = self.play_errors.pop(0)
            if error:
                raise error
        self.audio.append(audio_data)

    def stop(self):
        self.stopped = True


class RecordingResponseEngine(ResponseEngine):
    def __init__(self):
        self.calls = []

    def respond(self, decision, result=None, error=None):
        self.calls.append((decision, result, error))
        return super().respond(decision, result=result, error=error)


def detection(label, confidence=0.9, x=0.0):
    return Detection(label, confidence, BoundingBox(x, 0, 1, 1))


class ContinuousVisionTest(unittest.TestCase):
    def make_service(
        self,
        results=None,
        camera=None,
        detector=None,
        response_engine=None,
        tts=None,
        audio_output=None,
        clock=None,
        sleeper=None,
        interval=0.5,
        duplicate_window=3.0,
        auto_start=True,
    ):
        camera = camera or FakeCamera()
        detector = detector or FakeDetector(results)
        clock = clock or FakeClock()
        service = ContinuousVisionService(
            FrameManager(camera),
            detector,
            response_engine or RecordingResponseEngine(),
            tts or FakeTTS(),
            audio_output or FakeAudioOutput(),
            interval_seconds=interval,
            duplicate_window_seconds=duplicate_window,
            clock=clock,
            sleeper=sleeper or (lambda _: None),
        )
        if auto_start:
            service.start()
        return service, camera, detector, clock

    def test_defaults_and_invalid_timing(self):
        service, *_ = self.make_service()
        self.assertEqual(service.interval_seconds, 0.5)
        self.assertEqual(service.duplicate_window_seconds, 3.0)

        with self.assertRaisesRegex(ValueError, "interval_seconds"):
            ContinuousVisionService(
                FrameManager(FakeCamera()),
                FakeDetector(),
                ResponseEngine(),
                FakeTTS(),
                FakeAudioOutput(),
                interval_seconds=0,
            )
        with self.assertRaisesRegex(ValueError, "duplicate_window_seconds"):
            ContinuousVisionService(
                FrameManager(FakeCamera()),
                FakeDetector(),
                ResponseEngine(),
                FakeTTS(),
                FakeAudioOutput(),
                duplicate_window_seconds=-1,
            )

    def test_signature_normalizes_sorts_and_counts_only_labels(self):
        signature = ContinuousVisionService.detection_signature(
            [
                detection(" Person ", confidence=0.1, x=1),
                detection("car", confidence=0.9, x=2),
                detection("person", confidence=0.99, x=3),
                detection(" ", confidence=1.0, x=4),
            ]
        )
        self.assertEqual(signature, (("car", 1), ("person", 2)))

    def test_first_detection_is_announced_and_detector_receives_frame(self):
        detector = FakeDetector([[detection("person")]])
        service, camera, detector, _ = self.make_service(detector=detector)

        response = service.process_frame()

        self.assertIsInstance(response, Response)
        self.assertEqual(camera.capture_calls, 1)
        self.assertEqual(detector.calls, 1)
        self.assertEqual(detector.frames, ["frame-1"])

    def test_same_detection_is_suppressed_inside_window(self):
        detections = [[detection("person")], [detection("PERSON", confidence=0.2, x=9)]]
        service, _, _, clock = self.make_service(results=detections)

        self.assertIsNotNone(service.process_frame())
        clock.advance(0.5)
        self.assertIsNone(service.process_frame())

    def test_changed_detection_is_announced_immediately(self):
        service, _, _, clock = self.make_service(
            results=[[detection("person")], [detection("car")]]
        )
        service.process_frame()
        clock.advance(0.5)

        self.assertIsNotNone(service.process_frame())

    def test_same_detection_is_announced_after_window(self):
        service, _, _, clock = self.make_service(
            results=[[detection("person")], [detection("person")]]
        )
        service.process_frame()
        clock.advance(3.0)

        self.assertIsNotNone(service.process_frame())

    def test_empty_transition_announces_once_and_empty_to_nonempty_recovers(self):
        service, _, _, clock = self.make_service(
            results=[[], [], [detection("person")]]
        )

        self.assertIsNone(service.process_frame())
        clock.advance(0.5)
        self.assertIsNone(service.process_frame())
        clock.advance(0.5)
        self.assertIsNotNone(service.process_frame())
        clock.advance(0.5)
        self.assertIsNotNone(service.process_frame())

    def test_processing_is_rate_limited_and_uses_injected_sleeper(self):
        clock = FakeClock()
        sleeps = []
        service, camera, _, _ = self.make_service(
            results=[[detection("person")], [detection("car")]],
            clock=clock,
            sleeper=lambda seconds: (sleeps.append(seconds), clock.advance(seconds)),
        )

        self.assertIsNotNone(service.process_frame())
        self.assertIsNone(service.process_frame())
        clock.advance(0.5)
        self.assertIsNotNone(service.process_frame())
        self.assertEqual(camera.capture_calls, 2)

        service.stop()
        self.assertEqual(sleeps, [])

    def test_run_sleeps_and_stops_camera(self):
        clock = FakeClock()
        sleeps = []
        calls = []

        def sleeper(seconds):
            sleeps.append(seconds)
            clock.advance(seconds)

        service, camera, _, _ = self.make_service(
            results=[[detection("person")], [detection("car")]],
            clock=clock,
            sleeper=sleeper,
        )
        service.stop()
        service.run(lambda: len(sleeps) >= 2)

        self.assertEqual(sleeps, [0.5, 0.5])
        self.assertTrue(camera.stopped)

    def test_capture_and_detector_failures_skip_cycles(self):
        camera = FakeCamera(errors=[RuntimeError("camera"), None])
        detector = FakeDetector(
            results=[[detection("person")]],
            errors=[RuntimeError("detector"), None],
        )
        service, _, detector, clock = self.make_service(
            camera=camera, detector=detector
        )

        self.assertIsNone(service.process_frame())
        clock.advance(0.5)
        self.assertIsNone(service.process_frame())
        clock.advance(0.5)
        self.assertIsNotNone(service.process_frame())
        self.assertEqual(detector.calls, 2)

    def test_tts_and_audio_failures_preserve_response(self):
        service, _, _, _ = self.make_service(
            results=[[detection("person")]],
            tts=FakeTTS(errors=[RuntimeError("tts")]),
        )
        self.assertIsNotNone(service.process_frame())

    def test_malformed_detector_result_skips_cycle(self):
        service, _, _, _ = self.make_service(results=[["not-a-detection"]])

        self.assertIsNone(service.process_frame())

        service, _, _, _ = self.make_service(
            results=[[detection("person")]],
            audio_output=FakeAudioOutput(play_errors=[RuntimeError("audio")]),
        )
        self.assertIsNotNone(service.process_frame())

    def test_start_failure_cleans_up_and_stop_is_idempotent(self):
        camera = FakeCamera(start_error=RuntimeError("camera startup"))
        audio = FakeAudioOutput()
        service, _, _, _ = self.make_service(
            camera=camera, audio_output=audio, auto_start=False
        )
        with self.assertRaisesRegex(RuntimeError, "camera startup"):
            service.start()
        service.stop()
        service.stop()
        self.assertTrue(camera.stopped)
        self.assertFalse(audio.started)

    def test_unexpected_loop_error_stops_camera(self):
        service, camera, _, _ = self.make_service()
        service.process_frame = lambda: (_ for _ in ()).throw(RuntimeError("unexpected"))

        with self.assertRaisesRegex(RuntimeError, "unexpected"):
            service.run(lambda: False)
        self.assertTrue(camera.stopped)


if __name__ == "__main__":
    unittest.main()
