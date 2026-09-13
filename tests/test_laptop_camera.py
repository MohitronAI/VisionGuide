import unittest
from datetime import datetime, timezone

from app.models import Frame
from app.platform.interfaces import Camera
from app.platform.laptop import (
    CameraCaptureError,
    CameraError,
    CameraNotStartedError,
    LaptopCamera,
)


class FakeCapture:
    def __init__(self, opened=True, frames=None):
        self.opened = opened
        self.frames = list(frames or [])
        self.release_calls = 0

    def isOpened(self):
        return self.opened

    def read(self):
        if not self.frames:
            return False, None
        return self.frames.pop(0)

    def release(self):
        self.release_calls += 1


class LaptopCameraTest(unittest.TestCase):
    def test_successful_camera_start(self):
        capture = FakeCapture()
        camera = LaptopCamera(capture_factory=lambda index: capture)

        camera.start()

        self.assertIsInstance(camera, Camera)

    def test_camera_open_failure_releases_backend_and_raises(self):
        capture = FakeCapture(opened=False)
        camera = LaptopCamera(capture_factory=lambda index: capture)

        with self.assertRaisesRegex(CameraError, "could not be opened"):
            camera.start()

        self.assertEqual(capture.release_calls, 1)

    def test_successful_capture_returns_frame_with_id_timestamp_and_image(self):
        image = object()
        capture = FakeCapture(frames=[(True, image)])
        camera = LaptopCamera(capture_factory=lambda index: capture)
        camera.start()

        frame = camera.capture_frame()

        self.assertIsInstance(frame, Frame)
        self.assertEqual(frame.frame_id, "laptop-camera-1")
        self.assertIsInstance(frame.timestamp, datetime)
        self.assertEqual(frame.timestamp.tzinfo, timezone.utc)
        self.assertIs(frame.metadata["image"], image)

    def test_frame_ids_increment_for_each_capture(self):
        capture = FakeCapture(frames=[(True, object()), (True, object())])
        camera = LaptopCamera(capture_factory=lambda index: capture)
        camera.start()

        first = camera.capture_frame()
        second = camera.capture_frame()

        self.assertEqual(first.frame_id, "laptop-camera-1")
        self.assertEqual(second.frame_id, "laptop-camera-2")
        self.assertIsInstance(first.timestamp, datetime)
        self.assertIsInstance(second.timestamp, datetime)
        self.assertEqual(first.timestamp.tzinfo, timezone.utc)
        self.assertEqual(second.timestamp.tzinfo, timezone.utc)

    def test_capture_failure_raises(self):
        capture = FakeCapture(frames=[(False, None)])
        camera = LaptopCamera(capture_factory=lambda index: capture)
        camera.start()

        with self.assertRaisesRegex(CameraCaptureError, "capture failed"):
            camera.capture_frame()

    def test_capture_before_start_raises(self):
        camera = LaptopCamera(capture_factory=lambda index: FakeCapture())

        with self.assertRaisesRegex(CameraNotStartedError, "before"):
            camera.capture_frame()

    def test_stop_releases_resource(self):
        capture = FakeCapture()
        camera = LaptopCamera(capture_factory=lambda index: capture)
        camera.start()

        camera.stop()

        self.assertEqual(capture.release_calls, 1)

    def test_stop_is_safe_when_already_stopped(self):
        camera = LaptopCamera(capture_factory=lambda index: FakeCapture())

        camera.stop()
        camera.stop()


if __name__ == "__main__":
    unittest.main()
