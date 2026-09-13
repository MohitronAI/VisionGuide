import unittest

from app.models import Frame
from app.platform.interfaces import Camera
from app.vision import FrameManager


class FakeCamera:
    def __init__(self, frames=None, should_raise=None):
        self.frames = list(frames or [])
        self.should_raise = should_raise
        self.calls = 0

    def start(self) -> None:
        pass

    def capture_frame(self) -> Frame:
        self.calls += 1
        if self.should_raise is not None:
            raise self.should_raise
        if not self.frames:
            raise RuntimeError("camera did not provide a frame")
        return self.frames.pop(0)

    def stop(self) -> None:
        pass


class FrameManagerTest(unittest.TestCase):
    def test_initial_state_has_no_latest_frame(self):
        manager = FrameManager(FakeCamera())

        self.assertIsNone(manager.get_latest_frame())
        self.assertEqual(manager.get_recent_frames(), ())

    def test_capture_requests_a_frame_from_the_camera(self):
        camera = FakeCamera([Frame("frame-1")])
        manager = FrameManager(camera)

        frame = manager.capture_frame()

        self.assertIs(frame, manager.get_latest_frame())
        self.assertEqual(camera.calls, 1)

    def test_latest_frame_is_updated_after_capture(self):
        first = Frame("frame-1")
        second = Frame("frame-2")
        manager = FrameManager(FakeCamera([first, second]))

        self.assertIs(manager.capture_frame(), first)
        self.assertIs(manager.get_latest_frame(), first)
        self.assertIs(manager.capture_frame(), second)
        self.assertIs(manager.get_latest_frame(), second)

    def test_latest_frame_replacement_keeps_THE_latest_frame(self):
        first = Frame("frame-1")
        second = Frame("frame-2")
        camera = FakeCamera([first, second])
        manager = FrameManager(camera)

        manager.capture_frame()
        manager.capture_frame()

        self.assertIs(manager.get_latest_frame(), second)
        self.assertEqual(manager.get_recent_frames(), (second,))

    def test_camera_errors_propagate(self):
        camera = FakeCamera(should_raise=RuntimeError("camera unavailable"))
        manager = FrameManager(camera)

        with self.assertRaisesRegex(RuntimeError, "camera unavailable"):
            manager.capture_frame()

        self.assertIsNone(manager.get_latest_frame())

    def test_history_is_bounded_and_retains_newest_first(self):
        first = Frame("frame-1")
        second = Frame("frame-2")
        third = Frame("frame-3")
        fourth = Frame("frame-4")
        camera = FakeCamera([first, second, third, fourth])
        manager = FrameManager(camera, max_history=3)

        for _ in range(4):
            manager.capture_frame()

        self.assertEqual(len(manager.get_recent_frames()), 3)
        self.assertEqual(manager.get_recent_frames(), (second, third, fourth))
        self.assertIs(manager.get_latest_frame(), fourth)

    def test_invalid_history_values_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least 1"):
            FrameManager(FakeCamera(), max_history=0)

        with self.assertRaisesRegex(ValueError, "at least 1"):
            FrameManager(FakeCamera(), max_history=-2)

        with self.assertRaisesRegex(TypeError, "integer"):
            FrameManager(FakeCamera(), max_history=1.5)

        with self.assertRaisesRegex(TypeError, "integer"):
            FrameManager(FakeCamera(), max_history=True)

    def test_frame_manager_accepts_protocol_compatible_camera(self):
        camera = FakeCamera([Frame("frame-1")])

        self.assertIsInstance(camera, Camera)
        self.assertIsInstance(FrameManager(camera), FrameManager)


if __name__ == "__main__":
    unittest.main()
