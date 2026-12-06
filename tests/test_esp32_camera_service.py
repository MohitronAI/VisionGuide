import threading
import time
import unittest
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np

from app.models import Frame
from app.platform.esp32 import Esp32Camera, Esp32CameraService
from app.platform.esp32.camera import Esp32CameraConnectionError
from app.platform.esp32.mjpeg_stream import MjpegStreamError


def make_jpeg(value=0):
    image = np.full((16, 16, 3), value, dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", image)
    if not success:
        raise RuntimeError("test JPEG encoding failed")
    return encoded.tobytes()


class FakeHttpClient:
    def __init__(self, payload, error=None):
        self.payload = payload
        self.error = error
        self.calls = []

    def get(self, url, timeout_seconds):
        self.calls.append((url, timeout_seconds))
        if self.error is not None:
            raise self.error
        return self.payload


class FakeStreamClient:
    def __init__(self, frames=(), failures=()):
        self.frames = list(frames)
        self.failures = list(failures)
        self.urls = []
        self.closed = threading.Event()
        self.frame_sent = threading.Event()

    def iter_jpegs(self, url, timeout_seconds):
        self.urls.append((url, timeout_seconds))
        if self.failures:
            raise self.failures.pop(0)
        for frame in self.frames:
            if self.closed.is_set():
                return
            yield frame
            self.frame_sent.set()
            time.sleep(0.01)
        while not self.closed.wait(0.01):
            if self.frames:
                for frame in self.frames:
                    if self.closed.is_set():
                        return
                    yield frame
                    self.frame_sent.set()
                    time.sleep(0.01)

    def close(self):
        self.closed.set()


class BurstStreamClient(FakeStreamClient):
    def __init__(self, frames):
        super().__init__(frames)
        self.burst_sent = threading.Event()

    def iter_jpegs(self, url, timeout_seconds):
        self.urls.append((url, timeout_seconds))
        for frame in self.frames:
            if self.closed.is_set():
                return
            yield frame
        self.burst_sent.set()
        self.closed.wait()


class Esp32CameraServiceTest(unittest.TestCase):
    def test_is_a_camera_and_keeps_one_shot_capture_when_preview_is_stopped(self):
        jpeg = make_jpeg(30)
        http = FakeHttpClient(jpeg)
        service = Esp32CameraService(
            "http://192.0.2.10",
            http_client=http,
            discovery_enabled=False,
        )

        self.assertIsInstance(service, Esp32Camera)
        service.start()
        frame = service.capture_frame()

        self.assertEqual(frame.metadata["jpeg"], jpeg)
        self.assertEqual(http.calls[0][0], "http://192.0.2.10/capture")
        service.stop()

    def test_preview_and_pipeline_share_one_stream_and_pipeline_gets_fresh_frame(self):
        stream = FakeStreamClient([make_jpeg(80)])
        http = FakeHttpClient(make_jpeg(10))
        service = Esp32CameraService(
            "http://192.0.2.10",
            timeout_seconds=1,
            discovery_enabled=False,
            stream_client=stream,
            http_client=http,
        )

        service.start_preview()
        self.assertTrue(stream.frame_sent.wait(timeout=1))
        frame = service.capture_frame()

        self.assertTrue(frame.frame_id.startswith("esp32-stream-"))
        self.assertEqual(frame.metadata["stream_url"], "http://192.0.2.10/stream")
        self.assertEqual(len(stream.urls), 1)
        self.assertEqual(http.calls, [])
        self.assertEqual(service.get_status(), "Connected")
        self.assertIsInstance(service.get_latest(), np.ndarray)
        service.stop()
        self.assertEqual(service.get_status(), "Stopped")

    def test_discovered_url_is_used_for_stream_and_manual_url_is_fallback(self):
        stream = FakeStreamClient([make_jpeg(60)])
        service = Esp32CameraService(
            "http://192.0.2.10",
            timeout_seconds=1,
            discovery_enabled=True,
            discovery_timeout_seconds=0.1,
            stream_client=stream,
            discover=lambda timeout: "http://192.0.2.44",
        )

        service.start_preview()
        service.capture_frame()

        self.assertEqual(stream.urls[0][0], "http://192.0.2.44/stream")
        service.stop()

    def test_configured_url_is_used_when_discovery_finds_no_camera(self):
        stream = FakeStreamClient([make_jpeg(60)])
        service = Esp32CameraService(
            "http://192.0.2.10",
            timeout_seconds=1,
            discovery_enabled=True,
            discovery_timeout_seconds=0.1,
            stream_client=stream,
            discover=lambda timeout: None,
        )

        service.start_preview()
        service.capture_frame()

        self.assertEqual(stream.urls[0][0], "http://192.0.2.10/stream")
        service.stop()

    def test_reconnects_after_stream_failure(self):
        stream = FakeStreamClient(
            [make_jpeg(90)],
            failures=[MjpegStreamError("connection dropped")],
        )
        service = Esp32CameraService(
            "http://192.0.2.10",
            timeout_seconds=1,
            discovery_enabled=False,
            stream_client=stream,
            reconnect_initial_seconds=0.01,
            reconnect_max_seconds=0.02,
        )

        service.start_preview()
        self.assertTrue(stream.frame_sent.wait(timeout=1))
        frame = service.capture_frame()

        self.assertTrue(frame.frame_id.startswith("esp32-stream-"))
        self.assertGreaterEqual(len(stream.urls), 2)
        service.stop()

    def test_capture_falls_back_to_capture_endpoint_when_stream_has_no_frames(self):
        stream = FakeStreamClient()
        http = FakeHttpClient(make_jpeg(40))
        service = Esp32CameraService(
            "http://192.0.2.10",
            timeout_seconds=0.05,
            discovery_enabled=False,
            stream_client=stream,
            http_client=http,
            reconnect_initial_seconds=0.01,
            reconnect_max_seconds=0.02,
        )

        service.start_preview()
        frame = service.capture_frame()

        self.assertEqual(frame.frame_id, "esp32-camera-1")
        self.assertEqual(http.calls[0][0], "http://192.0.2.10/capture")
        self.assertEqual(len(stream.urls), 1)
        service.stop()

    def test_capture_uses_discovered_url_when_preview_is_not_running(self):
        http = FakeHttpClient(make_jpeg(50))
        service = Esp32CameraService(
            "http://192.0.2.10",
            discovery_enabled=True,
            http_client=http,
            discover=lambda timeout: "http://192.0.2.44",
        )

        service.start()
        frame = service.capture_frame()

        self.assertEqual(frame.metadata["capture_url"], "http://192.0.2.44/capture")
        self.assertEqual(http.calls[0][0], "http://192.0.2.44/capture")
        service.stop()

    def test_capture_reports_endpoint_error_without_falling_back_to_laptop(self):
        http = FakeHttpClient(b"", error=TimeoutError("capture timed out"))
        service = Esp32CameraService(
            "http://192.0.2.10",
            timeout_seconds=0.02,
            discovery_enabled=False,
            stream_client=FakeStreamClient(),
            http_client=http,
            reconnect_initial_seconds=0.01,
            reconnect_max_seconds=0.02,
        )

        service.start_preview()
        with self.assertRaisesRegex(Esp32CameraConnectionError, "timed out"):
            service.capture_frame()
        self.assertEqual(len(http.calls), 1)
        self.assertIn("capture timed out", service.get_status())
        service.stop()

    def test_stale_stream_frame_is_not_exposed_as_latest_preview(self):
        service = Esp32CameraService(
            "http://192.0.2.10",
            discovery_enabled=False,
        )
        service._stream_status = "Connected"
        service._latest_stream_frame = Frame(
            "old-frame",
            timestamp=datetime.now(timezone.utc) - timedelta(seconds=3),
            metadata={"image": np.zeros((16, 16, 3), dtype=np.uint8)},
        )

        self.assertIsNone(service.get_latest_frame())
        self.assertIsNone(service.get_latest())
        self.assertEqual(service.get_status(), "Stale frame")

    def test_stream_error_is_visible_in_connection_status(self):
        service = Esp32CameraService(
            "http://192.0.2.10",
            discovery_enabled=False,
        )
        service._stream_status = "Reconnecting"
        service._stream_error = OSError("camera is unreachable")

        self.assertIn("camera is unreachable", service.get_status())

    def test_preview_retains_only_the_newest_frame_from_a_burst(self):
        frames = [make_jpeg(10), make_jpeg(100), make_jpeg(200)]
        stream = BurstStreamClient(frames)
        service = Esp32CameraService(
            "http://192.0.2.10",
            timeout_seconds=1,
            discovery_enabled=False,
            stream_client=stream,
        )

        service.start_preview()
        self.assertTrue(stream.burst_sent.wait(timeout=1))
        latest = service.get_latest_frame()

        self.assertIsNotNone(latest)
        self.assertEqual(latest.metadata["jpeg"], frames[-1])
        service.stop()

    def test_stop_preview_is_bounded_while_discovery_is_waiting(self):
        discovery_started = threading.Event()
        release_discovery = threading.Event()

        def delayed_discovery(_timeout):
            discovery_started.set()
            release_discovery.wait(timeout=2)
            return None

        service = Esp32CameraService(
            "http://192.0.2.10",
            discovery_enabled=True,
            discovery_timeout_seconds=0.1,
            stream_client=FakeStreamClient(),
            discover=delayed_discovery,
        )

        service.start_preview()
        self.assertTrue(discovery_started.wait(timeout=1))
        started = time.monotonic()
        service.stop_preview()

        self.assertLess(time.monotonic() - started, 1)
        self.assertEqual(service.get_status(), "Stopping")
        with self.assertRaisesRegex(RuntimeError, "still stopping"):
            service.start_preview()

        release_discovery.set()
        thread = service._stream_thread
        self.assertIsNotNone(thread)
        thread.join(timeout=1)
        self.assertFalse(thread.is_alive())
        self.assertEqual(service.get_status(), "Stopped")


if __name__ == "__main__":
    unittest.main()
