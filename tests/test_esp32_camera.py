import socket
import unittest

import cv2
import numpy as np

from app.config.settings import Settings
from app.models import Frame
from app.platform.esp32 import (
    Esp32Camera,
    Esp32CameraCaptureError,
    Esp32CameraConnectionError,
    Esp32CameraNotStartedError,
    Esp32CameraService,
)
from app.platform.interfaces import Camera
from app.platform.laptop import LaptopCamera
from app.utils.validation import ConfigurationError
from main import _create_camera


def make_jpeg() -> bytes:
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", image)
    if not success:
        raise RuntimeError("test JPEG encoding failed")
    return encoded.tobytes()


class FakeHttpClient:
    def __init__(self, payload=b"", error=None):
        self.payload = payload
        self.error = error
        self.calls = []

    def get(self, url, timeout_seconds):
        self.calls.append((url, timeout_seconds))
        if self.error is not None:
            raise self.error
        return self.payload


class Esp32CameraTest(unittest.TestCase):
    def test_camera_implements_protocol(self):
        camera = Esp32Camera(
            "http://192.0.2.10",
            http_client=FakeHttpClient(make_jpeg()),
        )

        self.assertIsInstance(camera, Camera)

    def test_capture_before_start_is_rejected(self):
        camera = Esp32Camera(
            "http://192.0.2.10",
            http_client=FakeHttpClient(make_jpeg()),
        )

        with self.assertRaisesRegex(Esp32CameraNotStartedError, "before"):
            camera.capture_frame()

    def test_successful_capture_returns_frame_with_jpeg_and_numpy_image(self):
        jpeg = make_jpeg()
        http = FakeHttpClient(jpeg)
        camera = Esp32Camera(
            "http://192.0.2.10/",
            timeout_seconds=2.5,
            http_client=http,
        )

        camera.start()
        frame = camera.capture_frame()

        self.assertIsInstance(frame, Frame)
        self.assertEqual(frame.frame_id, "esp32-camera-1")
        self.assertIsInstance(frame.metadata["image"], np.ndarray)
        self.assertIs(frame.metadata["jpeg"], jpeg)
        self.assertEqual(frame.metadata["camera_source"], "esp32")
        self.assertEqual(frame.metadata["capture_url"], "http://192.0.2.10/capture")
        self.assertEqual(http.calls, [("http://192.0.2.10/capture", 2.5)])

    def test_frame_ids_increment(self):
        http = FakeHttpClient(make_jpeg())
        camera = Esp32Camera("http://192.0.2.10", http_client=http)
        camera.start()

        first = camera.capture_frame()
        second = camera.capture_frame()

        self.assertEqual(first.frame_id, "esp32-camera-1")
        self.assertEqual(second.frame_id, "esp32-camera-2")

    def test_empty_response_is_rejected(self):
        camera = Esp32Camera("http://192.0.2.10", http_client=FakeHttpClient(b""))
        camera.start()

        with self.assertRaisesRegex(Esp32CameraCaptureError, "no JPEG"):
            camera.capture_frame()

    def test_invalid_jpeg_signature_is_rejected(self):
        camera = Esp32Camera(
            "http://192.0.2.10",
            http_client=FakeHttpClient(b"not-a-jpeg"),
        )
        camera.start()

        with self.assertRaisesRegex(Esp32CameraCaptureError, "invalid JPEG"):
            camera.capture_frame()

    def test_connection_timeout_is_wrapped(self):
        camera = Esp32Camera(
            "http://192.0.2.10",
            http_client=FakeHttpClient(error=socket.timeout("timed out")),
        )
        camera.start()

        with self.assertRaisesRegex(Esp32CameraConnectionError, "timed out"):
            camera.capture_frame()

    def test_stop_is_safe_and_prevents_capture(self):
        camera = Esp32Camera(
            "http://192.0.2.10",
            http_client=FakeHttpClient(make_jpeg()),
        )
        camera.start()
        camera.stop()
        camera.stop()

        with self.assertRaisesRegex(Esp32CameraNotStartedError, "before"):
            camera.capture_frame()

    def test_settings_accept_laptop_source(self):
        settings = Settings(camera_source="laptop", laptop_camera_index=2)

        camera = _create_camera(settings)

        self.assertIsInstance(camera, LaptopCamera)
        self.assertEqual(camera.camera_index, 2)

    def test_settings_accept_esp32_source(self):
        settings = Settings(
            camera_source="esp32",
            esp32_camera_url="http://192.0.2.10",
            esp32_camera_timeout_seconds=3.0,
        )

        camera = _create_camera(settings)

        self.assertIsInstance(camera, Esp32Camera)
        self.assertEqual(camera.capture_url, "http://192.0.2.10/capture")
        self.assertEqual(camera.timeout_seconds, 3.0)
        self.assertIsInstance(camera, Esp32CameraService)

    def test_invalid_camera_settings_are_rejected(self):
        with self.assertRaisesRegex(ConfigurationError, "camera_source"):
            Settings(camera_source="unknown").validate()
        with self.assertRaisesRegex(ConfigurationError, "laptop_camera_index"):
            Settings(laptop_camera_index=-1).validate()
        with self.assertRaisesRegex(ConfigurationError, "esp32_camera_url"):
            Settings(esp32_camera_url="192.0.2.10").validate()
        with self.assertRaisesRegex(ConfigurationError, "timeout"):
            Settings(esp32_camera_timeout_seconds=0).validate()


if __name__ == "__main__":
    unittest.main()
