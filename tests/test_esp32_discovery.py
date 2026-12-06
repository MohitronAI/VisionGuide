import sys
import types
import unittest
from unittest.mock import patch

from app.platform.esp32.discovery import (
    CAMERA_SERVICE_TYPE,
    CameraDiscoveryError,
    discover_camera_url,
)


class FakeInfo:
    port = 80

    def parsed_addresses(self):
        return ["192.0.2.20"]


class FakeZeroconf:
    def get_service_info(self, service_type, name, timeout):
        return FakeInfo()

    def close(self):
        pass


class FakeBrowser:
    names = ["VisionGuide Camera"]

    def __init__(self, zeroconf, service_type, listener):
        self.zeroconf = zeroconf
        self.service_type = service_type
        self.listener = listener
        for name in self.names:
            listener.add_service(zeroconf, service_type, name)

    def cancel(self):
        pass


class FakeServiceListener:
    pass


class Esp32DiscoveryTest(unittest.TestCase):
    def test_discovers_camera_http_url(self):
        module = types.SimpleNamespace(
            ServiceBrowser=FakeBrowser,
            ServiceListener=FakeServiceListener,
            Zeroconf=FakeZeroconf,
        )
        with patch.dict(sys.modules, {"zeroconf": module}):
            url = discover_camera_url(timeout_seconds=0.001)

        self.assertEqual(url, "http://192.0.2.20:80")
        self.assertEqual(CAMERA_SERVICE_TYPE, "_visionguide-camera._tcp.local.")

    def test_rejects_ambiguous_camera_discovery(self):
        original_names = FakeBrowser.names
        FakeBrowser.names = ["Camera one", "Camera two"]
        module = types.SimpleNamespace(
            ServiceBrowser=FakeBrowser,
            ServiceListener=FakeServiceListener,
            Zeroconf=FakeZeroconf,
        )
        try:
            with patch.dict(sys.modules, {"zeroconf": module}):
                with self.assertRaisesRegex(CameraDiscoveryError, "multiple"):
                    discover_camera_url(timeout_seconds=0.001)
        finally:
            FakeBrowser.names = original_names


if __name__ == "__main__":
    unittest.main()
