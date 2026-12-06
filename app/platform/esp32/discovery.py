"""DNS-SD discovery for VisionGuide ESP32 cameras."""

from __future__ import annotations

import time

CAMERA_SERVICE_TYPE = "_visionguide-camera._tcp.local."


class CameraDiscoveryError(RuntimeError):
    """Raised when DNS-SD discovery cannot identify a unique camera."""


def discover_camera_url(timeout_seconds: float = 2.0) -> str | None:
    """Return the sole discovered camera URL, or None when none is found."""
    try:
        from zeroconf import ServiceBrowser, ServiceListener, Zeroconf
    except ImportError as error:
        raise CameraDiscoveryError(
            "mDNS discovery requires the optional zeroconf package"
        ) from error

    found: dict[str, str] = {}

    class Listener(ServiceListener):
        def add_service(self, zeroconf, service_type, name) -> None:
            info = zeroconf.get_service_info(service_type, name, timeout=1000)
            if info is None:
                return
            addresses = info.parsed_addresses()
            if addresses:
                address = addresses[0]
                if ":" in address:
                    address = f"[{address}]"
                found[name] = f"http://{address}:{info.port}"

        def update_service(self, zeroconf, service_type, name) -> None:
            self.add_service(zeroconf, service_type, name)

        def remove_service(self, zeroconf, service_type, name) -> None:
            found.pop(name, None)

    zeroconf = Zeroconf()
    browser = ServiceBrowser(zeroconf, CAMERA_SERVICE_TYPE, Listener())
    try:
        time.sleep(timeout_seconds)
        if len(found) > 1:
            raise CameraDiscoveryError(
                "multiple VisionGuide cameras found; configure a manual camera URL"
            )
        return next(iter(found.values()), None)
    finally:
        browser.cancel()
        zeroconf.close()
