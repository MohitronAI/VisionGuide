"""HTTP-backed ESP32-S3 camera adapter."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import socket
from typing import Protocol
from urllib import error as urlerror
from urllib import request as urlrequest

import cv2
import numpy as np

from app.models import Frame

LOGGER = logging.getLogger("visionguide.platform.esp32.camera")


class Esp32CameraError(RuntimeError):
    """Base error for ESP32 camera failures."""


class Esp32CameraNotStartedError(Esp32CameraError):
    """Raised when capture is requested before the adapter is started."""


class Esp32CameraConnectionError(Esp32CameraError):
    """Raised when the ESP32 endpoint cannot be reached."""


class Esp32CameraCaptureError(Esp32CameraError):
    """Raised when the ESP32 returns an unusable response or image."""


class HttpClient(Protocol):
    def get(self, url: str, timeout_seconds: float) -> bytes:
        ...


class UrllibHttpClient:
    """Small HTTP client for a one-request JPEG endpoint."""

    def get(self, url: str, timeout_seconds: float) -> bytes:
        request = urlrequest.Request(url, headers={"Accept": "image/jpeg"})
        with urlrequest.urlopen(request, timeout=timeout_seconds) as response:
            status = response.getcode()
            if status is not None and not 200 <= status < 300:
                raise Esp32CameraConnectionError(
                    f"ESP32 camera returned HTTP status {status}"
                )
            content_type = response.headers.get("Content-Type", "")
            if content_type and "image/jpeg" not in content_type.lower():
                raise Esp32CameraCaptureError(
                    f"ESP32 camera returned unsupported content type: {content_type}"
                )
            return response.read()


class Esp32Camera:
    """Fetch a JPEG from an ESP32 camera endpoint and return a VisionGuide Frame."""

    def __init__(
        self,
        base_url: str,
        timeout_seconds: float = 5.0,
        http_client: HttpClient | None = None,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty string")
        if not base_url.lower().startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        if not isinstance(timeout_seconds, (int, float)) or isinstance(
            timeout_seconds, bool
        ):
            raise TypeError("timeout_seconds must be numeric")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")

        self.base_url = base_url.strip().rstrip("/")
        self.capture_url = f"{self.base_url}/capture"
        self.timeout_seconds = float(timeout_seconds)
        self._http_client = http_client or UrllibHttpClient()
        self._started = False
        self._frame_number = 0

    def start(self) -> None:
        """Mark the HTTP camera source ready; no persistent connection is used."""
        self._started = True
        LOGGER.info("ESP32 camera source ready: %s", self.capture_url)

    def capture_frame(self) -> Frame:
        """Fetch and validate one JPEG frame."""
        return self._capture_from_base_url(self.base_url)

    def _capture_from_base_url(self, base_url: str) -> Frame:
        """Fetch one JPEG from a resolved camera URL."""
        if not self._started:
            raise Esp32CameraNotStartedError(
                "cannot capture a frame before the ESP32 camera is started"
            )

        capture_url = f"{base_url.rstrip('/')}/capture"
        try:
            jpeg_bytes = self._http_client.get(
                capture_url,
                timeout_seconds=self.timeout_seconds,
            )
        except Esp32CameraError:
            raise
        except (TimeoutError, socket.timeout, urlerror.URLError) as error:
            raise Esp32CameraConnectionError(
                f"ESP32 camera request timed out or failed: {error}"
            ) from error
        except OSError as error:
            raise Esp32CameraConnectionError(
                f"ESP32 camera connection failed: {error}"
            ) from error

        if not isinstance(jpeg_bytes, bytes) or not jpeg_bytes:
            raise Esp32CameraCaptureError("ESP32 camera returned no JPEG data")
        if not jpeg_bytes.startswith(b"\xff\xd8") or not jpeg_bytes.endswith(b"\xff\xd9"):
            raise Esp32CameraCaptureError("ESP32 camera returned invalid JPEG data")

        encoded = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise Esp32CameraCaptureError("ESP32 camera JPEG could not be decoded")

        self._frame_number += 1
        return Frame(
            frame_id=f"esp32-camera-{self._frame_number}",
            timestamp=datetime.now(timezone.utc),
            metadata={
                "image": image,
                "jpeg": jpeg_bytes,
                "camera_source": "esp32",
                "capture_url": capture_url,
            },
        )

    def stop(self) -> None:
        """Clear the ready state; each capture is independent and stateless."""
        self._started = False
        LOGGER.info("ESP32 camera source stopped")
