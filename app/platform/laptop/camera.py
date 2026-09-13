"""OpenCV-backed laptop webcam adapter."""

from collections.abc import Callable
from datetime import datetime, timezone
import logging
from typing import Protocol

import cv2

from app.models import Frame

LOGGER = logging.getLogger("visionguide.platform.laptop.camera")


class CaptureBackend(Protocol):
    """Subset of the OpenCV capture API used by the adapter."""

    def isOpened(self) -> bool:
        ...

    def read(self) -> tuple[bool, object]:
        ...

    def release(self) -> None:
        ...


class CameraError(RuntimeError):
    """Base error for laptop camera failures."""


class CameraNotStartedError(CameraError):
    """Raised when a frame is requested before the camera is started."""


class CameraCaptureError(CameraError):
    """Raised when the camera cannot provide a frame."""


class LaptopCamera:
    """Camera adapter that converts one laptop webcam capture into a Frame."""

    def __init__(
        self,
        camera_index: int = 0,
        capture_factory: Callable[[int], CaptureBackend] | None = None,
    ) -> None:
        self.camera_index = camera_index
        self._capture_factory = capture_factory or cv2.VideoCapture
        self._capture: CaptureBackend | None = None
        self._frame_number = 0

    def start(self) -> None:
        """Open the configured webcam or raise an explicit camera error."""
        if self._capture is not None:
            return

        capture = self._capture_factory(self.camera_index)
        if not capture.isOpened():
            capture.release()
            raise CameraError(
                f"laptop camera {self.camera_index} could not be opened"
            )

        self._capture = capture
        LOGGER.info("laptop camera %s started", self.camera_index)

    def capture_frame(self) -> Frame:
        """Capture one image and return it in the shared Frame model."""
        capture = self._capture
        if capture is None:
            raise CameraNotStartedError(
                "cannot capture a frame before the laptop camera is started"
            )

        success, image = capture.read()
        if not success or image is None:
            raise CameraCaptureError("laptop camera frame capture failed")

        self._frame_number += 1
        return Frame(
            frame_id=f"laptop-camera-{self._frame_number}",
            timestamp=datetime.now(timezone.utc),
            metadata={
                "image": image,
                "camera_index": self.camera_index,
            },
        )

    def stop(self) -> None:
        """Release the webcam; stopping an already stopped camera is safe."""
        capture = self._capture
        self._capture = None
        if capture is None:
            return

        capture.release()
        LOGGER.info("laptop camera %s stopped", self.camera_index)
