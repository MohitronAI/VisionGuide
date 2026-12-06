"""ESP32-specific platform adapters."""

from .camera import (
    Esp32Camera,
    Esp32CameraConnectionError,
    Esp32CameraCaptureError,
    Esp32CameraError,
    Esp32CameraNotStartedError,
)
from .camera_service import Esp32CameraService

__all__ = [
    "Esp32Camera",
    "Esp32CameraService",
    "Esp32CameraConnectionError",
    "Esp32CameraCaptureError",
    "Esp32CameraError",
    "Esp32CameraNotStartedError",
]
