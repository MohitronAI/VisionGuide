"""Laptop-specific platform adapters."""

from .camera import (
    CameraCaptureError,
    CameraError,
    CameraNotStartedError,
    LaptopCamera,
)

__all__ = [
    "CameraCaptureError",
    "CameraError",
    "CameraNotStartedError",
    "LaptopCamera",
]
