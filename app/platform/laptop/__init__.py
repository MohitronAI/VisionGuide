"""Laptop-specific platform adapters."""

from .camera import (
    CameraCaptureError,
    CameraError,
    CameraNotStartedError,
    LaptopCamera,
)
from .microphone import (
    LaptopMicrophone,
    MicrophoneCaptureError,
    MicrophoneError,
    MicrophoneNotStartedError,
)

__all__ = [
    "CameraCaptureError",
    "CameraError",
    "CameraNotStartedError",
    "LaptopCamera",
    "LaptopMicrophone",
    "MicrophoneCaptureError",
    "MicrophoneError",
    "MicrophoneNotStartedError",
]
