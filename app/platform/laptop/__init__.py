"""Laptop-specific platform adapters."""

from .audio import LaptopAudioOutput
from .camera import (
    CameraCaptureError,
    CameraError,
    CameraNotStartedError,
    LaptopCamera,
)
from .microphone import (
    AdaptiveRecordingState,
    LaptopMicrophone,
    MicrophoneCaptureError,
    MicrophoneError,
    MicrophoneNotStartedError,
)

__all__ = [
    "LaptopAudioOutput",
    "CameraCaptureError",
    "CameraError",
    "CameraNotStartedError",
    "LaptopCamera",
    "LaptopMicrophone",
    "AdaptiveRecordingState",
    "MicrophoneCaptureError",
    "MicrophoneError",
    "MicrophoneNotStartedError",
]
