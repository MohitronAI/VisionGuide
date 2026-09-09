"""Hardware-independent platform interfaces."""

from .audio import AudioOutput
from .camera import Camera
from .microphone import Microphone

__all__ = ["AudioOutput", "Camera", "Microphone"]
