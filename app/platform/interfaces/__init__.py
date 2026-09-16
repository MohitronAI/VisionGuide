"""Hardware-independent platform interfaces."""

from .audio import AudioOutput
from .camera import Camera
from .microphone import Microphone
from .ocr import OCR
from .speech_to_text import SpeechToText
from .vision import VisionUnderstanding

__all__ = [
    "AudioOutput",
    "Camera",
    "Microphone",
    "OCR",
    "SpeechToText",
    "VisionUnderstanding",
]
