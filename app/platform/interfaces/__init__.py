"""Hardware-independent platform interfaces."""

from .audio import AudioOutput
from .camera import Camera
from .image_preprocessor import ImagePreprocessor
from .microphone import Microphone
from .ocr import OCR
from .speech_to_text import SpeechToText
from .text_to_speech import TextToSpeech
from .vision import VisionUnderstanding

__all__ = [
    "AudioOutput",
    "Camera",
    "ImagePreprocessor",
    "Microphone",
    "OCR",
    "SpeechToText",
    "TextToSpeech",
    "VisionUnderstanding",
]
