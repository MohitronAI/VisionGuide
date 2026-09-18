"""Vision coordination components."""

from .frame_manager import FrameManager
from .gemini_vision_analyzer import GeminiVisionAdapter
from .image_preprocessor import MildGrayWorldPreprocessor
from .object_detector import ObjectDetector
from .ocr_engine import PaddleOCRAdapter
from .vision_analyzer import OpenAIVisionAdapter

__all__ = [
    "FrameManager",
    "GeminiVisionAdapter",
    "MildGrayWorldPreprocessor",
    "ObjectDetector",
    "OpenAIVisionAdapter",
    "PaddleOCRAdapter",
]
