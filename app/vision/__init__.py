"""Vision coordination components."""

from .frame_manager import FrameManager
from .object_detector import ObjectDetector
from .ocr_engine import PaddleOCRAdapter
from .smolvlm_analyzer import SmolVLMVisionAdapter
from .vision_analyzer import OpenAIVisionAdapter

__all__ = [
    "FrameManager",
    "ObjectDetector",
    "OpenAIVisionAdapter",
    "PaddleOCRAdapter",
    "SmolVLMVisionAdapter",
]
