from dataclasses import dataclass

from .detections import BoundingBox


@dataclass(frozen=True)
class OCRResult:
    """A recognized text region returned by an OCR engine."""

    text: str
    confidence: float
    bounding_box: BoundingBox | None = None
