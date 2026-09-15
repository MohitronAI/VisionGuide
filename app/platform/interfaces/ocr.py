from typing import Protocol, runtime_checkable

from app.models import OCRResult


@runtime_checkable
class OCR(Protocol):
    """Hardware-independent contract for text recognition."""

    def recognize(self, image: object) -> list[OCRResult]:
        ...
