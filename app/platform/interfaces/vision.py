from typing import Protocol, runtime_checkable

from app.models import VisionResult


@runtime_checkable
class VisionUnderstanding(Protocol):
    """Provider-independent contract for answering questions about images."""

    def analyze(
        self,
        image: object,
        question: str,
        instruction: str | None = None,
    ) -> VisionResult:
        ...
