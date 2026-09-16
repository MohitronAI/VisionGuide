from dataclasses import dataclass


@dataclass(frozen=True)
class VisionResult:
    """Provider-independent answer from a vision-understanding backend."""

    answer: str
