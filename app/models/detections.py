from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class BoundingBox:
    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    bounding_box: BoundingBox
    metadata: Mapping[str, object] | None = None
