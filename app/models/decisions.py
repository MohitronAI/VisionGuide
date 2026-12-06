from dataclasses import dataclass
from enum import Enum


class CapabilityType(Enum):
    NO_ACTION = "no_action"
    OBJECT_DETECTION = "object_detection"
    OCR = "ocr"
    VISION_QUESTION = "vision_question"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ExecutionDecision:
    capability: CapabilityType
    requires_frame: bool
    requires_question: bool
    question: str | None = None
    instruction: str | None = None
