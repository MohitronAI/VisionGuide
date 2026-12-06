from dataclasses import dataclass
from enum import Enum


class CommandType(Enum):
    UNKNOWN = "unknown"
    STATUS = "status"
    HELLO = "hello"
    EXIT = "exit"
    CAMERA_ON = "camera_on"
    CAMERA_OFF = "camera_off"
    OBJECT_QUERY = "object_query"
    READ_TEXT = "read_text"
    VISION_QUESTION = "vision_question"
    RELATIONSHIP_QUERY = "relationship_query"
    OBJECT_VERIFICATION = "object_verification"


@dataclass(frozen=True)
class Command:
    raw_input: str
    normalized_text: str | None = None
    action: CommandType = CommandType.UNKNOWN

    def __post_init__(self) -> None:
        if self.normalized_text is None:
            object.__setattr__(self, "normalized_text", self.raw_input.strip().lower())
