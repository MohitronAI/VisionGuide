from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping


class ResponseType(Enum):
    INFO = "info"
    STATUS = "status"
    ERROR = "error"


@dataclass(frozen=True)
class Response:
    text: str
    response_type: ResponseType = ResponseType.INFO
    metadata: Mapping[str, object] = field(default_factory=dict)
