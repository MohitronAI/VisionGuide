from dataclasses import dataclass, field
from datetime import datetime
from typing import Mapping


@dataclass(frozen=True)
class Frame:
    """Minimal representation of a captured frame."""

    frame_id: str
    timestamp: datetime | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)
