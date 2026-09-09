from typing import Protocol, runtime_checkable

from app.models import Frame


@runtime_checkable
class Camera(Protocol):
    """Contract for a platform camera adapter."""

    def start(self) -> None:
        ...

    def capture_frame(self) -> Frame:
        ...

    def stop(self) -> None:
        ...
