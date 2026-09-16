from typing import Protocol, runtime_checkable

from app.models import AudioData


@runtime_checkable
class Microphone(Protocol):
    """Contract for a platform microphone adapter."""

    def start(self) -> None:
        ...

    def capture_audio(self, duration_seconds: float = 3.0) -> AudioData:
        ...

    def stop(self) -> None:
        ...
