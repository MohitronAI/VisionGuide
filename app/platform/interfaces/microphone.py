from typing import Protocol, runtime_checkable


@runtime_checkable
class Microphone(Protocol):
    """Contract for a platform microphone adapter."""

    def start(self) -> None:
        ...

    def capture_audio(self) -> bytes:
        ...

    def stop(self) -> None:
        ...
