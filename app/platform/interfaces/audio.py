from typing import Protocol, runtime_checkable


@runtime_checkable
class AudioOutput(Protocol):
    """Contract for a platform audio-output adapter."""

    def start(self) -> None:
        ...

    def play(self, audio_data: bytes) -> None:
        ...

    def stop(self) -> None:
        ...
