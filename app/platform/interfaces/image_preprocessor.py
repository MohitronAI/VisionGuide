from typing import Protocol


class ImagePreprocessor(Protocol):
    """Transform a captured image or Frame without changing its input."""

    def preprocess(self, frame_or_image: object) -> object:
        ...
