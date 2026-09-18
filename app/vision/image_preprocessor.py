"""Provider-independent image preprocessing implementations."""

from __future__ import annotations

import logging

import numpy as np

from app.models import Frame

LOGGER = logging.getLogger("visionguide.vision.image_preprocessor")


class MildGrayWorldPreprocessor:
    """Apply a bounded, 50% gray-world correction to an image."""

    def __init__(
        self,
        *,
        minimum_factor: float = 0.75,
        maximum_factor: float = 1.35,
        strength: float = 0.5,
    ) -> None:
        if minimum_factor <= 0 or maximum_factor < minimum_factor:
            raise ValueError("invalid gray-world factor bounds")
        if not 0 <= strength <= 1:
            raise ValueError("gray-world strength must be between 0 and 1")
        self.minimum_factor = float(minimum_factor)
        self.maximum_factor = float(maximum_factor)
        self.strength = float(strength)

    def preprocess(self, frame_or_image: object) -> object:
        if isinstance(frame_or_image, Frame):
            metadata = dict(frame_or_image.metadata or {})
            if "image" not in metadata:
                raise ValueError("frame does not contain an image payload")
            metadata["image"] = self._correct_image(metadata["image"])
            return Frame(
                frame_id=frame_or_image.frame_id,
                timestamp=frame_or_image.timestamp,
                metadata=metadata,
            )
        return self._correct_image(frame_or_image)

    def _correct_image(self, image: object) -> np.ndarray:
        if not isinstance(image, np.ndarray):
            raise TypeError("image must be a NumPy array")
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("image must have shape (height, width, 3)")
        if image.shape[0] == 0 or image.shape[1] == 0:
            raise ValueError("image must not be empty")
        if not np.issubdtype(image.dtype, np.number):
            raise TypeError("image values must be numeric")

        channel_means = image.astype(np.float32).mean(axis=(0, 1))
        if not np.all(np.isfinite(channel_means)) or np.any(channel_means <= 0):
            raise ValueError("image channel means must be finite and positive")
        target = float(channel_means.mean())
        full_factors = target / channel_means
        bounded_factors = np.clip(
            full_factors, self.minimum_factor, self.maximum_factor
        )
        applied_factors = 1.0 + self.strength * (bounded_factors - 1.0)
        corrected = image.astype(np.float32) * applied_factors
        return np.clip(corrected, 0, 255).astype(np.uint8)
