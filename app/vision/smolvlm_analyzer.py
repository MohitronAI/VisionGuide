"""Opt-in SmolVLM vision-understanding adapter."""

from __future__ import annotations

import io
import logging
import os
import time
from typing import Any

from app.models import Frame, VisionResult

LOGGER = logging.getLogger("visionguide.vision.smolvlm")


class SmolVLMVisionAdapter:
    """Run a locally loaded SmolVLM model behind VisionUnderstanding."""

    def __init__(
        self,
        model_id: str | None = None,
        device: str | None = None,
        max_new_tokens: int = 128,
        processor: Any | None = None,
        model: Any | None = None,
    ) -> None:
        configured_model = model_id or os.getenv(
            "VISION_SMOLVLM_MODEL", "HuggingFaceTB/SmolVLM-500M-Instruct"
        )
        configured_device = device or os.getenv("VISION_SMOLVLM_DEVICE", "auto")
        if not configured_model.strip():
            raise ValueError("VISION_SMOLVLM_MODEL must be a non-empty string")
        if configured_device not in {"auto", "cpu", "cuda"}:
            raise ValueError("VISION_SMOLVLM_DEVICE must be auto, cpu, or cuda")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")

        self.model_id = configured_model
        self.device = configured_device
        self.max_new_tokens = max_new_tokens
        self._processor = processor
        self._model = model
        self._resolved_device: str | None = None
        self.load_seconds: float | None = None

        if self._processor is None or self._model is None:
            self._load_model()

    def analyze(self, image: object, question: str) -> VisionResult:
        """Answer a question about an image, reusing the loaded model."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")

        image_payload = self._get_image(image)
        processor = self._processor
        model = self._model
        if processor is None or model is None:
            raise RuntimeError("SmolVLM model is not initialized")

        try:
            inputs = processor(
                text=question.strip(),
                images=self._to_pil_image(image_payload),
                return_tensors="pt",
            )
            inputs = self._move_inputs(inputs)
            started = time.perf_counter()
            generated_ids = model.generate(
                **inputs, max_new_tokens=self.max_new_tokens
            )
            elapsed = time.perf_counter() - started
            decoded = processor.batch_decode(
                generated_ids, skip_special_tokens=True
            )
        except Exception as error:
            raise RuntimeError("SmolVLM vision inference failed") from error

        if not decoded or not isinstance(decoded[0], str) or not decoded[0].strip():
            raise RuntimeError("SmolVLM response did not contain an answer")
        answer = decoded[0].strip()
        LOGGER.debug(
            "SmolVLM inference model=%s device=%s elapsed_seconds=%.3f",
            self.model_id,
            self._resolved_device or self.device,
            elapsed,
        )
        return VisionResult(answer=answer)

    def _load_model(self) -> None:
        try:
            import torch
            from transformers import AutoModelForVision2Seq, AutoProcessor
        except ImportError as error:
            raise RuntimeError(
                "SmolVLM requires the transformers and torch packages"
            ) from error

        load_started = time.perf_counter()
        resolved_device = self.device
        if resolved_device == "auto":
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if resolved_device == "cuda" else torch.float32
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForVision2Seq.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
        ).to(resolved_device)
        self._model.eval()
        self._resolved_device = resolved_device
        self.load_seconds = time.perf_counter() - load_started
        LOGGER.info(
            "SmolVLM loaded model=%s device=%s elapsed_seconds=%.3f",
            self.model_id,
            resolved_device,
            self.load_seconds,
        )

    def _move_inputs(self, inputs: Any) -> Any:
        device = self._resolved_device
        if device is None:
            return inputs
        if hasattr(inputs, "to"):
            return inputs.to(device)
        if isinstance(inputs, dict):
            return {
                key: value.to(device) if hasattr(value, "to") else value
                for key, value in inputs.items()
            }
        return inputs

    @staticmethod
    def _get_image(image: object) -> object:
        if isinstance(image, Frame):
            metadata = image.metadata or {}
            if "image" not in metadata or metadata["image"] is None:
                raise ValueError("frame does not contain an image payload")
            return metadata["image"]
        if image is None:
            raise ValueError("image must not be None")
        return image

    @staticmethod
    def _to_pil_image(image: object) -> Any:
        try:
            from PIL import Image
        except ImportError as error:
            raise RuntimeError("SmolVLM requires Pillow") from error

        if isinstance(image, Image.Image):
            return image.convert("RGB")
        if isinstance(image, (bytes, bytearray, memoryview)):
            with Image.open(io.BytesIO(bytes(image))) as decoded:
                return decoded.convert("RGB")
        try:
            import numpy as np
        except ImportError as error:
            raise ValueError("image must be a PIL image or image bytes") from error
        if isinstance(image, np.ndarray):
            return Image.fromarray(image).convert("RGB")
        raise ValueError("image must be a PIL image, image bytes, or NumPy array")
