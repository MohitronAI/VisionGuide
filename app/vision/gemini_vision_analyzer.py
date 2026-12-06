"""Gemini vision-understanding adapter."""

from __future__ import annotations

import base64
import logging
import os
import time
from typing import Any

from app.models import Frame, VisionResult

LOGGER = logging.getLogger("visionguide.vision.gemini")


class GeminiVisionAdapter:
    """Send an image and question to Gemini's Interactions API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: Any | None = None,
    ) -> None:
        configured_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY")
        configured_model = model if model is not None else os.getenv(
            "VISION_MODEL", "gemini-3.6-flash"
        )
        if client is None and (
            not isinstance(configured_key, str) or not configured_key.strip()
        ):
            raise ValueError(
                "GEMINI_API_KEY must be configured when no Gemini client is provided"
            )
        if not isinstance(configured_model, str) or not configured_model.strip():
            raise ValueError("VISION_MODEL must be a non-empty string")

        self.model = configured_model
        self._client = client if client is not None else self._create_client(configured_key)

    @staticmethod
    def _build_prompt(question: str, instruction: str | None = None) -> str:
        question_text = question.strip()
        if not instruction or not instruction.strip():
            return question_text
        return f"{instruction.strip()} User question: {question_text}"

    def analyze(
        self,
        image: object,
        question: str,
        instruction: str | None = None,
    ) -> VisionResult:
        """Answer a natural-language question about an image or Frame."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")

        image_data, mime_type = self._to_image_data(self._get_image(image))
        prompt = self._build_prompt(question, instruction)
        request = [
            {"type": "text", "text": prompt},
            {"type": "image", "data": image_data, "mime_type": mime_type},
        ]
        request_started = time.perf_counter()
        try:
            response = self._client.interactions.create(
                model=self.model,
                input=request,
            )
        except Exception as error:
            raise RuntimeError("Gemini vision request failed") from error
        finally:
            LOGGER.debug(
                "Gemini Vision request elapsed_seconds=%.3f",
                time.perf_counter() - request_started,
            )

        answer = self._extract_answer(response)
        if not answer:
            raise RuntimeError("Gemini vision response did not contain an answer")
        return VisionResult(answer=answer)

    @staticmethod
    def _create_client(api_key: str) -> Any:
        try:
            from google import genai
        except ImportError as error:
            raise RuntimeError(
                "Google GenAI SDK is unavailable; install the project requirements"
            ) from error
        return genai.Client(api_key=api_key)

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
    def _to_image_data(image: object) -> tuple[str, str]:
        if isinstance(image, (bytes, bytearray, memoryview)):
            return base64.b64encode(bytes(image)).decode("ascii"), "image/jpeg"

        try:
            import cv2
            import numpy as np
        except ImportError as error:
            raise ValueError("image must be bytes or an encodable image") from error

        if isinstance(image, np.ndarray):
            success, encoded_image = cv2.imencode(".jpg", image)
            if not success:
                raise ValueError("image could not be encoded as JPEG")
            return (
                base64.b64encode(encoded_image.tobytes()).decode("ascii"),
                "image/jpeg",
            )
        raise ValueError("image must be bytes or an encodable image")

    @staticmethod
    def _extract_answer(response: Any) -> str:
        answer = getattr(response, "output_text", None)
        if isinstance(answer, str):
            return answer.strip()
        if isinstance(response, dict) and isinstance(response.get("output_text"), str):
            return response["output_text"].strip()
        raise RuntimeError("Gemini vision response had an unsupported format")
