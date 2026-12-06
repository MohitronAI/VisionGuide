"""Gemini vision-understanding adapter."""

from __future__ import annotations

import base64
import logging
import math
import os
import time
from typing import Any

import httpx

from app.models import Frame, VisionResult

LOGGER = logging.getLogger("visionguide.vision.gemini")


class GeminiVisionTimeoutError(TimeoutError):
    """Raised when a bounded Gemini vision request exceeds its timeout."""


class GeminiVisionAdapter:
    """Send an image and question to Gemini's Interactions API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: Any | None = None,
        request_timeout_seconds: float = 20.0,
        request_attempts: int = 2,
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
        if (
            not isinstance(request_timeout_seconds, (int, float))
            or isinstance(request_timeout_seconds, bool)
            or not math.isfinite(request_timeout_seconds)
            or not 1 <= request_timeout_seconds <= 60
        ):
            raise ValueError("request_timeout_seconds must be between 1 and 60")
        if (
            not isinstance(request_attempts, int)
            or isinstance(request_attempts, bool)
            or request_attempts not in {1, 2}
        ):
            raise ValueError("request_attempts must be 1 or 2")

        self.model = configured_model
        self._client = (
            client
            if client is not None
            else self._create_client(
                configured_key,
                int(request_timeout_seconds * 1000),
                request_attempts,
            )
        )

    @staticmethod
    def _build_prompt(question: str, instruction: str | None = None) -> str:
        question_text = question.strip()
        output_guidance = (
            "Respond in concise plain text suitable for speech. No Markdown. No bullets."
        )
        if not instruction or not instruction.strip():
            return f"{output_guidance} User question: {question_text}"
        return f"{instruction.strip()} {output_guidance} User question: {question_text}"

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
        except (TimeoutError, httpx.TimeoutException) as error:
            raise GeminiVisionTimeoutError(
                "Gemini vision request timed out"
            ) from error
        except Exception as error:
            if (
                getattr(error, "code", None) == 408
                or getattr(error, "status_code", None) == 408
            ):
                raise GeminiVisionTimeoutError(
                    "Gemini vision request timed out"
                ) from error
            raise RuntimeError("Gemini vision request failed") from error
        finally:
            LOGGER.info(
                "Gemini API request (network and generation) elapsed_seconds=%.3f",
                time.perf_counter() - request_started,
            )

        response_started = time.perf_counter()
        answer = self._extract_answer(response)
        LOGGER.debug(
            "Gemini response extraction elapsed_seconds=%.3f",
            time.perf_counter() - response_started,
        )
        if not answer:
            raise RuntimeError("Gemini vision response did not contain an answer")
        return VisionResult(answer=answer)

    @staticmethod
    def _create_client(
        api_key: str, timeout_ms: int, request_attempts: int
    ) -> Any:
        try:
            from google import genai
            from google.genai import types
        except ImportError as error:
            raise RuntimeError(
                "Google GenAI SDK is unavailable; install the project requirements"
            ) from error
        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=timeout_ms,
                retry_options=types.HttpRetryOptions(
                    # The installed Interactions transport maps this to max_retries.
                    attempts=request_attempts - 1,
                    initial_delay=0.5,
                    max_delay=1.0,
                    exp_base=2.0,
                    jitter=0.1,
                ),
            ),
        )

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
