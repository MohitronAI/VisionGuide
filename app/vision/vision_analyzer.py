"""OpenAI vision-understanding adapter behind the provider-independent contract."""

from __future__ import annotations

import base64
import logging
import os
import time
from typing import Any

from app.models import Frame, VisionResult

LOGGER = logging.getLogger("visionguide.vision.openai")


class OpenAIVisionAdapter:
    """Send an image and question to the OpenAI Responses API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: Any | None = None,
    ) -> None:
        configured_key = api_key if api_key is not None else os.getenv("VISION_API_KEY")
        configured_model = model if model is not None else os.getenv(
            "VISION_MODEL", "gpt-4o-mini"
        )
        if client is None and (not isinstance(configured_key, str) or not configured_key.strip()):
            raise ValueError(
                "VISION_API_KEY must be configured when no OpenAI client is provided"
            )
        if not isinstance(configured_model, str) or not configured_model.strip():
            raise ValueError("VISION_MODEL must be a non-empty string")

        self.model = configured_model
        self._client = client if client is not None else self._create_client(configured_key)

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

        image_payload = self._get_image(image)
        image_url = self._to_image_url(image_payload)
        prompt = self._build_prompt(question, instruction)
        request = [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": image_url},
                ],
            }
        ]
        request_started = time.perf_counter()
        try:
            response = self._client.responses.create(model=self.model, input=request)
        except Exception as error:
            raise RuntimeError("OpenAI vision request failed") from error
        finally:
            LOGGER.debug(
                "OpenAI Vision request elapsed_seconds=%.3f",
                time.perf_counter() - request_started,
            )

        answer = self._extract_answer(response)
        if not answer:
            raise RuntimeError("OpenAI vision response did not contain an answer")
        return VisionResult(answer=answer)

    @staticmethod
    def _create_client(api_key: str) -> Any:
        try:
            from openai import OpenAI
        except ImportError as error:
            raise RuntimeError(
                "OpenAI SDK is unavailable; install the project requirements"
            ) from error
        return OpenAI(api_key=api_key)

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
    def _to_image_url(image: object) -> str:
        if isinstance(image, str):
            if image.startswith(("data:image/", "http://", "https://")):
                return image
            raise ValueError("image string must be a data URL or HTTP(S) URL")

        if isinstance(image, (bytes, bytearray, memoryview)):
            # Raw bytes are treated as JPEG bytes.
            encoded = base64.b64encode(bytes(image)).decode("ascii")
            return f"data:image/jpeg;base64,{encoded}"

        try:
            import cv2
            import numpy as np
        except ImportError as error:
            raise ValueError("image must be bytes, a URL, or an encodable image") from error

        if isinstance(image, np.ndarray):
            # NumPy/OpenCV images are encoded as JPEG by the adapter.
            success, encoded_image = cv2.imencode(".jpg", image)
            if not success:
                raise ValueError("image could not be encoded as JPEG")
            encoded = base64.b64encode(encoded_image.tobytes()).decode("ascii")
            return f"data:image/jpeg;base64,{encoded}"
        raise ValueError("image must be bytes, a URL, or an encodable image")

    @staticmethod
    def _extract_answer(response: Any) -> str:
        answer = getattr(response, "output_text", None)
        if isinstance(answer, str):
            return answer.strip()
        if isinstance(response, dict) and isinstance(response.get("output_text"), str):
            return response["output_text"].strip()
        raise RuntimeError("OpenAI vision response had an unsupported format")
