"""PaddleOCR adapter behind the hardware-independent OCR contract."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from app.models import BoundingBox, Frame, OCRResult


class PaddleOCRAdapter:
    """Convert PaddleOCR output into VisionGuide OCR results."""

    def __init__(
        self,
        language: str = "en",
        device: str = "cpu",
        backend: Any | None = None,
    ) -> None:
        if not isinstance(language, str) or not language.strip():
            raise ValueError("language must be a non-empty string")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string")

        self.language = language
        self.device = device
        self._backend = backend if backend is not None else self._create_backend()

    def recognize(self, image: object) -> list[OCRResult]:
        """Recognize text in an image or a VisionGuide Frame."""
        image_payload = self._get_image(image)
        raw_results = self._backend.predict(input=image_payload)
        return self._convert_results(raw_results)

    def _create_backend(self) -> Any:
        try:
            from paddleocr import PaddleOCR
        except ImportError as error:
            raise RuntimeError(
                "PaddleOCR is unavailable; install it in the isolated OCR environment"
            ) from error

        return PaddleOCR(lang=self.language, device=self.device)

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

    def _convert_results(self, raw_results: Any) -> list[OCRResult]:
        converted: list[OCRResult] = []
        for result in raw_results or []:
            payload = self._result_mapping(result)
            if payload is not None:
                converted.extend(self._convert_mapping(payload))
            elif isinstance(result, Sequence) and not isinstance(result, (str, bytes)):
                converted.extend(self._convert_legacy_result(result))
        return converted

    @staticmethod
    def _result_mapping(result: Any) -> Mapping[str, Any] | None:
        if isinstance(result, Mapping):
            return result

        payload = getattr(result, "json", None)
        if callable(payload):
            payload = payload()
        if isinstance(payload, str):
            payload = json.loads(payload)
        if isinstance(payload, Mapping):
            return payload

        to_dict = getattr(result, "to_dict", None)
        if callable(to_dict):
            payload = to_dict()
            if isinstance(payload, Mapping):
                return payload
        return None

    def _convert_mapping(self, payload: Mapping[str, Any]) -> list[OCRResult]:
        texts = payload.get("rec_texts", payload.get("texts", []))
        scores = payload.get("rec_scores", payload.get("scores", []))
        boxes = payload.get("rec_polys", payload.get("rec_boxes", payload.get("boxes", [])))
        converted: list[OCRResult] = []
        for index, text in enumerate(texts or []):
            confidence = float(scores[index]) if index < len(scores) else 0.0
            box = self._to_bounding_box(boxes[index]) if index < len(boxes) else None
            converted.append(
                OCRResult(text=str(text), confidence=confidence, bounding_box=box)
            )
        return converted

    def _convert_legacy_result(self, result: Sequence[Any]) -> list[OCRResult]:
        converted: list[OCRResult] = []
        for item in result:
            if not isinstance(item, Sequence) or len(item) < 2:
                continue
            box, recognition = item[0], item[1]
            if not isinstance(recognition, Sequence) or len(recognition) < 2:
                continue
            converted.append(
                OCRResult(
                    text=str(recognition[0]),
                    confidence=float(recognition[1]),
                    bounding_box=self._to_bounding_box(box),
                )
            )
        return converted

    @staticmethod
    def _to_bounding_box(points: Any) -> BoundingBox | None:
        if points is None:
            return None
        if len(points) == 4 and all(
            isinstance(point, Sequence) and len(point) >= 2 for point in points
        ):
            x_values = [float(point[0]) for point in points]
            y_values = [float(point[1]) for point in points]
        elif len(points) >= 4:
            x_values = [float(value) for value in points[0:4:2]]
            y_values = [float(value) for value in points[1:4:2]]
        else:
            return None
        x_min, x_max = min(x_values), max(x_values)
        y_min, y_max = min(y_values), max(y_values)
        return BoundingBox(x=x_min, y=y_min, width=x_max - x_min, height=y_max - y_min)
