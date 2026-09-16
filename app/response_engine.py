"""Convert capability outcomes into deterministic user-facing responses."""

from __future__ import annotations

from typing import TypeAlias

from app.models import (
    CapabilityType,
    Detection,
    ExecutionDecision,
    OCRResult,
    Response,
    ResponseType,
    VisionResult,
)

CapabilityResult: TypeAlias = list[Detection] | list[OCRResult] | VisionResult


class ResponseEngine:
    """Format capability results without executing any capability."""

    def respond(
        self,
        decision: ExecutionDecision,
        result: CapabilityResult | None = None,
        error: BaseException | None = None,
    ) -> Response:
        if not isinstance(decision, ExecutionDecision):
            raise TypeError("decision must be an ExecutionDecision")
        if result is not None and error is not None:
            raise ValueError("result and error cannot both be provided")
        if error is not None and not isinstance(error, BaseException):
            raise TypeError("error must be a BaseException")

        capability = decision.capability
        if not isinstance(capability, CapabilityType):
            raise TypeError("decision capability must be a CapabilityType")

        if error is not None:
            return self._error_response(capability)

        if capability is CapabilityType.OBJECT_DETECTION:
            detections = self._require_result(result, list, "object detections")
            if not all(isinstance(item, Detection) for item in detections):
                raise TypeError("object detection result must be list[Detection]")
            labels = [item.label.strip() for item in detections if item.label.strip()]
            text = "I don't see any objects." if not labels else f"I see: {', '.join(labels)}."
            return self._info_response(text, capability, len(labels))

        if capability is CapabilityType.OCR:
            ocr_results = self._require_result(result, list, "OCR results")
            if not all(isinstance(item, OCRResult) for item in ocr_results):
                raise TypeError("OCR result must be list[OCRResult]")
            text_parts = [item.text.strip() for item in ocr_results if item.text.strip()]
            text = "I couldn't read any text." if not text_parts else f"I read: {' '.join(text_parts)}."
            return self._info_response(text, capability, len(text_parts))

        if capability is CapabilityType.VISION_QUESTION:
            if not isinstance(result, VisionResult):
                raise TypeError("vision question result must be a VisionResult")
            answer = result.answer.strip()
            if not answer:
                return self._error_response(capability)
            return self._info_response(answer, capability)

        if capability is CapabilityType.NO_ACTION:
            self._require_no_result(result)
            return self._info_response("Nothing to do.", capability)

        if capability is CapabilityType.UNKNOWN:
            self._require_no_result(result)
            return self._info_response("I didn't understand that request.", capability)

        raise ValueError("unsupported capability")

    @staticmethod
    def _require_result(result: object, expected_type: type, description: str) -> object:
        if not isinstance(result, expected_type):
            raise TypeError(f"{description} result is required")
        return result

    @staticmethod
    def _require_no_result(result: object) -> None:
        if result is not None:
            raise TypeError("this capability does not accept a result")

    @staticmethod
    def _info_response(
        text: str, capability: CapabilityType, count: int | None = None
    ) -> Response:
        metadata: dict[str, object] = {"capability": capability.value}
        if count is not None:
            metadata["count"] = count
        return Response(text=text, response_type=ResponseType.INFO, metadata=metadata)

    @staticmethod
    def _error_response(capability: CapabilityType) -> Response:
        messages = {
            CapabilityType.OBJECT_DETECTION: "I couldn't identify objects right now.",
            CapabilityType.OCR: "I couldn't read the text right now.",
            CapabilityType.VISION_QUESTION: "I couldn't answer that question right now.",
        }
        text = messages.get(capability, "I couldn't complete that request right now.")
        return Response(
            text=text,
            response_type=ResponseType.ERROR,
            metadata={"capability": capability.value},
        )
