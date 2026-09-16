import unittest

from app.models import (
    BoundingBox,
    CapabilityType,
    Detection,
    ExecutionDecision,
    OCRResult,
    ResponseType,
    VisionResult,
)
from app.response_engine import ResponseEngine


class ResponseEngineTest(unittest.TestCase):
    def setUp(self):
        self.engine = ResponseEngine()

    @staticmethod
    def decision(capability):
        return ExecutionDecision(
            capability=capability,
            requires_frame=capability
            in {
                CapabilityType.OBJECT_DETECTION,
                CapabilityType.OCR,
                CapabilityType.VISION_QUESTION,
            },
            requires_question=capability is CapabilityType.VISION_QUESTION,
        )

    def test_formats_multiple_detections_in_order(self):
        result = self.engine.respond(
            self.decision(CapabilityType.OBJECT_DETECTION),
            [
                Detection(" person ", 0.9, BoundingBox(0, 0, 1, 1)),
                Detection("car", 0.8, BoundingBox(1, 1, 1, 1)),
            ],
        )

        self.assertEqual(result.text, "I see: person, car.")
        self.assertEqual(result.response_type, ResponseType.INFO)
        self.assertEqual(result.metadata, {"capability": "object_detection", "count": 2})

    def test_empty_detections_have_an_info_response(self):
        result = self.engine.respond(
            self.decision(CapabilityType.OBJECT_DETECTION), []
        )

        self.assertEqual(result.text, "I don't see any objects.")
        self.assertEqual(result.response_type, ResponseType.INFO)
        self.assertEqual(result.metadata["count"], 0)

    def test_formats_multiple_ocr_results_and_ignores_empty_text(self):
        result = self.engine.respond(
            self.decision(CapabilityType.OCR),
            [OCRResult(" VISIONGUIDE ", 0.9), OCRResult(" ", 0.5), OCRResult("STOP", 0.8)],
        )

        self.assertEqual(result.text, "I read: VISIONGUIDE STOP.")
        self.assertEqual(result.metadata, {"capability": "ocr", "count": 2})

    def test_empty_ocr_results_have_an_info_response(self):
        result = self.engine.respond(self.decision(CapabilityType.OCR), [])

        self.assertEqual(result.text, "I couldn't read any text.")
        self.assertEqual(result.response_type, ResponseType.INFO)
        self.assertEqual(result.metadata["count"], 0)

    def test_passes_through_non_empty_vision_answer(self):
        result = self.engine.respond(
            self.decision(CapabilityType.VISION_QUESTION),
            VisionResult("  There is a chair.  "),
        )

        self.assertEqual(result.text, "There is a chair.")
        self.assertEqual(result.response_type, ResponseType.INFO)

    def test_empty_vision_answer_is_an_error(self):
        result = self.engine.respond(
            self.decision(CapabilityType.VISION_QUESTION), VisionResult(" ")
        )

        self.assertEqual(result.text, "I couldn't answer that question right now.")
        self.assertEqual(result.response_type, ResponseType.ERROR)

    def test_no_action_and_unknown(self):
        no_action = self.engine.respond(self.decision(CapabilityType.NO_ACTION))
        unknown = self.engine.respond(self.decision(CapabilityType.UNKNOWN))

        self.assertEqual(no_action.text, "Nothing to do.")
        self.assertEqual(unknown.text, "I didn't understand that request.")
        self.assertEqual(no_action.response_type, ResponseType.INFO)
        self.assertEqual(unknown.response_type, ResponseType.INFO)

    def test_capability_errors_use_stable_error_responses(self):
        for capability, expected in (
            (
                CapabilityType.OBJECT_DETECTION,
                "I couldn't identify objects right now.",
            ),
            (CapabilityType.OCR, "I couldn't read the text right now."),
            (
                CapabilityType.VISION_QUESTION,
                "I couldn't answer that question right now.",
            ),
            (CapabilityType.NO_ACTION, "I couldn't complete that request right now."),
        ):
            with self.subTest(capability=capability):
                response = self.engine.respond(
                    self.decision(capability), error=RuntimeError("provider failure")
                )
                self.assertEqual(response.text, expected)
                self.assertEqual(response.response_type, ResponseType.ERROR)

    def test_rejects_invalid_combinations_and_result_types(self):
        decision = self.decision(CapabilityType.OCR)

        with self.assertRaisesRegex(TypeError, "ExecutionDecision"):
            self.engine.respond(None)
        with self.assertRaisesRegex(ValueError, "both"):
            self.engine.respond(decision, [], RuntimeError("failed"))
        with self.assertRaisesRegex(TypeError, "OCR results"):
            self.engine.respond(decision, VisionResult("answer"))
        with self.assertRaisesRegex(TypeError, "required"):
            self.engine.respond(decision)
        with self.assertRaisesRegex(TypeError, "does not accept"):
            self.engine.respond(self.decision(CapabilityType.UNKNOWN), [])

    def test_is_stateless_and_deterministic(self):
        decision = self.decision(CapabilityType.OCR)
        result = [OCRResult("STOP", 0.9)]

        first = self.engine.respond(decision, result)
        second = self.engine.respond(decision, result)

        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
