import unittest

from app.models import BoundingBox, Frame, OCRResult
from app.platform.interfaces import OCR
from app.vision import PaddleOCRAdapter


class FakeOCRBackend:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def predict(self, input):
        self.calls.append(input)
        return self.results


class OCRTest(unittest.TestCase):
    def test_ocr_result_is_frozen_and_uses_shared_bounding_box(self):
        result = OCRResult("STOP", 0.9, BoundingBox(1, 2, 3, 4))

        self.assertEqual(result.text, "STOP")
        self.assertEqual(result.bounding_box, BoundingBox(1, 2, 3, 4))
        with self.assertRaises(AttributeError):
            result.text = "GO"

    def test_protocol_accepts_compatible_backend(self):
        class FakeEngine:
            def recognize(self, image):
                return []

        self.assertIsInstance(FakeEngine(), OCR)

    def test_converts_multiple_paddle_results_and_preserves_values(self):
        backend = FakeOCRBackend(
            [
                {
                    "rec_texts": ["VISIONGUIDE", "STOP"],
                    "rec_scores": [0.99, 0.81],
                    "rec_polys": [
                        [[10, 20], [110, 20], [110, 60], [10, 60]],
                        [[200, 100], [260, 100], [260, 140], [200, 140]],
                    ],
                }
            ]
        )
        adapter = PaddleOCRAdapter(backend=backend)

        results = adapter.recognize(Frame("frame-1", metadata={"image": "image"}))

        self.assertEqual(
            results,
            [
                OCRResult("VISIONGUIDE", 0.99, BoundingBox(10, 20, 100, 40)),
                OCRResult("STOP", 0.81, BoundingBox(200, 100, 60, 40)),
            ],
        )
        self.assertEqual(backend.calls, ["image"])

    def test_converts_legacy_paddle_result_shape(self):
        backend = FakeOCRBackend(
            [
                [
                    ([[1, 2], [11, 2], [11, 12], [1, 12]], ("EXIT", 0.95)),
                ]
            ]
        )
        adapter = PaddleOCRAdapter(backend=backend)

        self.assertEqual(
            adapter.recognize("image"),
            [OCRResult("EXIT", 0.95, BoundingBox(1, 2, 10, 10))],
        )

    def test_empty_result_returns_empty_list(self):
        self.assertEqual(PaddleOCRAdapter(backend=FakeOCRBackend([])).recognize("image"), [])

    def test_invalid_inputs_raise_clear_errors(self):
        backend = FakeOCRBackend([])
        adapter = PaddleOCRAdapter(backend=backend)

        with self.assertRaisesRegex(ValueError, "image"):
            adapter.recognize(None)
        with self.assertRaisesRegex(ValueError, "image payload"):
            adapter.recognize(Frame("frame-2"))
        with self.assertRaisesRegex(ValueError, "language"):
            PaddleOCRAdapter(language="", backend=backend)
        with self.assertRaisesRegex(ValueError, "device"):
            PaddleOCRAdapter(device="", backend=backend)

    def test_backend_is_reused_for_each_recognition(self):
        backend = FakeOCRBackend([])
        adapter = PaddleOCRAdapter(backend=backend)

        adapter.recognize("first")
        adapter.recognize("second")

        self.assertIs(adapter._backend, backend)
        self.assertEqual(backend.calls, ["first", "second"])


if __name__ == "__main__":
    unittest.main()
