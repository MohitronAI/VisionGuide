import unittest

from app.models import BoundingBox, Detection, Frame
from app.vision import ObjectDetector


class FakeBoxes:
    def __init__(self, rows):
        self.xyxy = [row[0:4] for row in rows]
        self.cls = [row[4] for row in rows]
        self.conf = [row[5] for row in rows]

    def __len__(self):
        return len(self.xyxy)


class FakeResult:
    def __init__(self, rows):
        self.boxes = FakeBoxes(rows)


class FakeModel:
    names = {0: "person", 1: "car"}

    def __init__(self, rows):
        self.rows = rows
        self.device = None
        self.verbose = None

    def __call__(self, image, device=None, verbose=False):
        self.device = device
        self.verbose = verbose
        self.image = image
        return [FakeResult(self.rows)]


class ObjectDetectorTest(unittest.TestCase):
    def test_detect_returns_expected_visionguide_detections(self):
        fake_model = FakeModel([[10.0, 20.0, 110.0, 80.0, 0, 0.93]])
        detector = ObjectDetector(fake_model, device="cpu")
        frame = Frame("frame-1", metadata={"image": [[0, 0, 0]]})

        detections = detector.detect(frame)

        self.assertEqual(len(detections), 1)
        self.assertIsInstance(detections[0], Detection)
        self.assertEqual(detections[0].label, "person")
        self.assertAlmostEqual(detections[0].confidence, 0.93)
        self.assertEqual(detections[0].bounding_box, BoundingBox(10.0, 20.0, 100.0, 60.0))
        self.assertEqual(fake_model.device, "cpu")
        self.assertFalse(fake_model.verbose)

    def test_detect_objects_alias_matches_detect(self):
        fake_model = FakeModel([[5.0, 5.0, 15.0, 25.0, 1, 0.81]])
        detector = ObjectDetector(fake_model)
        frame = Frame("frame-2", metadata={"image": [[255, 255, 255]]})

        detections = detector.detect_objects(frame)

        self.assertEqual(detections[0].label, "car")
        self.assertEqual(detections[0].bounding_box.width, 10.0)
        self.assertEqual(detections[0].bounding_box.height, 20.0)

    def test_detect_raises_for_missing_image_payload(self):
        detector = ObjectDetector(FakeModel([[1.0, 2.0, 3.0, 4.0, 0, 0.5]]))

        with self.assertRaisesRegex(ValueError, "image payload"):
            detector.detect(Frame("frame-3"))

    def test_detect_raises_for_invalid_frame_type(self):
        detector = ObjectDetector(FakeModel([[1.0, 2.0, 3.0, 4.0, 0, 0.5]]))

        with self.assertRaisesRegex(TypeError, "Frame"):
            detector.detect("not-a-frame")

    def test_detect_returns_empty_list_when_result_has_no_boxes(self):
        class EmptyModel:
            names = {0: "person"}

            def __call__(self, image, device=None, verbose=False):
                return []

        detector = ObjectDetector(EmptyModel())
        frame = Frame("frame-4", metadata={"image": [[0, 0, 0]]})

        self.assertEqual(detector.detect(frame), [])

    def test_detect_filters_detections_below_default_threshold(self):
        fake_model = FakeModel([[10.0, 20.0, 110.0, 80.0, 0, 0.24]])
        detector = ObjectDetector(fake_model)
        frame = Frame("frame-5", metadata={"image": [[0, 0, 0]]})

        self.assertEqual(detector.detect(frame), [])

    def test_detect_includes_detection_at_threshold_boundary(self):
        fake_model = FakeModel([[10.0, 20.0, 110.0, 80.0, 0, 0.25]])
        detector = ObjectDetector(fake_model)
        frame = Frame("frame-6", metadata={"image": [[0, 0, 0]]})

        detections = detector.detect(frame)
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].confidence, 0.25)

    def test_detect_filters_multiple_detections_with_threshold(self):
        fake_model = FakeModel(
            [
                [10.0, 20.0, 110.0, 80.0, 0, 0.90],
                [20.0, 30.0, 50.0, 60.0, 1, 0.10],
                [40.0, 50.0, 90.0, 90.0, 0, 0.25],
            ]
        )
        detector = ObjectDetector(fake_model, confidence_threshold=0.25)
        frame = Frame("frame-7", metadata={"image": [[0, 0, 0]]})

        detections = detector.detect(frame)
        self.assertEqual(len(detections), 2)
        self.assertEqual([d.label for d in detections], ["person", "person"])
        self.assertEqual([d.confidence for d in detections], [0.9, 0.25])

    def test_detect_accepts_custom_threshold(self):
        fake_model = FakeModel([[10.0, 20.0, 110.0, 80.0, 0, 0.30]])
        detector = ObjectDetector(fake_model, confidence_threshold=0.35)
        frame = Frame("frame-8", metadata={"image": [[0, 0, 0]]})

        self.assertEqual(detector.detect(frame), [])


if __name__ == "__main__":
    unittest.main()
