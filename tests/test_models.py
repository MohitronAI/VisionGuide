import unittest
from datetime import datetime, timezone

from app.models import (
    BoundingBox,
    Command,
    CommandType,
    Detection,
    Frame,
    Response,
    ResponseType,
)


class ModelTest(unittest.TestCase):
    def test_frame_can_be_constructed_with_optional_metadata(self):
        timestamp = datetime.now(timezone.utc)

        frame = Frame("frame-1", timestamp, {"source": "test"})

        self.assertEqual(frame.frame_id, "frame-1")
        self.assertEqual(frame.timestamp, timestamp)
        self.assertEqual(frame.metadata["source"], "test")
        self.assertEqual(Frame("frame-2").metadata, {})

    def test_command_preserves_raw_input_and_normalizes_by_default(self):
        command = Command("  Status  ")

        self.assertEqual(command.raw_input, "  Status  ")
        self.assertEqual(command.normalized_text, "status")
        self.assertEqual(command.action, CommandType.UNKNOWN)

    def test_command_can_include_an_action(self):
        command = Command("status", "status", CommandType.STATUS)

        self.assertEqual(command.action, CommandType.STATUS)
        self.assertIsInstance(command.action, CommandType)

    def test_detection_and_bounding_box_can_be_constructed(self):
        box = BoundingBox(10.0, 20.0, 100.0, 80.0)
        detection = Detection("person", 0.95, box)

        self.assertEqual(detection.label, "person")
        self.assertEqual(detection.confidence, 0.95)
        self.assertEqual(detection.bounding_box, box)
        self.assertIsNone(detection.metadata)

    def test_response_has_sensible_defaults_and_enum_type(self):
        response = Response("VisionGuide is ready.")

        self.assertEqual(response.text, "VisionGuide is ready.")
        self.assertEqual(response.response_type, ResponseType.INFO)
        self.assertEqual(response.metadata, {})
        self.assertIsInstance(response.response_type, ResponseType)


if __name__ == "__main__":
    unittest.main()
