import unittest
from datetime import datetime, timezone

import numpy as np

from app.models import Frame
from app.vision import MildGrayWorldPreprocessor


class MildGrayWorldPreprocessorTest(unittest.TestCase):
    def setUp(self):
        self.preprocessor = MildGrayWorldPreprocessor()

    def test_neutral_image_is_approximately_unchanged(self):
        image = np.full((2, 2, 3), 100, dtype=np.uint8)

        result = self.preprocessor.preprocess(image)

        np.testing.assert_array_equal(result, image)

    def test_red_biased_image_receives_mild_correction(self):
        image = np.array([[[100, 100, 200]]], dtype=np.uint8)

        result = self.preprocessor.preprocess(image)

        self.assertGreater(result[0, 0, 0], image[0, 0, 0])
        self.assertLess(result[0, 0, 2], image[0, 0, 2])
        self.assertEqual(result.dtype, np.uint8)

    def test_applies_half_of_bounded_gray_world_correction(self):
        image = np.array([[[100, 100, 200]]], dtype=np.uint8)
        target = (100 + 100 + 200) / 3
        full_red_factor = max(0.75, min(1.35, target / 200))
        expected_red_factor = 1 + 0.5 * (full_red_factor - 1)

        result = self.preprocessor.preprocess(image)

        self.assertEqual(result[0, 0, 2], int(200 * expected_red_factor))

    def test_factors_are_bounded(self):
        image = np.array([[[1, 100, 255]]], dtype=np.uint8)

        result = self.preprocessor.preprocess(image)

        self.assertGreaterEqual(int(result[0, 0, 0]), 1)
        self.assertLessEqual(int(result[0, 0, 2]), 255)

    def test_preserves_shape_and_does_not_modify_input(self):
        image = np.array([[[10, 50, 200], [20, 60, 210]]], dtype=np.uint8)
        original = image.copy()

        result = self.preprocessor.preprocess(image)

        self.assertEqual(result.shape, image.shape)
        np.testing.assert_array_equal(image, original)
        self.assertIsNot(result, image)

    def test_is_deterministic(self):
        image = np.arange(24, dtype=np.uint8).reshape((2, 4, 3))

        first = self.preprocessor.preprocess(image)
        second = self.preprocessor.preprocess(image)

        np.testing.assert_array_equal(first, second)

    def test_frame_preserves_identity_and_metadata_without_mutating_input(self):
        timestamp = datetime.now(timezone.utc)
        image = np.full((2, 2, 3), 100, dtype=np.uint8)
        frame = Frame(
            frame_id="frame-1",
            timestamp=timestamp,
            metadata={"image": image, "camera_index": 0},
        )

        result = self.preprocessor.preprocess(frame)

        self.assertIsInstance(result, Frame)
        self.assertEqual(result.frame_id, frame.frame_id)
        self.assertEqual(result.timestamp, timestamp)
        self.assertEqual(result.metadata["camera_index"], 0)
        self.assertIsNot(result.metadata["image"], image)
        np.testing.assert_array_equal(frame.metadata["image"], image)

    def test_invalid_inputs_raise_clear_errors(self):
        with self.assertRaisesRegex(TypeError, "NumPy array"):
            self.preprocessor.preprocess("not an image")
        with self.assertRaisesRegex(ValueError, "shape"):
            self.preprocessor.preprocess(np.zeros((2, 2), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "empty"):
            self.preprocessor.preprocess(np.zeros((0, 2, 3), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
