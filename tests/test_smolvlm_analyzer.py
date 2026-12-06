import unittest
from unittest.mock import patch

from PIL import Image

from app.models import Frame, VisionResult
from app.platform.interfaces import VisionUnderstanding
from app.vision import SmolVLMVisionAdapter


class FakeInputs(dict):
    def to(self, device):
        self["device"] = device
        return self


class FakeProcessor:
    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return FakeInputs(input_ids=[1])

    def batch_decode(self, generated_ids, skip_special_tokens):
        return ["A generated test answer"]


class FakeModel:
    def __init__(self):
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return [[1, 2]]


class SmolVLMVisionAdapterTest(unittest.TestCase):
    def test_is_compatible_with_vision_contract_and_reuses_fakes(self):
        processor = FakeProcessor()
        model = FakeModel()
        adapter = SmolVLMVisionAdapter(
            processor=processor, model=model, device="cpu"
        )

        self.assertIsInstance(adapter, VisionUnderstanding)
        self.assertEqual(
            adapter.analyze(
                Frame("frame", metadata={"image": Image.new("RGB", (2, 2))}),
                "What is this?",
            ),
            VisionResult("A generated test answer"),
        )
        adapter.analyze(Image.new("RGB", (2, 2)), "Describe it")

        self.assertEqual(len(processor.calls), 2)
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(processor.calls[0]["text"], "What is this?")

    def test_invalid_inputs_are_rejected(self):
        processor = FakeProcessor()
        adapter = SmolVLMVisionAdapter(processor=processor, model=FakeModel())

        with patch("PIL.Image.open") as open_image:
            with self.assertRaisesRegex(ValueError, "question"):
                adapter.analyze(b"image", " ")
            with self.assertRaisesRegex(ValueError, "image payload"):
                adapter.analyze(Frame("missing"), "What is this?")
            self.assertEqual(open_image.call_count, 0)

    def test_missing_model_dependencies_are_reported(self):
        with patch.dict("sys.modules", {"transformers": None, "torch": None}):
            with self.assertRaisesRegex(RuntimeError, "transformers and torch"):
                SmolVLMVisionAdapter()


if __name__ == "__main__":
    unittest.main()
