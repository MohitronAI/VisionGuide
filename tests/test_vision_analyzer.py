import base64
import unittest

from app.models import Frame, VisionResult
from app.platform.interfaces import VisionUnderstanding
from app.vision import OpenAIVisionAdapter


class FakeResponses:
    def __init__(self, answer="A chair", error=None):
        self.answer = answer
        self.error = error
        self.calls = []

    def create(self, **request):
        self.calls.append(request)
        if self.error is not None:
            raise self.error
        return type("Response", (), {"output_text": self.answer})()


class FakeClient:
    def __init__(self, answer="A chair", error=None):
        self.responses = FakeResponses(answer, error)


class VisionAnalyzerTest(unittest.TestCase):
    def test_vision_result_is_frozen(self):
        result = VisionResult("A scene")

        self.assertEqual(result.answer, "A scene")
        with self.assertRaises(AttributeError):
            result.answer = "another scene"

    def test_protocol_accepts_compatible_implementation(self):
        class FakeAnalyzer:
            def analyze(self, image, question):
                return VisionResult("answer")

        self.assertIsInstance(FakeAnalyzer(), VisionUnderstanding)

    def test_analyzes_frame_and_passes_question(self):
        client = FakeClient()
        adapter = OpenAIVisionAdapter(
            api_key="test-key", model="test-model", client=client
        )

        result = adapter.analyze(
            Frame("frame-1", metadata={"image": b"image"}),
            "What is this?",
            instruction="You are VisionGuide, a visual assistant.",
        )

        request = client.responses.calls[0]
        image_url = request["input"][0]["content"][1]["image_url"]
        self.assertEqual(result, VisionResult("A chair"))
        self.assertEqual(request["model"], "test-model")
        self.assertIn("What is this?", request["input"][0]["content"][0]["text"])
        self.assertIn("visual assistant", request["input"][0]["content"][0]["text"])
        self.assertIn("plain text", request["input"][0]["content"][0]["text"])
        self.assertIn("no markdown", request["input"][0]["content"][0]["text"].lower())
        self.assertEqual(
            image_url,
            "data:image/jpeg;base64,"
            + base64.b64encode(b"image").decode("ascii"),
        )

    def test_analyzes_raw_image(self):
        client = FakeClient()
        adapter = OpenAIVisionAdapter(api_key="test-key", client=client)

        adapter.analyze(b"raw-image", "Describe the image")

        self.assertEqual(
            client.responses.calls[0]["input"][0]["content"][1]["image_url"],
            "data:image/jpeg;base64,"
            + base64.b64encode(b"raw-image").decode("ascii"),
        )

    def test_invalid_inputs_raise_clear_errors(self):
        adapter = OpenAIVisionAdapter(api_key="test-key", client=FakeClient())

        with self.assertRaisesRegex(ValueError, "image payload"):
            adapter.analyze(Frame("frame-2"), "What is this?")
        with self.assertRaisesRegex(ValueError, "question"):
            adapter.analyze(b"image", "  ")
        with self.assertRaisesRegex(ValueError, "image"):
            adapter.analyze(object(), "What is this?")

    def test_missing_configuration_is_rejected_without_client(self):
        with self.assertRaisesRegex(ValueError, "VISION_API_KEY"):
            OpenAIVisionAdapter(api_key="")

    def test_client_is_reused(self):
        client = FakeClient()
        adapter = OpenAIVisionAdapter(api_key="test-key", client=client)

        adapter.analyze(b"first", "First")
        adapter.analyze(b"second", "Second")

        self.assertIs(adapter._client, client)
        self.assertEqual(len(client.responses.calls), 2)

    def test_provider_failure_is_wrapped(self):
        client = FakeClient(error=ValueError("provider unavailable"))
        adapter = OpenAIVisionAdapter(api_key="test-key", client=client)

        with self.assertRaisesRegex(RuntimeError, "OpenAI vision request failed"):
            adapter.analyze(b"image", "What is this?")


if __name__ == "__main__":
    unittest.main()
