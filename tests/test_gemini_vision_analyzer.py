import os
import unittest
from unittest.mock import patch

import httpx

from app.models import Frame, VisionResult
from app.vision import GeminiVisionAdapter, GeminiVisionTimeoutError
from app.utils.validation import ConfigurationError
from main import _create_vision_understanding


class FakeInteractions:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class FakeClient:
    def __init__(self, response=None, error=None):
        self.interactions = FakeInteractions(response=response, error=error)


class GeminiVisionAdapterTest(unittest.TestCase):
    def test_constructs_with_api_key_and_model(self):
        adapter = GeminiVisionAdapter(
            api_key="test-key",
            model="test-model",
            client=FakeClient(),
        )

        self.assertEqual(adapter.model, "test-model")

    def test_missing_api_key_is_rejected(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                GeminiVisionAdapter()

    def test_image_and_question_become_vision_result(self):
        client = FakeClient(response=type("Response", (), {"output_text": "A chair."})())
        adapter = GeminiVisionAdapter(api_key="test-key", client=client)

        result = adapter.analyze(
            Frame("frame", metadata={"image": b"jpeg-bytes"}),
            "What is this?",
            instruction="Determine whether the object is visible in the image.",
        )

        self.assertIsInstance(result, VisionResult)
        self.assertEqual(result.answer, "A chair.")
        request = client.interactions.calls[0]
        self.assertEqual(request["model"], "gemini-3.6-flash")
        self.assertIn("What is this?", request["input"][0]["text"])
        self.assertIn("visible", request["input"][0]["text"])
        self.assertIn("Determine", request["input"][0]["text"])
        self.assertEqual(request["input"][1]["type"], "image")
        self.assertEqual(request["input"][1]["mime_type"], "image/jpeg")

    def test_empty_response_is_rejected(self):
        adapter = GeminiVisionAdapter(
            api_key="test-key",
            client=FakeClient(response=type("Response", (), {"output_text": " "})()),
        )

        with self.assertRaisesRegex(RuntimeError, "did not contain an answer"):
            adapter.analyze(b"image", "What is this?")

    def test_provider_error_is_stable(self):
        adapter = GeminiVisionAdapter(
            api_key="test-key",
            client=FakeClient(error=RuntimeError("provider details")),
        )

        with self.assertRaisesRegex(RuntimeError, "Gemini vision request failed"):
            adapter.analyze(b"image", "What is this?")

    def test_provider_response_does_not_escape_adapter(self):
        response = type("Response", (), {"output_text": "A chair."})()
        adapter = GeminiVisionAdapter(
            api_key="test-key",
            client=FakeClient(response=response),
        )

        result = adapter.analyze(b"image", "What is this?")

        self.assertIs(type(result), VisionResult)
        self.assertFalse(hasattr(result, "output_text"))

    def test_invalid_provider_is_rejected(self):
        with patch.dict(os.environ, {"VISION_PROVIDER": "invalid"}, clear=True):
            with self.assertRaisesRegex(ConfigurationError, "unsupported VISION_PROVIDER"):
                _create_vision_understanding()

    def test_provider_selection_uses_gemini(self):
        with patch.dict(
            os.environ,
            {"VISION_PROVIDER": "gemini", "GEMINI_API_KEY": "test-key"},
            clear=True,
        ), patch("main.GeminiVisionAdapter") as adapter:
            _create_vision_understanding()

        adapter.assert_called_once_with(
            request_timeout_seconds=20.0,
            request_attempts=2,
        )

    def test_provider_selection_preserves_openai_default(self):
        with patch.dict(os.environ, {}, clear=True), patch("main.OpenAIVisionAdapter") as adapter:
            self.assertIsNone(_create_vision_understanding())
            adapter.assert_not_called()

    def test_sdk_client_receives_bounded_timeout_and_retry_options(self):
        with patch("google.genai.Client") as client_constructor:
            GeminiVisionAdapter(
                api_key="test-key",
                request_timeout_seconds=15,
                request_attempts=1,
            )

        options = client_constructor.call_args.kwargs["http_options"]
        self.assertEqual(options.timeout, 15_000)
        self.assertEqual(options.retry_options.attempts, 0)
        self.assertEqual(options.retry_options.max_delay, 1.0)

    def test_http_timeout_has_a_clear_adapter_error(self):
        adapter = GeminiVisionAdapter(
            api_key="test-key",
            client=FakeClient(error=httpx.ReadTimeout("request timeout")),
        )

        with self.assertRaisesRegex(GeminiVisionTimeoutError, "timed out"):
            adapter.analyze(b"image", "What is this?")


if __name__ == "__main__":
    unittest.main()
