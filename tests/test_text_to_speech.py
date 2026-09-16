import unittest
import wave
from io import BytesIO
from unittest.mock import Mock

from app.models import AudioData
from app.platform.interfaces import TextToSpeech
from app.speech import (
    TTSAudioFormatError,
    TTSBackendError,
    TTSInputError,
    WindowsSAPITextToSpeech,
)


def make_wav(samples: bytes = b"\0\0" * 160, sample_rate: int = 16000) -> bytes:
    output = BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(samples)
    return output.getvalue()


class TextToSpeechTest(unittest.TestCase):
    def setUp(self):
        self.backend = Mock(return_value=make_wav())
        self.adapter = WindowsSAPITextToSpeech(
            voice="Test Voice", backend=self.backend
        )

    def test_synthesizes_text_into_audio_data(self):
        audio = self.adapter.synthesize("  Hello VisionGuide  ")

        self.assertIsInstance(audio, AudioData)
        self.assertEqual(audio.sample_rate, 16000)
        self.assertEqual(audio.channels, 1)
        self.assertEqual(audio.samples, b"\0\0" * 160)
        self.backend.assert_called_once_with("Hello VisionGuide", "Test Voice")

    def test_repeated_synthesis_calls_backend_each_time(self):
        self.adapter.synthesize("First")
        self.adapter.synthesize("Second")

        self.assertEqual(self.backend.call_count, 2)

    def test_blank_text_is_rejected(self):
        with self.assertRaises(TTSInputError):
            self.adapter.synthesize("  ")

    def test_non_string_text_is_rejected(self):
        with self.assertRaises(TTSInputError):
            self.adapter.synthesize(123)

    def test_backend_failure_is_wrapped(self):
        backend = Mock(side_effect=RuntimeError("backend failed"))

        with self.assertRaises(TTSBackendError):
            WindowsSAPITextToSpeech(backend=backend).synthesize("Hello")

    def test_invalid_wav_is_rejected(self):
        with self.assertRaises(TTSAudioFormatError):
            WindowsSAPITextToSpeech(backend=Mock(return_value=b"invalid")).synthesize(
                "Hello"
            )

    def test_unsupported_audio_format_is_rejected(self):
        stereo_wav = BytesIO()
        with wave.open(stereo_wav, "wb") as wav_file:
            wav_file.setnchannels(2)
            wav_file.setsampwidth(2)
            wav_file.setframerate(16000)
            wav_file.writeframes(b"\0\0\0\0")

        with self.assertRaises(TTSAudioFormatError):
            WindowsSAPITextToSpeech(
                backend=Mock(return_value=stereo_wav.getvalue())
            ).synthesize("Hello")

    def test_provider_implements_text_to_speech_protocol(self):
        self.assertIsInstance(self.adapter, TextToSpeech)


if __name__ == "__main__":
    unittest.main()
