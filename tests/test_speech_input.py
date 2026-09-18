import unittest
from unittest.mock import Mock
from unittest.mock import patch

import numpy as np

from app.config.settings import Settings
from app.models import AudioData, SpeechToTextResult
from app.platform.laptop.microphone import (
    LaptopMicrophone,
    MicrophoneCaptureError,
    MicrophoneError,
    MicrophoneNotStartedError,
)
from app.speech import (
    FasterWhisperSTTAdapter,
    STTAudioFormatError,
    STTBackendError,
    STTTranscriptionError,
)
from app.utils.validation import ConfigurationError


class MicrophoneTest(unittest.TestCase):
    def setUp(self):
        self.backend = Mock()
        devices = [
            {"name": "Default Mic", "max_input_channels": 2},
            {"name": "USB Mic", "max_input_channels": 1},
        ]
        devices[0]["index"] = 0
        devices[1]["index"] = 1
        self.backend.query_devices.side_effect = (
            lambda *args, **kwargs: devices[0]
            if kwargs.get("kind") == "input"
            else devices
            if not args
            else devices[1]
            if args[0] == "USB Mic"
            else devices[0]
        )
        self.backend.rec.return_value = np.array([[0.1], [-0.1]], dtype=np.float32)

    def test_lists_input_devices(self):
        devices = LaptopMicrophone.list_input_devices(self.backend)

        self.assertEqual([(device.index, device.name) for device in devices],
                         [(0, "Default Mic"), (1, "USB Mic")])

    def test_captures_mono_pcm_audio(self):
        microphone = LaptopMicrophone(
            device="USB Mic", sample_rate=16000, capture_backend=self.backend
        )

        microphone.start()
        audio = microphone.capture_audio(2 / 16000)

        self.assertEqual(audio.sample_rate, 16000)
        self.assertEqual(audio.channels, 1)
        self.assertEqual(len(audio.samples), 4)
        self.backend.rec.assert_called_once()
        self.backend.wait.assert_called_once()

    def test_capture_logs_deterministic_levels_and_timing(self):
        self.backend.rec.return_value = np.array([[0.5], [-0.5], [0.0]], dtype=np.float32)
        microphone = LaptopMicrophone(
            device="USB Mic", sample_rate=16000, capture_backend=self.backend
        )

        microphone.start()
        with patch(
            "app.platform.laptop.microphone.perf_counter",
            side_effect=[10.0, 10.5],
        ), patch("app.platform.laptop.microphone.LOGGER") as logger:
            microphone.capture_audio(3 / 16000)

        messages = [call.args[0] for call in logger.info.call_args_list]
        self.assertIn("microphone capture started: expected_duration=%.3fs, frames=%s", messages)
        completion = logger.info.call_args_list[-1].args
        self.assertAlmostEqual(completion[1], 0.5)
        self.assertAlmostEqual(completion[3], np.sqrt((0.5**2 + 0.5**2) / 3))
        self.assertAlmostEqual(completion[4], 0.5)
        self.assertFalse(completion[5])

    def test_silent_capture_logs_low_or_silent_without_rejecting(self):
        self.backend.rec.return_value = np.zeros((3, 1), dtype=np.float32)
        microphone = LaptopMicrophone(capture_backend=self.backend)

        microphone.start()
        with patch("app.platform.laptop.microphone.LOGGER") as logger:
            audio = microphone.capture_audio(3 / 16000)

        self.assertEqual(audio.samples, b"\0\0" * 3)
        self.assertTrue(logger.info.call_args_list[-1].args[-1])

    def test_default_device_is_selected(self):
        microphone = LaptopMicrophone(capture_backend=self.backend)

        microphone.start()

        self.backend.query_devices.assert_called_once_with(kind="input")

    def test_capture_before_start_raises(self):
        with self.assertRaises(MicrophoneNotStartedError):
            LaptopMicrophone(capture_backend=self.backend).capture_audio()

    def test_unavailable_device_raises(self):
        self.backend.query_devices.side_effect = RuntimeError("missing")

        with self.assertRaises(MicrophoneError):
            LaptopMicrophone(device=99, capture_backend=self.backend).start()

    def test_capture_failure_raises(self):
        self.backend.rec.side_effect = RuntimeError("failed")
        microphone = LaptopMicrophone(capture_backend=self.backend)
        microphone.start()

        with self.assertRaises(MicrophoneCaptureError):
            microphone.capture_audio()


class FasterWhisperTest(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.model.transcribe.return_value = (
            [Mock(text=" hello"), Mock(text=" world ")],
            Mock(language="en"),
        )
        self.factory = Mock(return_value=self.model)
        self.audio = AudioData(b"\0\0" * 160, 16000)

    def test_loads_model_once_and_returns_shared_result(self):
        adapter = FasterWhisperSTTAdapter(
            model_size="tiny.en",
            device="cpu",
            compute_type="int8",
            model_factory=self.factory,
        )

        result = adapter.transcribe(self.audio)

        self.factory.assert_called_once_with(
            "tiny.en", device="cpu", compute_type="int8"
        )
        self.assertEqual(result, SpeechToTextResult("hello world", "en"))

    def test_successful_transcription_is_logged(self):
        adapter = FasterWhisperSTTAdapter(model_factory=self.factory)

        with patch("app.speech.faster_whisper_engine.LOGGER") as logger:
            adapter.transcribe(self.audio)

        logger.info.assert_called_once_with(
            "STT transcription completed: text=%r", "hello world"
        )

    def test_invalid_audio_raises(self):
        adapter = FasterWhisperSTTAdapter(model_factory=self.factory)

        with self.assertRaises(ValueError):
            adapter.transcribe(b"invalid")

    def test_non_16_kilohertz_audio_is_rejected(self):
        adapter = FasterWhisperSTTAdapter(model_factory=self.factory)

        with self.assertRaises(STTAudioFormatError):
            adapter.transcribe(AudioData(b"\0\0", 8000))

    def test_stereo_audio_is_rejected(self):
        adapter = FasterWhisperSTTAdapter(model_factory=self.factory)

        with self.assertRaises(STTAudioFormatError):
            adapter.transcribe(AudioData(b"\0\0\0\0", 16000, channels=2))

    def test_invalid_pcm_is_rejected_by_audio_model(self):
        with self.assertRaises(ValueError):
            AudioData(b"\0", 16000)

    def test_empty_audio_is_rejected_by_audio_model(self):
        with self.assertRaises(ValueError):
            AudioData(b"", 16000)

    def test_backend_failure_raises(self):
        self.model.transcribe.side_effect = RuntimeError("backend failed")
        adapter = FasterWhisperSTTAdapter(model_factory=self.factory)

        with self.assertRaises(STTBackendError):
            adapter.transcribe(self.audio)

    def test_blank_transcription_raises(self):
        self.model.transcribe.return_value = ([], Mock(language="en"))
        adapter = FasterWhisperSTTAdapter(model_factory=self.factory)

        with self.assertRaises(STTTranscriptionError):
            adapter.transcribe(self.audio)

    def test_model_load_failure_raises(self):
        factory = Mock(side_effect=RuntimeError("load failed"))

        with self.assertRaises(STTBackendError):
            FasterWhisperSTTAdapter(model_factory=factory)


class SpeechConfigurationTest(unittest.TestCase):
    def test_invalid_audio_configuration_raises(self):
        with self.assertRaises(ConfigurationError):
            Settings(audio_channels=2).validate()

    def test_invalid_stt_configuration_raises(self):
        with self.assertRaises(ConfigurationError):
            Settings(stt_device="quantum").validate()

    def test_blank_transcription_result_raises(self):
        with self.assertRaises(ValueError):
            SpeechToTextResult("  ")


if __name__ == "__main__":
    unittest.main()
