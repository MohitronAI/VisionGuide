import unittest
from unittest.mock import Mock

import numpy as np

from app.config.settings import Settings
from app.platform.laptop.microphone import LaptopMicrophone
from app.utils.validation import ConfigurationError


class FakeInputStream:
    def __init__(self, chunks):
        self.chunks = iter(chunks)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self, frames):
        return next(self.chunks), False


def make_backend(chunks):
    backend = Mock()
    backend.query_devices.return_value = {
        "name": "Test Mic",
        "max_input_channels": 1,
        "index": 4,
    }
    backend.InputStream.return_value = FakeInputStream(chunks)
    return backend


def chunk(value, frames=20):
    return np.full((frames, 1), value, dtype=np.float32)


class AdaptiveMicrophoneTest(unittest.TestCase):
    def make_microphone(self, chunks, **overrides):
        values = {
            "sample_rate": 1000,
            "adaptive_listening_enabled": True,
            "vad_min_duration_seconds": 0.04,
            "vad_trailing_silence_seconds": 0.04,
            "vad_max_duration_seconds": 0.2,
        }
        values.update(overrides)
        backend = make_backend(chunks)
        microphone = LaptopMicrophone(capture_backend=backend, **values)
        microphone.start()
        return microphone, backend

    def test_silence_reaches_maximum(self):
        microphone, backend = self.make_microphone([chunk(0.0)] * 10)

        audio = microphone.capture_audio_adaptive()

        self.assertAlmostEqual(audio.duration_seconds, 0.2)
        self.assertEqual(backend.InputStream.call_count, 1)

    def test_one_or_two_active_chunks_do_not_trigger(self):
        microphone, _ = self.make_microphone(
            [chunk(0.0), chunk(0.1), chunk(0.1), chunk(0.0), chunk(0.0)] * 2
        )

        audio = microphone.capture_audio_adaptive()

        self.assertAlmostEqual(audio.duration_seconds, 0.2)

    def test_three_active_chunks_trigger_and_trailing_silence_stops(self):
        microphone, _ = self.make_microphone(
            [chunk(0.0), chunk(0.1), chunk(0.1), chunk(0.1), chunk(0.0), chunk(0.0)]
        )

        audio = microphone.capture_audio_adaptive()

        self.assertAlmostEqual(audio.duration_seconds, 0.12)

    def test_active_speech_resets_silence_counter(self):
        microphone, _ = self.make_microphone(
            [
                chunk(0.1),
                chunk(0.1),
                chunk(0.1),
                chunk(0.0),
                chunk(0.1),
                chunk(0.0),
                chunk(0.0),
            ]
        )

        audio = microphone.capture_audio_adaptive()

        self.assertAlmostEqual(audio.duration_seconds, 0.14)

    def test_returned_audio_preserves_leading_speech_and_trailing_chunks(self):
        microphone, _ = self.make_microphone(
            [chunk(0.0), chunk(0.1), chunk(0.1), chunk(0.1), chunk(0.0), chunk(0.0)]
        )

        audio = microphone.capture_audio_adaptive()
        samples = np.frombuffer(audio.samples, dtype="<i2")

        self.assertEqual(samples[0], 0)
        self.assertGreater(abs(samples[20]), 1000)
        self.assertEqual(samples[-1], 0)

    def test_invalid_vad_values_are_rejected(self):
        with self.assertRaises(ValueError):
            LaptopMicrophone(vad_rms_threshold=0)
        with self.assertRaises(ValueError):
            LaptopMicrophone(vad_onset_chunks=0)
        with self.assertRaises(ValueError):
            LaptopMicrophone(vad_min_duration_seconds=4, vad_max_duration_seconds=3)
        with self.assertRaises(ValueError):
            LaptopMicrophone(vad_trailing_silence_seconds=3, vad_max_duration_seconds=3)


class AdaptiveSettingsTest(unittest.TestCase):
    def test_adaptive_listening_defaults_off(self):
        settings = Settings()

        self.assertFalse(settings.adaptive_listening_enabled)
        self.assertEqual(settings.vad_rms_threshold, 0.003)
        self.assertEqual(settings.vad_onset_chunks, 3)

    def test_adaptive_environment_overrides_load(self):
        import os
        from unittest.mock import patch

        with patch.dict(
            os.environ,
            {
                "VISIONGUIDE_ADAPTIVE_LISTENING_ENABLED": "true",
                "VISIONGUIDE_VAD_RMS_THRESHOLD": "0.005",
                "VISIONGUIDE_VAD_ONSET_CHUNKS": "4",
                "VISIONGUIDE_VAD_MIN_DURATION_SECONDS": "0.8",
                "VISIONGUIDE_VAD_TRAILING_SILENCE_SECONDS": "1.0",
                "VISIONGUIDE_VAD_MAX_DURATION_SECONDS": "3.0",
            },
        ):
            settings = Settings.load()

        self.assertTrue(settings.adaptive_listening_enabled)
        self.assertEqual(settings.vad_rms_threshold, 0.005)
        self.assertEqual(settings.vad_onset_chunks, 4)
        self.assertEqual(settings.vad_min_duration_seconds, 0.8)

    def test_invalid_adaptive_configuration_raises(self):
        with self.assertRaises(ConfigurationError):
            Settings(vad_rms_threshold=0).validate()
        with self.assertRaises(ConfigurationError):
            Settings(vad_onset_chunks=0).validate()
        with self.assertRaises(ConfigurationError):
            Settings(vad_min_duration_seconds=4, vad_max_duration_seconds=3).validate()
        with self.assertRaises(ConfigurationError):
            Settings(vad_trailing_silence_seconds=3, vad_max_duration_seconds=3).validate()
