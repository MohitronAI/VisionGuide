import os
import unittest
from unittest.mock import patch

from app.config.settings import Settings
from app.utils.validation import ConfigurationError


class ConfigurationTest(unittest.TestCase):
    def test_defaults_load(self):
        with patch.dict(os.environ, {}, clear=True):
            settings = Settings.load()

        self.assertEqual(settings.name, "VisionGuide")
        self.assertEqual(settings.version, "1.4.0")
        self.assertEqual(settings.environment, "development")
        self.assertEqual(settings.log_level, "INFO")
        self.assertEqual(settings.vision_request_timeout_seconds, 20.0)
        self.assertEqual(settings.vision_request_attempts, 2)

    def test_environment_overrides_load(self):
        with patch.dict(
            os.environ,
            {
                "VISIONGUIDE_NAME": "Test Guide",
                "VISIONGUIDE_VERSION": "2.0.0",
                "VISIONGUIDE_ENV": "test",
                "VISIONGUIDE_LOG_LEVEL": "debug",
            },
        ):
            settings = Settings.load()

        self.assertEqual(settings.name, "Test Guide")
        self.assertEqual(settings.version, "2.0.0")
        self.assertEqual(settings.environment, "test")
        self.assertEqual(settings.log_level, "DEBUG")

    def test_invalid_log_level_raises_configuration_error(self):
        with patch.dict(os.environ, {"VISIONGUIDE_LOG_LEVEL": "verbose"}):
            with self.assertRaises(ConfigurationError):
                Settings.load()

    def test_empty_name_raises_configuration_error(self):
        with self.assertRaises(ConfigurationError):
            Settings(name="  ").validate()

    def test_tts_voice_environment_override_loads(self):
        with patch.dict(os.environ, {"VISIONGUIDE_TTS_VOICE": "Test Voice"}):
            settings = Settings.load()

        self.assertEqual(settings.tts_voice, "Test Voice")

    def test_continuous_vision_defaults_are_disabled(self):
        settings = Settings.load()

        self.assertFalse(settings.continuous_vision_enabled)
        self.assertEqual(settings.continuous_vision_interval_seconds, 0.5)
        self.assertEqual(settings.continuous_duplicate_window_seconds, 3.0)

    def test_image_preprocessing_defaults_to_disabled(self):
        with patch.dict(os.environ, {}, clear=True):
            settings = Settings.load()

        self.assertFalse(settings.image_preprocessing_enabled)

    def test_image_preprocessing_environment_override_loads(self):
        with patch.dict(
            os.environ, {"VISIONGUIDE_IMAGE_PREPROCESSING_ENABLED": "true"}
        ):
            settings = Settings.load()

        self.assertTrue(settings.image_preprocessing_enabled)

    def test_continuous_vision_configuration_loads(self):
        with patch.dict(
            os.environ,
            {
                "VISIONGUIDE_CONTINUOUS_VISION_ENABLED": "true",
                "VISIONGUIDE_CONTINUOUS_VISION_INTERVAL_SECONDS": "1.25",
                "VISIONGUIDE_CONTINUOUS_DUPLICATE_WINDOW_SECONDS": "4",
            },
        ):
            settings = Settings.load()

        self.assertTrue(settings.continuous_vision_enabled)
        self.assertEqual(settings.continuous_vision_interval_seconds, 1.25)
        self.assertEqual(settings.continuous_duplicate_window_seconds, 4.0)

    def test_invalid_continuous_vision_configuration_raises(self):
        with patch.dict(
            os.environ,
            {"VISIONGUIDE_CONTINUOUS_VISION_INTERVAL_SECONDS": "0"},
        ):
            with self.assertRaises(ConfigurationError):
                Settings.load()

        with patch.dict(
            os.environ,
            {"VISIONGUIDE_CONTINUOUS_DUPLICATE_WINDOW_SECONDS": "-1"},
        ):
            with self.assertRaises(ConfigurationError):
                Settings.load()

    def test_blank_tts_voice_raises_configuration_error(self):
        with self.assertRaises(ConfigurationError):
            Settings(tts_voice="  ").validate()

    def test_vision_request_limits_load_and_validate(self):
        with patch.dict(
            os.environ,
            {
                "VISIONGUIDE_VISION_REQUEST_TIMEOUT_SECONDS": "25",
                "VISIONGUIDE_VISION_REQUEST_ATTEMPTS": "1",
            },
        ):
            settings = Settings.load()

        self.assertEqual(settings.vision_request_timeout_seconds, 25.0)
        self.assertEqual(settings.vision_request_attempts, 1)

        for invalid in (
            Settings(vision_request_timeout_seconds=0),
            Settings(vision_request_timeout_seconds=61),
            Settings(vision_request_attempts=3),
        ):
            with self.subTest(settings=invalid):
                with self.assertRaises(ConfigurationError):
                    invalid.validate()


if __name__ == "__main__":
    unittest.main()
