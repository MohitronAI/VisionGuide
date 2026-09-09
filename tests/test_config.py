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


if __name__ == "__main__":
    unittest.main()
