import os
import unittest
from unittest.mock import patch

from app.application import (
    ApplicationConfig,
    ApplicationState,
    VisionGuideApplication,
)


class ApplicationTest(unittest.TestCase):
    def test_configuration_loads_from_environment(self):
        with patch.dict(
            os.environ,
            {
                "VISIONGUIDE_NAME": "Test Guide",
                "VISIONGUIDE_VERSION": "9.0.0",
                "VISIONGUIDE_ENV": "test",
            },
        ):
            config = ApplicationConfig.load()

        self.assertEqual(config.name, "Test Guide")
        self.assertEqual(config.version, "9.0.0")
        self.assertEqual(config.environment, "test")

    def test_application_initializes_and_reaches_running_state(self):
        application = VisionGuideApplication(ApplicationConfig())

        application.initialize()

        self.assertEqual(application.state, ApplicationState.RUNNING)

    def test_commands_produce_expected_responses(self):
        application = VisionGuideApplication(ApplicationConfig())
        application.initialize()

        self.assertEqual(application.handle_command("status"), "VisionGuide is running.")
        self.assertEqual(
            application.handle_command("hello"),
            "Hi, I'm VisionGuide. How can I help you?",
        )
        self.assertEqual(
            application.handle_command("Hi"),
            "Hi, I'm VisionGuide. How can I help you?",
        )
        self.assertIn("Unknown command", application.handle_command("unsupported"))

    def test_application_shuts_down_cleanly(self):
        application = VisionGuideApplication(ApplicationConfig())
        application.initialize()

        application.shutdown()

        self.assertEqual(application.state, ApplicationState.STOPPED)


if __name__ == "__main__":
    unittest.main()
