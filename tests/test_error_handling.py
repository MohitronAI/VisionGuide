import unittest

from app.application import ApplicationConfig, VisionGuideApplication


class ErrorHandlingTest(unittest.TestCase):
    def test_invalid_command_input_returns_safe_response(self):
        application = VisionGuideApplication(ApplicationConfig())
        application.initialize()

        self.assertIn("Unknown command", application.handle_command(None))


if __name__ == "__main__":
    unittest.main()
