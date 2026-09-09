import logging
import unittest

from app.utils.logger import configure_logging


class LoggingTest(unittest.TestCase):
    def tearDown(self):
        logger = logging.getLogger("visionguide")
        logger.handlers.clear()
        logger.propagate = True

    def test_configuration_sets_level_and_is_idempotent(self):
        logger = configure_logging("DEBUG")
        configure_logging("WARNING")

        self.assertEqual(logger.level, logging.WARNING)
        self.assertEqual(len(logger.handlers), 1)
        self.assertEqual(logger.handlers[0].level, logging.WARNING)


if __name__ == "__main__":
    unittest.main()
