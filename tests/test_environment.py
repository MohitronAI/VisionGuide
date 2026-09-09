import sys
import unittest


class EnvironmentTest(unittest.TestCase):
    def test_runs_inside_virtual_environment(self):
        self.assertNotEqual(sys.prefix, sys.base_prefix)


if __name__ == "__main__":
    unittest.main()
