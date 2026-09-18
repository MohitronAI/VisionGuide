import unittest
from unittest.mock import Mock

from app.ui.development_interface import DevelopmentInterfaceState, InteractionPhase


class DevelopmentInterfaceStateTest(unittest.TestCase):
    def test_request_follows_ready_listening_processing_speaking_ready(self):
        state = DevelopmentInterfaceState()

        self.assertTrue(state.begin_listening())
        self.assertEqual(state.phase, InteractionPhase.LISTENING)
        state.begin_processing()
        self.assertEqual(state.phase, InteractionPhase.PROCESSING)
        state.begin_speaking()
        self.assertEqual(state.phase, InteractionPhase.SPEAKING)
        state.finish_request("Done")

        self.assertEqual(state.phase, InteractionPhase.READY)
        self.assertEqual(state.response, "Done")
        self.assertFalse(state.ai_processing)
        self.assertFalse(state.speaker_on)

    def test_start_listening_is_rejected_while_request_is_active(self):
        state = DevelopmentInterfaceState()
        state.begin_listening()

        self.assertFalse(state.begin_listening())

    def test_error_returns_to_ready_and_preserves_message(self):
        state = DevelopmentInterfaceState()
        state.begin_listening()
        state.begin_processing()

        state.fail_request("microphone unavailable")

        self.assertEqual(state.phase, InteractionPhase.READY)
        self.assertEqual(state.error, "microphone unavailable")
        self.assertFalse(state.ai_processing)

    def test_status_defaults_are_off_until_resources_start(self):
        state = DevelopmentInterfaceState()

        self.assertFalse(state.microphone_on)
        self.assertFalse(state.camera_on)
        self.assertFalse(state.ai_processing)
        self.assertFalse(state.speaker_on)


if __name__ == "__main__":
    unittest.main()
