import unittest
from unittest.mock import Mock

from app.ui.development_interface import (
    DevelopmentInterface,
    DevelopmentInterfaceState,
    InteractionPhase,
)


class FakePreview:
    def __init__(self):
        self.started = 0
        self.stopped = 0
        self.closed = 0
        self.status = "Stopped"

    def start_preview(self):
        self.started += 1
        self.status = "Connected"

    def stop_preview(self):
        self.stopped += 1
        self.status = "Stopped"

    def get_latest(self):
        return None

    def get_status(self):
        return self.status

    def close(self):
        self.closed += 1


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

    def test_preview_toggle_starts_and_stops_the_injected_source(self):
        interface = DevelopmentInterface.__new__(DevelopmentInterface)
        interface.preview = FakePreview()
        interface.state = DevelopmentInterfaceState()

        interface.toggle_preview()

        self.assertTrue(interface.state.camera_on)
        self.assertEqual(interface.state.camera_status, "Connected")
        self.assertEqual(interface.preview.started, 1)

        interface.toggle_preview()

        self.assertFalse(interface.state.camera_on)
        self.assertEqual(interface.state.camera_status, "Stopped")
        self.assertEqual(interface.preview.stopped, 1)

    def test_stale_preview_is_cleared_and_connection_error_is_retained(self):
        interface = DevelopmentInterface.__new__(DevelopmentInterface)
        interface.preview = FakePreview()
        interface.preview.status = "Reconnecting: camera timed out"
        interface.state = DevelopmentInterfaceState()
        interface.root = None
        interface._closing = False
        interface._preview_image = object()
        interface._preview_label = Mock()

        interface._poll_preview()

        self.assertIsNone(interface._preview_image)
        self.assertEqual(
            interface.state.camera_status,
            "Reconnecting: camera timed out",
        )
        interface._preview_label.configure.assert_called_once_with(
            image="",
            text="Camera preview unavailable\nReconnecting: camera timed out",
        )


if __name__ == "__main__":
    unittest.main()
