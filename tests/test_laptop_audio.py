import unittest
from unittest.mock import patch

from app.platform.laptop import LaptopAudioOutput


class FakeAudioBackend:
    def __init__(self):
        self.play_calls = []
        self.stopped = False

    def query_devices(self, kind=None):
        return {"name": "fake-output", "max_output_channels": 2}

    def play(self, samples, samplerate, blocking):
        self.play_calls.append((samples, samplerate, blocking))

    def stop(self):
        self.stopped = True


class LaptopAudioOutputTest(unittest.TestCase):
    def test_play_uses_configured_pcm_format(self):
        backend = FakeAudioBackend()
        output = LaptopAudioOutput(sample_rate=16000, channels=1, output_backend=backend)

        with patch("app.platform.laptop.audio.LOGGER") as logger:
            output.start()
            output.play(b"\x01\x00\x02\x00")

        samples, sample_rate, blocking = backend.play_calls[0]
        self.assertEqual(samples.tolist(), [1, 2])
        self.assertEqual(sample_rate, 16000)
        self.assertTrue(blocking)
        self.assertTrue(
            any("audio playback started" in call.args[0] for call in logger.info.call_args_list)
        )
        self.assertTrue(
            any("audio playback completed" in call.args[0] for call in logger.info.call_args_list)
        )

    def test_set_format_updates_sample_rate_and_channels(self):
        backend = FakeAudioBackend()
        output = LaptopAudioOutput(output_backend=backend)

        output.set_format(22050, 2)
        output.play(b"\x01\x00\x02\x00\x03\x00\x04\x00")

        samples, sample_rate, _ = backend.play_calls[0]
        self.assertEqual(samples.tolist(), [[1, 2], [3, 4]])
        self.assertEqual(sample_rate, 22050)

    def test_stop_stops_backend(self):
        backend = FakeAudioBackend()
        output = LaptopAudioOutput(output_backend=backend)

        output.stop()

        self.assertTrue(backend.stopped)

    def test_invalid_payload_is_rejected(self):
        output = LaptopAudioOutput(output_backend=FakeAudioBackend())

        with self.assertRaisesRegex(ValueError, "non-empty"):
            output.play(b"")


if __name__ == "__main__":
    unittest.main()
