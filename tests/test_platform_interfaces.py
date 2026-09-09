import unittest

from app.models import Frame
from app.platform.interfaces import AudioOutput, Camera, Microphone


class TestCamera:
    def start(self) -> None:
        pass

    def capture_frame(self) -> Frame:
        return Frame("test-frame")

    def stop(self) -> None:
        pass


class TestMicrophone:
    def start(self) -> None:
        pass

    def capture_audio(self) -> bytes:
        return b"test-audio"

    def stop(self) -> None:
        pass


class TestAudioOutput:
    def start(self) -> None:
        pass

    def play(self, audio_data: bytes) -> None:
        pass

    def stop(self) -> None:
        pass


class PlatformInterfaceTest(unittest.TestCase):
    def test_camera_protocol_accepts_a_matching_test_double(self):
        camera: Camera = TestCamera()

        camera.start()
        frame = camera.capture_frame()
        camera.stop()

        self.assertIsInstance(frame, Frame)
        self.assertIsInstance(camera, Camera)

    def test_microphone_protocol_accepts_a_matching_test_double(self):
        microphone: Microphone = TestMicrophone()

        microphone.start()
        audio = microphone.capture_audio()
        microphone.stop()

        self.assertEqual(audio, b"test-audio")
        self.assertIsInstance(microphone, Microphone)

    def test_audio_output_protocol_accepts_a_matching_test_double(self):
        audio_output: AudioOutput = TestAudioOutput()

        audio_output.start()
        audio_output.play(b"test-audio")
        audio_output.stop()

        self.assertIsInstance(audio_output, AudioOutput)


if __name__ == "__main__":
    unittest.main()
