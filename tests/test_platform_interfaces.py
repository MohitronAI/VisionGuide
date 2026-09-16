import unittest

from app.models import AudioData, Frame, SpeechToTextResult
from app.platform.interfaces import AudioOutput, Camera, Microphone, SpeechToText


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

    def capture_audio(self) -> AudioData:
        return AudioData(b"\0\0", 16000)

    def stop(self) -> None:
        pass


class TestAudioOutput:
    def start(self) -> None:
        pass

    def play(self, audio_data: bytes) -> None:
        pass

    def stop(self) -> None:
        pass


class TestSpeechToText:
    def transcribe(self, audio: AudioData) -> SpeechToTextResult:
        return SpeechToTextResult("test transcription")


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

        self.assertIsInstance(audio, AudioData)
        self.assertIsInstance(microphone, Microphone)

    def test_audio_output_protocol_accepts_a_matching_test_double(self):
        audio_output: AudioOutput = TestAudioOutput()

        audio_output.start()
        audio_output.play(b"test-audio")
        audio_output.stop()

        self.assertIsInstance(audio_output, AudioOutput)

    def test_speech_to_text_protocol_accepts_a_matching_test_double(self):
        speech_to_text: SpeechToText = TestSpeechToText()

        result = speech_to_text.transcribe(AudioData(b"\0\0", 16000))

        self.assertEqual(result.text, "test transcription")
        self.assertIsInstance(speech_to_text, SpeechToText)


if __name__ == "__main__":
    unittest.main()
