import unittest

from app.command_router import CommandRouter
from app.decision_engine import DecisionEngine
from app.models import AudioData, Frame
from app.pipeline import VisionGuidePipeline
from app.response_engine import ResponseEngine
from app.vision import FrameManager, ObjectDetector, OpenAIVisionAdapter


class TimingMicrophone:
    def start(self):
        pass

    def capture_audio(self):
        return AudioData(b"\0\0", 16000)

    def stop(self):
        pass


class TimingSpeechToText:
    def transcribe(self, audio):
        return type("Transcript", (), {"text": "What is in front of me?"})()


class TimingCamera:
    def start(self):
        pass

    def capture_frame(self):
        return Frame("timing-frame")

    def stop(self):
        pass


class TimingDetector:
    def detect(self, frame):
        return []


class TimingTTS:
    def synthesize(self, text):
        return AudioData(b"\x01\x00\x02\x00", 16000)


class TimingAudioOutput:
    def start(self):
        pass

    def play(self, audio_data):
        pass

    def stop(self):
        pass


class TimingInstrumentationTest(unittest.TestCase):
    def make_pipeline(self):
        return VisionGuidePipeline(
            TimingMicrophone(),
            TimingSpeechToText(),
            CommandRouter(),
            DecisionEngine(),
            FrameManager(TimingCamera()),
            TimingDetector(),
            ResponseEngine(),
            TimingTTS(),
            TimingAudioOutput(),
        )

    def test_pipeline_logs_request_stage_timings(self):
        pipeline = self.make_pipeline()
        pipeline.start()

        with self.assertLogs("visionguide.pipeline", level="DEBUG") as captured:
            pipeline.process_once()

        messages = "\n".join(captured.output)
        for stage in (
            "STT transcription elapsed_seconds=",
            "camera startup elapsed_seconds=",
            "camera frame capture elapsed_seconds=",
            "TTS synthesis elapsed_seconds=",
            "audio playback elapsed_seconds=",
            "complete request processing elapsed_seconds=",
        ):
            self.assertIn(stage, messages)

    def test_yolo_inference_logs_elapsed_time(self):
        class Model:
            names = {}

            def __call__(self, image, **kwargs):
                return []

        detector = ObjectDetector(Model())
        with self.assertLogs("visionguide.vision.object_detector", level="DEBUG") as captured:
            detector.detect(Frame("frame", metadata={"image": object()}))

        self.assertIn("YOLO inference elapsed_seconds=", captured.output[0])

    def test_openai_vision_request_logs_elapsed_time(self):
        class Responses:
            def create(self, **kwargs):
                return type("Response", (), {"output_text": "A chair."})()

        class Client:
            responses = Responses()

        adapter = OpenAIVisionAdapter(client=Client())
        with self.assertLogs("visionguide.vision.openai", level="DEBUG") as captured:
            adapter.analyze(b"jpeg-bytes", "What is this?")

        self.assertIn("OpenAI Vision request elapsed_seconds=", captured.output[0])


if __name__ == "__main__":
    unittest.main()
