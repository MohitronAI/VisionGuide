import logging
import os

from app.application import (
    ApplicationState,
    VisionGuideApplication,
)
from app.config.settings import Settings
from app.command_router import CommandRouter
from app.decision_engine import DecisionEngine
from app.pipeline import VisionGuidePipeline
from app.platform.laptop import LaptopAudioOutput, LaptopCamera, LaptopMicrophone
from app.response_engine import ResponseEngine
from app.speech import FasterWhisperSTTAdapter, WindowsSAPITextToSpeech
from app.utils.logger import configure_logging
from app.utils.validation import ConfigurationError
from app.vision import FrameManager, ObjectDetector, OpenAIVisionAdapter


def create_default_pipeline(settings: Settings) -> VisionGuidePipeline:
    """Wire laptop providers at the application boundary."""
    from ultralytics import YOLO

    camera = LaptopCamera()
    frame_manager = FrameManager(camera)
    microphone = LaptopMicrophone(
        device=settings.microphone_device,
        sample_rate=settings.audio_sample_rate,
        channels=settings.audio_channels,
    )
    object_detector = ObjectDetector(YOLO("yolo26n.pt"))
    vision_understanding = None
    if os.getenv("VISION_API_KEY"):
        vision_understanding = OpenAIVisionAdapter()

    return VisionGuidePipeline(
        microphone=microphone,
        speech_to_text=FasterWhisperSTTAdapter(
            model_size=settings.stt_model_size,
            device=settings.stt_device,
            compute_type=settings.stt_compute_type,
        ),
        command_router=CommandRouter(),
        decision_engine=DecisionEngine(),
        frame_manager=frame_manager,
        object_detector=object_detector,
        ocr=None,
        vision_understanding=vision_understanding,
        response_engine=ResponseEngine(),
        text_to_speech=WindowsSAPITextToSpeech(voice=settings.tts_voice),
        audio_output=LaptopAudioOutput(
            sample_rate=settings.audio_sample_rate,
            channels=settings.audio_channels,
        ),
    )


def main() -> int:
    try:
        settings = Settings.load()
        configure_logging(settings.log_level)
        application = VisionGuideApplication(settings, create_default_pipeline(settings))
    except ConfigurationError as error:
        configure_logging()
        logging.getLogger("visionguide").error("configuration error: %s", error)
        return 2
    except Exception as error:
        configure_logging()
        logging.getLogger("visionguide").error("startup error: %s", error)
        return 1

    try:
        application.initialize()
        print("VisionGuide is ready. Speak a request, or say 'exit'.")
        while application.state is ApplicationState.RUNNING:
            result = application.process_once()
            print(result.response.text)
            if result.should_exit:
                break
    except Exception as error:
        logging.getLogger("visionguide").error("runtime error: %s", error)
        return 1
    finally:
        application.shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
