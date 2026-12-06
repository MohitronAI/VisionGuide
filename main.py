import logging
import os

from app.application import (
    ApplicationState,
    VisionGuideApplication,
)
from app.config.settings import Settings
from app.command_router import CommandRouter
from app.continuous_vision import ContinuousVisionService
from app.decision_engine import DecisionEngine
from app.pipeline import VisionGuidePipeline
from app.platform.laptop import LaptopAudioOutput, LaptopCamera, LaptopMicrophone
from app.response_engine import ResponseEngine
from app.speech import FasterWhisperSTTAdapter, WindowsSAPITextToSpeech
from app.utils.logger import configure_logging
from app.utils.validation import ConfigurationError
from app.vision import (
    FrameManager,
    ObjectDetector,
    OpenAIVisionAdapter,
    SmolVLMVisionAdapter,
)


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
    vision_provider = os.getenv("VISION_PROVIDER", "openai").strip().lower()
    if vision_provider == "smolvlm":
        vision_understanding = SmolVLMVisionAdapter()
    elif vision_provider == "openai" and os.getenv("VISION_API_KEY"):
        vision_understanding = OpenAIVisionAdapter()
    elif vision_provider != "openai":
        raise ValueError("VISION_PROVIDER must be openai or smolvlm")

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
        pipeline = create_default_pipeline(settings)
        continuous_vision = None
        if settings.continuous_vision_enabled:
            continuous_vision = ContinuousVisionService(
                frame_manager=pipeline.frame_manager,
                object_detector=pipeline.object_detector,
                response_engine=pipeline.response_engine,
                text_to_speech=pipeline.text_to_speech,
                audio_output=pipeline.audio_output,
                interval_seconds=settings.continuous_vision_interval_seconds,
                duplicate_window_seconds=settings.continuous_duplicate_window_seconds,
            )
        application = VisionGuideApplication(
            settings,
            pipeline,
            continuous_vision=continuous_vision,
        )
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
        if settings.continuous_vision_enabled:
            print("VisionGuide continuous vision is running.")
            application.run_continuous(lambda: False)
        else:
            print("VisionGuide is ready. Speak a request, or say 'exit'.")
            while application.state is ApplicationState.RUNNING:
                result = application.process_once()
                print(result.response.text)
                if result.should_exit:
                    break
    except KeyboardInterrupt:
        logging.getLogger("visionguide").info("interrupt received; shutting down")
        return 130
    except Exception as error:
        logging.getLogger("visionguide").error("runtime error: %s", error)
        return 1
    finally:
        application.shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
