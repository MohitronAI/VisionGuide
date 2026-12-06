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
from app.platform.esp32 import Esp32CameraService
from app.response_engine import ResponseEngine
from app.speech import FasterWhisperSTTAdapter, WindowsSAPITextToSpeech
from app.utils.logger import configure_logging
from app.utils.validation import ConfigurationError
from app.vision import (
    FrameManager,
    GeminiVisionAdapter,
    MildGrayWorldPreprocessor,
    ObjectDetector,
    OpenAIVisionAdapter,
)


def _create_vision_understanding(settings: Settings | None = None):
    provider = os.getenv("VISION_PROVIDER", "openai").strip().lower()
    if provider == "openai":
        if os.getenv("VISION_API_KEY"):
            return OpenAIVisionAdapter()
        return None
    if provider == "gemini":
        settings = settings or Settings()
        return GeminiVisionAdapter(
            request_timeout_seconds=settings.vision_request_timeout_seconds,
            request_attempts=settings.vision_request_attempts,
        )
    raise ConfigurationError(
        f"unsupported VISION_PROVIDER: {provider!r}; expected 'openai' or 'gemini'"
    )


def _create_camera(settings: Settings):
    if settings.camera_source == "esp32":
        return Esp32CameraService(
            base_url=settings.esp32_camera_url,
            timeout_seconds=settings.esp32_camera_timeout_seconds,
            discovery_enabled=settings.esp32_camera_discovery_enabled,
            discovery_timeout_seconds=settings.esp32_camera_discovery_timeout_seconds,
        )
    return LaptopCamera(camera_index=settings.laptop_camera_index)


def create_default_pipeline(settings: Settings) -> VisionGuidePipeline:
    """Wire laptop providers at the application boundary."""
    from ultralytics import YOLO

    camera = _create_camera(settings)
    frame_manager = FrameManager(camera)
    microphone = LaptopMicrophone(
        device=settings.microphone_device,
        sample_rate=settings.audio_sample_rate,
        channels=settings.audio_channels,
        adaptive_listening_enabled=settings.adaptive_listening_enabled,
        vad_rms_threshold=settings.vad_rms_threshold,
        vad_onset_chunks=settings.vad_onset_chunks,
        vad_min_duration_seconds=settings.vad_min_duration_seconds,
        vad_trailing_silence_seconds=settings.vad_trailing_silence_seconds,
        vad_max_duration_seconds=settings.vad_max_duration_seconds,
    )
    object_detector = ObjectDetector(YOLO("yolo26n.pt"))
    vision_understanding = _create_vision_understanding(settings)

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
        image_preprocessor=(
            MildGrayWorldPreprocessor()
            if settings.image_preprocessing_enabled
            else None
        ),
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
