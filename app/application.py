import logging
from enum import Enum

from app.config.settings import Settings
from app.continuous_vision import ContinuousVisionService
from app.pipeline import PipelineResult, VisionGuidePipeline
from app.utils.logger import configure_logging

ApplicationConfig = Settings
LOGGER = logging.getLogger("visionguide.application")


class ApplicationState(Enum):
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"


class VisionGuideApplication:
    def __init__(
        self,
        config: ApplicationConfig | None = None,
        pipeline: VisionGuidePipeline | None = None,
        continuous_vision: ContinuousVisionService | None = None,
    ) -> None:
        self.config = config or ApplicationConfig.load()
        self.pipeline = pipeline
        self.continuous_vision = continuous_vision
        self.state = ApplicationState.STOPPED

    def initialize(self) -> None:
        if self.state is not ApplicationState.STOPPED:
            return
        self.state = ApplicationState.STARTING
        LOGGER.info("%s starting", self.config.name)
        try:
            if self.continuous_vision is not None:
                self.continuous_vision.start()
            elif self.pipeline is not None:
                self.pipeline.start()
        except Exception:
            if self.continuous_vision is not None:
                self.continuous_vision.stop()
            elif self.pipeline is not None:
                self.pipeline.close()
            self.state = ApplicationState.STOPPED
            raise
        self.state = ApplicationState.RUNNING
        LOGGER.info(
            "%s initialized (version=%s, environment=%s)",
            self.config.name,
            self.config.version,
            self.config.environment,
        )

    def handle_command(self, command: str) -> str:
        if self.state is not ApplicationState.RUNNING:
            return "VisionGuide is not running."

        if not isinstance(command, str):
            LOGGER.warning("received invalid command input")
            return "Unknown command. Try 'status', 'hello', or 'quit'."

        normalized_command = command.strip().lower()
        if normalized_command == "status":
            return "VisionGuide is running."
        if normalized_command in {
            "hello",
            "hi",
            "hey",
            "good morning",
            "good afternoon",
            "good evening",
        }:
            return "Hi, I'm VisionGuide. How can I help you?"
        if normalized_command in {"", "quit", "exit"}:
            return "VisionGuide is ready to stop."
        return "Unknown command. Try 'status', 'hello', or 'quit'."

    def process_once(self) -> PipelineResult:
        """Process one request through the configured Stage 4.1 pipeline."""
        if self.state is not ApplicationState.RUNNING:
            raise RuntimeError("VisionGuide is not running")
        if self.pipeline is None:
            raise RuntimeError("VisionGuide pipeline is not configured")
        return self.pipeline.process_once()

    def run_continuous(self, stop_requested) -> None:
        """Run the explicitly selected continuous-vision mode."""
        if self.state is not ApplicationState.RUNNING:
            raise RuntimeError("VisionGuide is not running")
        if self.continuous_vision is None:
            raise RuntimeError("continuous vision is not configured")
        self.continuous_vision.run(stop_requested)

    def shutdown(self) -> None:
        if self.state is not ApplicationState.RUNNING:
            return
        self.state = ApplicationState.STOPPING
        LOGGER.info("%s stopping", self.config.name)
        if self.continuous_vision is not None:
            self.continuous_vision.stop()
        elif self.pipeline is not None:
            self.pipeline.close()
        self.state = ApplicationState.STOPPED
        LOGGER.info("%s stopped", self.config.name)
