import logging
import os
from dataclasses import dataclass
from enum import Enum


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ApplicationConfig:
    name: str = "VisionGuide"
    version: str = "1.1.0"
    environment: str = "development"

    @classmethod
    def load(cls) -> "ApplicationConfig":
        return cls(
            name=os.getenv("VISIONGUIDE_NAME", cls.name),
            version=os.getenv("VISIONGUIDE_VERSION", cls.version),
            environment=os.getenv("VISIONGUIDE_ENV", cls.environment),
        )


class ApplicationState(Enum):
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"


class VisionGuideApplication:
    def __init__(self, config: ApplicationConfig | None = None) -> None:
        self.config = config or ApplicationConfig.load()
        self.state = ApplicationState.STOPPED

    def initialize(self) -> None:
        if self.state is not ApplicationState.STOPPED:
            return
        self.state = ApplicationState.STARTING
        LOGGER.info("%s starting", self.config.name)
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

        normalized_command = command.strip().lower()
        if normalized_command == "status":
            return "VisionGuide is running."
        if normalized_command == "hello":
            return "VisionGuide is ready."
        if normalized_command in {"", "quit", "exit"}:
            return "VisionGuide is ready to stop."
        return "Unknown command. Try 'status', 'hello', or 'quit'."

    def shutdown(self) -> None:
        if self.state is not ApplicationState.RUNNING:
            return
        self.state = ApplicationState.STOPPING
        LOGGER.info("%s stopping", self.config.name)
        self.state = ApplicationState.STOPPED
        LOGGER.info("%s stopped", self.config.name)


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
