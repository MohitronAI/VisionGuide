import logging
from enum import Enum

from app.config.settings import Settings
from app.utils.logger import configure_logging

ApplicationConfig = Settings
LOGGER = logging.getLogger("visionguide.application")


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

        if not isinstance(command, str):
            LOGGER.warning("received invalid command input")
            return "Unknown command. Try 'status', 'hello', or 'quit'."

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
