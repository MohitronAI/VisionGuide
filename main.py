import logging

from app.application import (
    ApplicationState,
    VisionGuideApplication,
)
from app.config.settings import Settings
from app.utils.logger import configure_logging
from app.utils.validation import ConfigurationError


def main() -> int:
    try:
        settings = Settings.load()
        configure_logging(settings.log_level)
        application = VisionGuideApplication(settings)
    except ConfigurationError as error:
        configure_logging()
        logging.getLogger("visionguide").error("configuration error: %s", error)
        return 2
    application.initialize()

    try:
        print("VisionGuide is ready. Enter 'status', 'hello', or 'quit'.")
        while application.state is ApplicationState.RUNNING:
            try:
                command = input("> ")
            except EOFError:
                break
            response = application.handle_command(command)
            print(response)
            if command.strip().lower() in {"quit", "exit"}:
                break
    finally:
        application.shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
