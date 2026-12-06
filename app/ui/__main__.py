"""Launch the VisionGuide development interface with ``python -m app.ui``."""

import logging

from app.config.settings import Settings
from app.utils.logger import configure_logging
from main import create_default_pipeline
from app.ui.development_interface import DevelopmentInterface
from app.platform.esp32 import Esp32CameraService


def main() -> int:
    settings = Settings.load()
    configure_logging(settings.log_level)
    try:
        pipeline = create_default_pipeline(settings)
        camera = pipeline.frame_manager.camera
        preview = camera if isinstance(camera, Esp32CameraService) else None
        DevelopmentInterface(pipeline, preview=preview).run()
    except KeyboardInterrupt:
        logging.getLogger("visionguide").info("interrupt received; shutting down")
        return 130
    except Exception:
        logging.getLogger("visionguide").exception("development interface failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
