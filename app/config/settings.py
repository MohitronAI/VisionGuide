import os
from dataclasses import dataclass

from app.utils.validation import ConfigurationError


@dataclass(frozen=True)
class Settings:
    name: str = "VisionGuide"
    version: str = "1.4.0"
    environment: str = "development"
    log_level: str = "INFO"

    @classmethod
    def load(cls) -> "Settings":
        settings = cls(
            name=os.getenv("VISIONGUIDE_NAME", cls.name),
            version=os.getenv("VISIONGUIDE_VERSION", cls.version),
            environment=os.getenv("VISIONGUIDE_ENV", cls.environment),
            log_level=os.getenv("VISIONGUIDE_LOG_LEVEL", cls.log_level).upper(),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        for field_name in ("name", "version", "environment"):
            if not getattr(self, field_name).strip():
                raise ConfigurationError(f"{field_name} must not be empty")
        if self.log_level not in {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}:
            raise ConfigurationError(f"unsupported log level: {self.log_level}")
