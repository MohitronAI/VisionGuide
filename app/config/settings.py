import os
import math
from dataclasses import dataclass

from app.utils.validation import ConfigurationError


@dataclass(frozen=True)
class Settings:
    name: str = "VisionGuide"
    version: str = "1.4.0"
    environment: str = "development"
    log_level: str = "INFO"
    microphone_device: str | None = None
    audio_sample_rate: int = 16000
    audio_channels: int = 1
    stt_model_size: str = "base.en"
    stt_device: str = "auto"
    stt_compute_type: str = "auto"
    tts_voice: str | None = None
    image_preprocessing_enabled: bool = False
    adaptive_listening_enabled: bool = False
    vad_rms_threshold: float = 0.003
    vad_onset_chunks: int = 3
    vad_min_duration_seconds: float = 0.7
    vad_trailing_silence_seconds: float = 0.7
    vad_max_duration_seconds: float = 3.0
    continuous_vision_enabled: bool = False
    continuous_vision_interval_seconds: float = 0.5
    continuous_duplicate_window_seconds: float = 3.0

    @classmethod
    def load(cls) -> "Settings":
        try:
            settings = cls(
                name=os.getenv("VISIONGUIDE_NAME", cls.name),
                version=os.getenv("VISIONGUIDE_VERSION", cls.version),
                environment=os.getenv("VISIONGUIDE_ENV", cls.environment),
                log_level=os.getenv("VISIONGUIDE_LOG_LEVEL", cls.log_level).upper(),
                microphone_device=os.getenv("VISIONGUIDE_MICROPHONE_DEVICE") or None,
                audio_sample_rate=int(
                    os.getenv(
                        "VISIONGUIDE_AUDIO_SAMPLE_RATE", str(cls.audio_sample_rate)
                    )
                ),
                audio_channels=int(
                    os.getenv("VISIONGUIDE_AUDIO_CHANNELS", str(cls.audio_channels))
                ),
                stt_model_size=os.getenv(
                    "VISIONGUIDE_STT_MODEL_SIZE", cls.stt_model_size
                ),
                stt_device=os.getenv("VISIONGUIDE_STT_DEVICE", cls.stt_device).lower(),
                stt_compute_type=os.getenv(
                    "VISIONGUIDE_STT_COMPUTE_TYPE", cls.stt_compute_type
                ).lower(),
                tts_voice=os.getenv("VISIONGUIDE_TTS_VOICE") or None,
                image_preprocessing_enabled=cls._parse_bool(
                    os.getenv("VISIONGUIDE_IMAGE_PREPROCESSING_ENABLED", "false")
                ),
                adaptive_listening_enabled=cls._parse_bool(
                    os.getenv("VISIONGUIDE_ADAPTIVE_LISTENING_ENABLED", "false")
                ),
                vad_rms_threshold=float(
                    os.getenv("VISIONGUIDE_VAD_RMS_THRESHOLD", str(cls.vad_rms_threshold))
                ),
                vad_onset_chunks=int(
                    os.getenv("VISIONGUIDE_VAD_ONSET_CHUNKS", str(cls.vad_onset_chunks))
                ),
                vad_min_duration_seconds=float(
                    os.getenv(
                        "VISIONGUIDE_VAD_MIN_DURATION_SECONDS",
                        str(cls.vad_min_duration_seconds),
                    )
                ),
                vad_trailing_silence_seconds=float(
                    os.getenv(
                        "VISIONGUIDE_VAD_TRAILING_SILENCE_SECONDS",
                        str(cls.vad_trailing_silence_seconds),
                    )
                ),
                vad_max_duration_seconds=float(
                    os.getenv(
                        "VISIONGUIDE_VAD_MAX_DURATION_SECONDS",
                        str(cls.vad_max_duration_seconds),
                    )
                ),
                continuous_vision_enabled=cls._parse_bool(
                    os.getenv("VISIONGUIDE_CONTINUOUS_VISION_ENABLED", "false")
                ),
                continuous_vision_interval_seconds=float(
                    os.getenv(
                        "VISIONGUIDE_CONTINUOUS_VISION_INTERVAL_SECONDS",
                        str(cls.continuous_vision_interval_seconds),
                    )
                ),
                continuous_duplicate_window_seconds=float(
                    os.getenv(
                        "VISIONGUIDE_CONTINUOUS_DUPLICATE_WINDOW_SECONDS",
                        str(cls.continuous_duplicate_window_seconds),
                    )
                ),
            )
        except ValueError as error:
            raise ConfigurationError("invalid numeric speech configuration") from error
        settings.validate()
        return settings

    def validate(self) -> None:
        for field_name in ("name", "version", "environment"):
            if not getattr(self, field_name).strip():
                raise ConfigurationError(f"{field_name} must not be empty")
        if self.log_level not in {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}:
            raise ConfigurationError(f"unsupported log level: {self.log_level}")
        if self.audio_sample_rate <= 0:
            raise ConfigurationError("audio_sample_rate must be positive")
        if self.audio_channels != 1:
            raise ConfigurationError("audio_channels must be 1 for speech input")
        if not self.stt_model_size.strip():
            raise ConfigurationError("stt_model_size must not be empty")
        if self.stt_device not in {"auto", "cpu", "cuda"}:
            raise ConfigurationError(f"unsupported STT device: {self.stt_device}")
        if self.stt_compute_type not in {
            "auto",
            "int8",
            "int8_float16",
            "float16",
            "float32",
        }:
            raise ConfigurationError(
                f"unsupported STT compute type: {self.stt_compute_type}"
            )
        if self.tts_voice is not None and not self.tts_voice.strip():
            raise ConfigurationError("tts_voice must not be blank")
        if not math.isfinite(self.vad_rms_threshold) or self.vad_rms_threshold <= 0:
            raise ConfigurationError("vad_rms_threshold must be positive")
        if self.vad_onset_chunks < 1:
            raise ConfigurationError("vad_onset_chunks must be at least 1")
        if not math.isfinite(self.vad_min_duration_seconds) or self.vad_min_duration_seconds <= 0:
            raise ConfigurationError("vad_min_duration_seconds must be positive")
        if not math.isfinite(self.vad_trailing_silence_seconds) or self.vad_trailing_silence_seconds <= 0:
            raise ConfigurationError("vad_trailing_silence_seconds must be positive")
        if not math.isfinite(self.vad_max_duration_seconds) or self.vad_max_duration_seconds <= 0:
            raise ConfigurationError("vad_max_duration_seconds must be positive")
        if self.vad_min_duration_seconds > self.vad_max_duration_seconds:
            raise ConfigurationError("vad minimum duration must not exceed maximum duration")
        if self.vad_trailing_silence_seconds >= self.vad_max_duration_seconds:
            raise ConfigurationError("vad trailing silence must be less than maximum duration")
        if not math.isfinite(self.continuous_vision_interval_seconds) or (
            self.continuous_vision_interval_seconds <= 0
        ):
            raise ConfigurationError(
                "continuous_vision_interval_seconds must be positive"
            )
        if not math.isfinite(self.continuous_duplicate_window_seconds) or (
            self.continuous_duplicate_window_seconds < 0
        ):
            raise ConfigurationError(
                "continuous_duplicate_window_seconds must be non-negative"
            )

    @staticmethod
    def _parse_bool(value: str) -> bool:
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
        raise ValueError("invalid boolean configuration")
