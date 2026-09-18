"""Manual opt-in adaptive microphone test; does not save raw audio."""

from app.config.settings import Settings
from app.platform.laptop import LaptopMicrophone
from app.utils.logger import configure_logging


def main() -> None:
    settings = Settings.load()
    configure_logging("INFO")
    microphone = LaptopMicrophone(
        device=settings.microphone_device,
        sample_rate=settings.audio_sample_rate,
        channels=settings.audio_channels,
        adaptive_listening_enabled=True,
        vad_rms_threshold=settings.vad_rms_threshold,
        vad_onset_chunks=settings.vad_onset_chunks,
        vad_min_duration_seconds=settings.vad_min_duration_seconds,
        vad_trailing_silence_seconds=settings.vad_trailing_silence_seconds,
        vad_max_duration_seconds=settings.vad_max_duration_seconds,
    )
    microphone.start()
    try:
        print("Listening... speak when ready.")
        audio = microphone.capture_audio_adaptive()
    finally:
        microphone.stop()
    print(
        f"Stopped: duration={audio.duration_seconds:.3f}s, "
        f"sample_rate={audio.sample_rate}, channels={audio.channels}, "
        f"speech_detected={microphone.last_adaptive_speech_detected}, "
        f"max_duration_reached={microphone.last_adaptive_max_duration_reached}"
    )


if __name__ == "__main__":
    main()
