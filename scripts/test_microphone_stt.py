"""Manual Stage 3.1 microphone and transcription check.

Run from the repository root with:
    D:/VisionGuide_V1/.venv/Scripts/python.exe -m scripts.test_microphone_stt
"""

from time import perf_counter

from app.platform.laptop import LaptopMicrophone
from app.speech import FasterWhisperSTTAdapter


def main() -> None:
    devices = LaptopMicrophone.list_input_devices()
    print("Input devices:")
    for device in devices:
        print(f"  {device.index}: {device.name} ({device.channels} channels)")

    microphone = LaptopMicrophone()
    microphone.start()
    try:
        started = perf_counter()
        audio = microphone.capture_audio(4.0)
        recording_time = perf_counter() - started
    finally:
        microphone.stop()

    print(
        f"Recorded {audio.duration_seconds:.2f}s, "
        f"{audio.sample_rate} Hz, {audio.channels} channel(s), "
        f"{len(audio.samples)} bytes in {recording_time:.2f}s"
    )

    stt = FasterWhisperSTTAdapter()
    started = perf_counter()
    result = stt.transcribe(audio)
    transcription_time = perf_counter() - started
    print(f"Model: {stt.model_size}")
    print(f"Device: {stt.device}; compute type: {stt.compute_type}")
    print(f"Transcription time: {transcription_time:.2f}s")
    print(f"Recognized text: {result.text}")


if __name__ == "__main__":
    main()
