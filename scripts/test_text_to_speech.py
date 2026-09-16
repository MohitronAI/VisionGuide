"""Manual Stage 3.2 Windows SAPI and speaker check.

Run from the repository root with:
    D:/VisionGuide_V1/.venv/Scripts/python.exe -m scripts.test_text_to_speech
"""

import numpy as np
import sounddevice as sd

from app.speech import WindowsSAPITextToSpeech


def main() -> None:
    audio = WindowsSAPITextToSpeech().synthesize(
        "VisionGuide text to speech is working."
    )
    samples = np.frombuffer(audio.samples, dtype="<i2")
    print(
        f"Synthesized {audio.duration_seconds:.2f}s of "
        f"{audio.sample_rate} Hz, {audio.channels} channel PCM audio."
    )
    print("Playing through the default Windows output device...")
    sd.play(samples, samplerate=audio.sample_rate, blocking=True)
    print("Playback API completed. Confirm manually that the sentence was audible.")


if __name__ == "__main__":
    main()
