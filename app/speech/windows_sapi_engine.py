"""Windows SAPI text-to-speech adapter."""

from collections.abc import Callable
import base64
from io import BytesIO
import os
from pathlib import Path
import subprocess
import tempfile
import wave

from app.models import AudioData


class TextToSpeechError(RuntimeError):
    """Base error for text-to-speech failures."""


class TTSInputError(TextToSpeechError, ValueError):
    """Raised when text-to-speech input is invalid."""


class TTSBackendError(TextToSpeechError):
    """Raised when the Windows SAPI backend fails."""


class TTSAudioFormatError(TextToSpeechError):
    """Raised when SAPI returns an unsupported audio format."""


def _powershell_sapi_backend(text: str, voice: str | None) -> bytes:
    """Generate a mono 16-bit WAV file through Windows' built-in SAPI."""
    if os.name != "nt":
        raise TTSBackendError("Windows SAPI is only available on Windows")

    output_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as output:
            output_path = output.name
        command = """
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(
    16000,
    [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono
)
$synth.SetOutputToWaveFile($env:VISIONGUIDE_SAPI_OUTPUT, $format)
if ($env:VISIONGUIDE_SAPI_VOICE) {
    $synth.SelectVoice($env:VISIONGUIDE_SAPI_VOICE)
}
$synth.Speak($env:VISIONGUIDE_SAPI_TEXT)
$synth.Dispose()
"""
        encoded_command = base64.b64encode(
            command.encode("utf-16le")
        ).decode("ascii")
        environment = os.environ.copy()
        environment["VISIONGUIDE_SAPI_OUTPUT"] = output_path
        environment["VISIONGUIDE_SAPI_TEXT"] = text
        environment["VISIONGUIDE_SAPI_VOICE"] = voice or ""
        subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-EncodedCommand",
                encoded_command,
            ],
            check=True,
            capture_output=True,
            text=True,
            env=environment,
        )
        return Path(output_path).read_bytes()
    except FileNotFoundError as error:
        raise TTSBackendError("PowerShell is unavailable for Windows SAPI") from error
    except subprocess.CalledProcessError as error:
        details = error.stderr.strip() or "no diagnostic output"
        raise TTSBackendError(f"Windows SAPI synthesis failed: {details}") from error
    except OSError as error:
        raise TTSBackendError("Windows SAPI audio could not be read") from error
    finally:
        if output_path is not None:
            Path(output_path).unlink(missing_ok=True)


def _wav_to_audio_data(wav_bytes: bytes) -> AudioData:
    try:
        with wave.open(BytesIO(wav_bytes), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            if wav_file.getcomptype() != "NONE":
                raise TTSAudioFormatError("SAPI returned compressed audio")
            samples = wav_file.readframes(wav_file.getnframes())
    except (EOFError, wave.Error) as error:
        raise TTSAudioFormatError("SAPI returned invalid WAV audio") from error

    if channels != 1 or sample_width != 2 or sample_rate <= 0:
        raise TTSAudioFormatError(
            "SAPI must return mono 16-bit PCM audio with a positive sample rate"
        )
    try:
        return AudioData(samples, sample_rate, channels)
    except ValueError as error:
        raise TTSAudioFormatError("SAPI returned invalid PCM audio") from error


class WindowsSAPITextToSpeech:
    """Convert text to provider-independent PCM audio with Windows SAPI."""

    def __init__(
        self,
        voice: str | None = None,
        backend: Callable[[str, str | None], bytes] | None = None,
    ) -> None:
        if voice is not None and not isinstance(voice, str):
            raise TTSInputError("voice must be a string or None")
        if voice is not None and not voice.strip():
            raise TTSInputError("voice must not be blank")
        self.voice = voice.strip() if voice is not None else None
        self._backend = backend or _powershell_sapi_backend

    def synthesize(self, text: str) -> AudioData:
        """Return synthesized mono 16-bit PCM audio without playing it."""
        if not isinstance(text, str):
            raise TTSInputError("text must be a string")
        if not text.strip():
            raise TTSInputError("text must not be blank")
        try:
            wav_bytes = self._backend(text.strip(), self.voice)
        except TextToSpeechError:
            raise
        except Exception as error:
            raise TTSBackendError("Windows SAPI synthesis failed") from error
        return _wav_to_audio_data(wav_bytes)
