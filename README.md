# VisionGuide

## Current phase

Stage 1.4 — Configuration, Logging & Error Handling

## What is included

Stage 1.1 provides a small standard-library-only application that loads basic
configuration, logs its lifecycle, accepts simple terminal commands, returns
text responses, and shuts down cleanly. Stage 1.2 adds lightweight shared data
models for frames, commands, detections, and responses. Stage 1.3 adds
hardware-independent platform interfaces without implementing hardware access.
Stage 1.4 adds typed runtime settings, centralized console logging, and basic
configuration/error validation.

## Development environment

Use the project virtual environment with Python 3.12:

```powershell
D:\VisionGuide_V1\.venv\Scripts\Activate.ps1
```

## Run the application

From the project root:

```powershell
python main.py
```

Enter `status`, `hello`, or `quit`. Unknown commands are reported safely.

## Configuration

Runtime configuration is loaded by `app/config/settings.py`. The defaults are
defined in the `Settings` dataclass, and supported environment variables can
override those values, including `VISIONGUIDE_NAME`, `VISIONGUIDE_VERSION`,
`VISIONGUIDE_ENV`, and `VISIONGUIDE_LOG_LEVEL`.

The file `app/config/defaults.yaml` is currently informational/reference
configuration only; it is not loaded by the application. This may be revisited
in a future configuration stage if a real YAML configuration source becomes
necessary.

## Run tests

The tests use Python's standard-library `unittest` runner:

```powershell
python -m unittest discover -s tests -v
```

## Intentionally not implemented

This stage does not include camera, microphone, audio, OCR, speech
recognition, text-to-speech, AI/ML models, hardware adapters, or future
VisionGuide architecture.
