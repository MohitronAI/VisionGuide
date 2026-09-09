# VisionGuide

## Current phase

Stage 1.1 — Minimal VisionGuide Application

## What is included

Stage 1.1 provides a small standard-library-only application that loads basic
configuration, logs its lifecycle, accepts simple terminal commands, returns
text responses, and shuts down cleanly.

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

## Run tests

The tests use Python's standard-library `unittest` runner:

```powershell
python -m unittest discover -s tests -v
```

## Intentionally not implemented

This stage does not include camera, microphone, audio, OCR, speech
recognition, text-to-speech, AI/ML models, hardware adapters, or future
VisionGuide architecture.
