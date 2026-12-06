# VisionGuide

## Current phase

Stage 6.3 — Camera Stability, Response Latency & Natural-Language Commands

## What is included

Stage 1.1 provides a small standard-library-only application that loads basic
configuration, logs its lifecycle, accepts simple terminal commands, returns
text responses, and shuts down cleanly. Stage 1.2 adds lightweight shared data
models for frames, commands, detections, and responses. Stage 1.3 adds
hardware-independent platform interfaces without implementing hardware access.
Stage 1.4 adds typed runtime settings, centralized console logging, and basic
configuration/error validation.
Stage 2.1 adds a concrete OpenCV laptop webcam adapter behind the existing
hardware-independent `Camera` protocol. The adapter returns the shared `Frame`
model with the captured image in `Frame.metadata["image"]`.
Stage 2.2 adds a lightweight `FrameManager` that depends on the existing
`Camera` protocol, stores the latest captured frame, and optionally retains a
bounded recent-frame history without processing image data.
Stage 2.3 adds a modular `ObjectDetector` that accepts a `Frame`, reads the
image payload from `Frame.metadata["image"]`, and converts YOLO detection output
into VisionGuide `BoundingBox` and `Detection` objects.
Stage 2.4 adds a hardware-independent `OCR` protocol, an immutable
`OCRResult` model, and a `PaddleOCRAdapter` that converts PaddleOCR output into
VisionGuide results without exposing PaddleOCR objects to the core.
Stage 3.1 adds a provider-independent speech input pipeline with a
sounddevice-backed laptop microphone adapter and a reusable faster-whisper
adapter.
Stage 3.2 adds a provider-independent text-to-speech contract and an offline
Windows SAPI adapter that returns mono 16-bit PCM audio without owning speaker
playback.
Stage 3.3 adds a standalone deterministic command router that normalizes
transcript text and classifies it into shared command types. It does not
execute commands or connect to hardware or vision capabilities.
The Stage 4.4.1 router expansion adds deterministic relationship and object
verification intents, including natural handheld/self-object phrasing, while
preserving the existing object, text-reading, lifecycle, and vision-question
commands. Routing remains local and rule-based.
Stage 3.4 adds a deterministic decision engine that maps commands to
capabilities without executing them. Stage 3.5 adds a provider-independent
response engine that converts capability results into the shared `Response`
model. Stage 3.6 completed a read-only integration audit; Stage 4.1 later
implemented the one-request runtime orchestration, and Stage 4.2 added optional
continuous object detection.

## Architecture path

```text
Laptop Camera
     ↓
    Frame
     ↓
FrameManager
     ↓
ObjectDetector
     ↓
YOLO26n
     ↓
Detection[]
```

The OCR boundary follows the same platform-independent pattern:

```text
Frame
  ↓
OCR Protocol
  ↓
PaddleOCRAdapter
  ↓
OCRResult[]
```

## Runtime dependencies

Install the tracked runtime dependencies in the Python 3.12 environment:

```powershell
D:\VisionGuide_V1\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The current Stage 2.3 runtime stack includes OpenCV, Ultralytics, PyTorch, and
Torchvision. The verified environment is Python 3.12.10 with CUDA-enabled
PyTorch and an RTX 3050 Laptop GPU.

## Laptop camera dependency

The implementation lives in `app/platform/laptop/camera.py`; OpenCV camera
objects are kept inside `LaptopCamera` and are not exposed to application core
code.

### Manual laptop camera verification

From the project root, run this one-shot check. It opens the default webcam,
captures one frame, verifies image data, and releases the camera:

```powershell
@'
from app.platform.laptop import LaptopCamera

camera = LaptopCamera()
try:
    camera.start()
    frame = camera.capture_frame()
    image = frame.metadata["image"]
    print(f"Captured {frame.frame_id}: shape={image.shape}, dtype={image.dtype}")
finally:
    camera.stop()
    print("Camera released.")
'@ | D:\VisionGuide_V1\.venv\Scripts\python.exe -
```

The command should print a non-empty image shape and `Camera released.`.
After it exits, the webcam should be available to another application.

## Object detection

The current detector implementation is in `app/vision/object_detector.py`.
It accepts an injected model backend and transforms a VisionGuide `Frame`
into a list of `Detection` objects.

The detector reads the image payload from `Frame.metadata["image"]`, invokes the
configured model with a configurable device, and applies a default confidence
threshold of `0.25`. Detections below that threshold are omitted before they are
returned to the caller. YOLO bounding boxes are converted from `x1, y1, x2, y2`
to the VisionGuide `BoundingBox` model using `x`, `y`, `width`, and `height`.

### Object detector example

```python
from app.models import Frame
from app.vision import ObjectDetector
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
detector = ObjectDetector(model, device=0, confidence_threshold=0.25)
frame = Frame(frame_id="frame-1", metadata={"image": image})
detections = detector.detect(frame)
```

The verified model path is `yolo26n.pt`. The model is injected for testability
and is reused across frames rather than recreated for each call.

## OCR

The OCR abstraction is defined by the `OCR` protocol in
`app/platform/interfaces/ocr.py`. `PaddleOCRAdapter` is implemented in
`app/vision/ocr_engine.py`; it accepts either a VisionGuide `Frame` or an image,
reuses one initialized OCR backend, and returns `OCRResult` values containing
recognized text, confidence, and an optional shared `BoundingBox`.

PaddleOCR is intentionally isolated from the main Windows VisionGuide
environment. The currently validated PaddleOCR runtime uses PaddlePaddle 3.3.1
and PaddleOCR 3.7.0 in a separate WSL2 Ubuntu environment with Python 3.12.10,
CUDA, and the RTX 3050 GPU. PaddleOCR is not listed in the main
`requirements.txt`, and Windows-to-WSL IPC/service integration is not
implemented in this stage.

The validated isolated runtime recognized:

```text
VISIONGUIDE TEST
EXIT - 25 METERS
```

with confidence values of approximately `0.9992765` and `0.9838995`.
Initialization and inference were verified on the GPU. The reported
approximately 0.979-second measurement included OCR object initialization and
model setup, so it is not a steady-state inference benchmark.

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

### Development/test interface

The lightweight Windows desktop interface keeps the existing synchronous
pipeline. With an ESP32 camera it shares the camera service and its single MJPEG
connection; with a laptop camera its preview uses a separate OpenCV capture.
It displays the current
transcript and response, exposes an explicit one-request `Start Listening`
control, and shows microphone, camera, AI-processing, speaker, and
`Ready -> Listening -> Processing -> Speaking -> Ready` state.

Launch it from the project root with:

```powershell
python -m app.ui
```

The generated `yolo26n.pt` model must be present for the default pipeline to
start. The preview camera is independent from request capture, but both still
require an available Windows camera and microphone. Terminal/debug logging
continues to use the existing logging configuration. This interface is a
development/test surface only; it does not add persistence, cloud vision,
continuous OCR, Bluetooth, Raspberry Pi, accounts, or authentication.

The runtime captures one spoken request at a time and routes it
through speech-to-text, command routing, decision-making, the selected vision
capability, response generation, text-to-speech, and speaker playback. Say
`status`, `hello`, or `exit` for lifecycle commands. Say `turn on the camera`
or `enable vision` to start camera acquisition; `turn off the camera` or
`disable vision` stops application capture, including `/capture` fallback,
until explicitly re-enabled. Greetings such as `hi` and `hey` are supported.
Unknown requests are reported safely.

Object detection uses the injected YOLO model. Vision questions require
`VISION_API_KEY` for OpenAI or `GEMINI_API_KEY` with
`VISION_PROVIDER=gemini`; without the selected provider credentials, the
runtime reports that vision understanding is unavailable. OCR remains an injected capability only: PaddleOCR is validated
in the separate WSL2 environment and is not available in the Windows runtime.

Continuous vision is opt-in with
`VISIONGUIDE_CONTINUOUS_VISION_ENABLED=true`. It processes object detection
only, at the configured interval (default `0.5` seconds), and suppresses
unchanged label-count detections for the configured duplicate window (default
`3.0` seconds). OCR and vision questions remain request-driven. Continuous
mode runs synchronously and does not listen for microphone questions at the
same time.

Optional camera preprocessing is disabled by default. Set
`VISIONGUIDE_IMAGE_PREPROCESSING_ENABLED=true` to apply the bounded Mild
Gray-World correction to captured frames before vision capabilities receive
them. The original captured frame remains unchanged in the camera/frame
boundary.

Adaptive listening is an experimental, opt-in microphone mode. Fixed
three-second capture remains the default. Enable it with
`VISIONGUIDE_ADAPTIVE_LISTENING_ENABLED=true` and tune:

```text
VISIONGUIDE_VAD_RMS_THRESHOLD=0.003
VISIONGUIDE_VAD_ONSET_CHUNKS=3
VISIONGUIDE_VAD_MIN_DURATION_SECONDS=0.7
VISIONGUIDE_VAD_TRAILING_SILENCE_SECONDS=0.7
VISIONGUIDE_VAD_MAX_DURATION_SECONDS=3.0
```

The trailing-silence value is configurable because the hardware experiments
did not prove that 700 ms is safe for every natural pause. The hard maximum
remains enforced. Run `python -m scripts.test_adaptive_microphone` for a
microphone-only manual check; it does not save raw audio.

## Configuration

Runtime configuration is loaded by `app/config/settings.py`. The defaults are
defined in the `Settings` dataclass, and supported environment variables can
override those values, including `VISIONGUIDE_NAME`, `VISIONGUIDE_VERSION`,
`VISIONGUIDE_ENV`, and `VISIONGUIDE_LOG_LEVEL`. Vision request timeouts and
attempt counts can be tuned with `VISIONGUIDE_VISION_REQUEST_TIMEOUT_SECONDS`
(default 20 seconds; maximum 60) and
`VISIONGUIDE_VISION_REQUEST_ATTEMPTS` (1 or 2). Gemini SDK HTTP options use
these bounds and a short retry backoff.

The file `app/config/defaults.yaml` is currently informational/reference
configuration only; it is not loaded by the application. This may be revisited
in a future configuration stage if a real YAML configuration source becomes
necessary.

## Run tests

The tests use Python's standard-library `unittest` runner:

```powershell
python -m unittest discover -s tests -v
```

## Speech input

Stage 3.1 captures mono 16 kHz PCM audio through the default Windows input
device and transcribes it with `faster-whisper`. The model defaults to
`base.en`, selects CUDA/float16 when available, and otherwise falls back to
CPU/int8. Settings can be changed with `VISIONGUIDE_MICROPHONE_DEVICE`,
`VISIONGUIDE_STT_MODEL_SIZE`, `VISIONGUIDE_STT_DEVICE`, and
`VISIONGUIDE_STT_COMPUTE_TYPE`.

Run the real microphone and local transcription check from the repository root:

```powershell
D:/VisionGuide_V1/.venv/Scripts/python.exe -m scripts.test_microphone_stt
```

## Text-to-speech

Stage 3.2 uses the built-in Windows SAPI speech engine through
`WindowsSAPITextToSpeech`. The provider converts synthesized speech into the
shared `AudioData` model. Speaker playback remains a separate `AudioOutput`
responsibility; the manual check uses the existing `sounddevice` dependency to
play the generated PCM through the default Windows output device.

Run the Windows SAPI and laptop-speaker smoke test from the repository root:

```powershell
D:/VisionGuide_V1/.venv/Scripts/python.exe -m scripts.test_text_to_speech
```

The command requires Windows PowerShell and a functioning Windows SAPI
installation. It reports when the playback API completes, but audibility still
requires manual confirmation. An optional SAPI voice can be configured with
`VISIONGUIDE_TTS_VOICE`; the value must match an installed Windows voice.

The SAPI adapter is Windows-specific and offline. No cloud API or neural TTS
model is required. Future platforms should provide another `TextToSpeech`
provider and keep using the independent `AudioOutput` boundary.

## Phase 3 status

The following Phase 3 components are complete and independently tested:

- Stage 3.1 — Speech-to-Text
- Stage 3.2 — Text-to-Speech
- Stage 3.3 — Command Router
- Stage 3.4 — Decision Engine
- Stage 3.5 — Response Engine
- Stage 3.6 — Integration & Orchestration Audit

Stage 3.6 was an architectural, read-only audit. Stage 4.1 implemented the
approved one-request orchestration while retaining the provider-independent
boundaries. Stage 4.2 adds opt-in synchronous continuous object detection. The
following limitations remain:

- PaddleOCR currently runs in the separately validated WSL2 runtime and has
  no Windows IPC/service bridge.
- Real OpenAI vision requests require `VISION_API_KEY`.
- Continuous mode does not simultaneously process microphone requests.

## Intentionally not implemented

This stage does not include WSL2 IPC/service integration, intelligent
prioritization, advanced recovery, Raspberry Pi/mobile support, Bluetooth
audio, or other Stage 4.3 functionality.

## Stage 6.3 operational notes

The ESP32 MJPEG worker retains only its newest decoded frame. Stopping a stream
closes the socket and signals the worker; the UI waits only a bounded interval
and reports `Stopping` while an in-progress discovery operation finishes.
Camera controls operate at the VisionGuide application boundary: the current
firmware has no remote sensor-disable endpoint, so turning the camera off stops
all Python-side stream and still-image acquisition but does not power down the
ESP32's local camera worker.

Each voice request logs a monotonic timing summary for microphone capture,
speech recognition, routing, camera startup/capture, YOLO/OCR/Gemini processing,
TTS, playback, and total duration. Gemini timing reports the SDK request
duration; it cannot separate server-side generation from network transit.
These diagnostics do not imply a performance improvement without hardware and
provider measurements.
