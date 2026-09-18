# VisionGuide Development Progress

## Stage 4.3A-5 — Controlled Mild Gray-World Preprocessor

The optional image-preprocessing boundary now supports a deterministic,
provider-independent Mild Gray-World correction. It is disabled by default
with `VISIONGUIDE_IMAGE_PREPROCESSING_ENABLED=false`; when enabled, a copied
Frame is passed to vision capabilities while the raw captured Frame remains
unchanged. No exposure normalization or other enhancement is included.

Unit tests and controlled validation cover input preservation, bounded
50%-strength correction, deterministic output, configuration, and timing.
Visual improvement and model-accuracy improvement remain separate claims;
real-camera and model comparisons are reported with the Stage 4.3A-5 results.

### Stage 4.3A-5 validation result

The focused preprocessor and full test suites passed, as did compileall,
`pip check`, and `git diff --check`. Three sequential real-camera frames from
the available indoor scene were compared. Mild Gray World visibly reduced the
warm cast while preserving plausible skin and red-object colors. Processing
took approximately 41-63 ms per frame in the YOLO comparison.

YOLO preserved the `person` detection with nearly unchanged confidence in all
three pairs. One pair lost a low-confidence `banana` detection after
preprocessing, so no accuracy improvement is claimed. Gemini comparison was
skipped because `GEMINI_API_KEY` was unavailable. The scene set was not
diverse because no user repositioning was performed during the bounded test.
The evidence supports keeping preprocessing opt-in rather than enabling it by
default.

## 1. Project Overview

VisionGuide is a computer-vision assistant project. Its goal is to help a
person understand what is in front of a camera. A camera supplies images,
vision tools find objects or read text, and a higher-level understanding
component can answer questions about an image.

The project is being built in small stages. The camera, object detector, OCR
engine, and image-understanding adapter now exist as separate components. The
complete voice-driven assistant is not implemented yet.

A simple view of the intended flow is:

```text
Camera
  ↓
Frame
  ↓
AI Vision
  ↓
Understanding
  ↓
Response
  ↓
Future Voice Output
```

The current implementation covers the camera, independent vision
capabilities, speech input, command routing, decision-making, and
text-to-speech as separate components. Continuous end-to-end operation and
runtime orchestration remain future work.

## 2. Development Strategy

VisionGuide is being developed step-by-step instead of as one large program.
This makes each part easier to understand, test, replace, and validate.

The main principles are:

- **Laptop-first development:** The laptop is being used as the first practical
  hardware platform because it provides a camera, GPU, operating system, and
  convenient development tools.
- **Modular architecture:** Camera access, frame management, object detection,
  OCR, and image understanding are separate modules with clear boundaries.
- **Hardware abstraction:** Core code depends on interfaces such as `Camera`,
  `Microphone`, and `AudioOutput` instead of depending directly on one
  physical device.
- **Provider-independent AI components:** The project converts external
  library results into VisionGuide models. This keeps the core code from being
  tied to PaddleOCR, Ultralytics, or OpenAI data structures.
- **Unit testing at each stage:** Every completed stage adds tests for its
  behavior and error handling.
- **Real hardware and software validation:** Unit tests are supplemented with
  real webcam, GPU, CUDA, and WSL2 checks.
- **Future platform migration:** The interfaces are intended to make a later
  move to Raspberry Pi or another platform easier.

The environment, software foundation, camera, frame manager, YOLO adapter,
PaddleOCR adapter, vision-understanding abstraction, and Phase 3 components
are completed individually. The complete voice loop, Stage 4.1 orchestration,
Raspberry Pi integration, and continuous operation are future work.

## 3. Stage 0 — Development Environment

Stage 0 established a repeatable development environment on Windows. The
project is developed from `D:\VisionGuide_V1` using VS Code, Git, and GitHub.
The project uses a Python virtual environment at `.venv`.

The validated Windows environment includes:

- Python **3.12.10**
- The project virtual environment:
  `D:\VisionGuide_V1\.venv\Scripts\python.exe`
- OpenCV for camera access
- PyTorch with CUDA support
- An NVIDIA **RTX 3050 Laptop GPU**
- CUDA availability confirmed in PyTorch
- WSL2 with GPU access confirmed

Git provides local checkpoints and GitHub provides the repository history and
collaboration workflow.

PaddleOCR was intentionally kept out of the Windows VisionGuide `.venv`.
PaddleOCR and PaddlePaddle have their own dependency and runtime requirements,
so OCR was validated in the separate WSL2 environment
`/home/mohit/visionguide-ocr`. This keeps the main Windows requirements
focused on the Windows application while still allowing GPU OCR validation.
WSL2 GPU access was verified with the RTX 3050.

## 4. Stage 1 — Software Foundation

Stage 1 created the stable application structure that later vision components
can use.

### 4.1 Stage 1.1 — Minimal Application

Stage 1.1 created a small runnable application in
`app/application.py` and `main.py`.

The application has a simple lifecycle:

1. It loads configuration.
2. It initializes and enters a running state.
3. It accepts simple terminal commands such as `status`, `hello`, and `quit`.
4. It returns safe text responses.
5. It shuts down cleanly.

This stage proved that the repository could run a basic application before
hardware and AI features were added.

### 4.2 Stage 1.2 — Core Data Models

Common data models give different modules a shared language. Instead of
passing library-specific objects throughout the application, components
exchange small VisionGuide values.

- **Frame:** Represents one captured image. It has a frame ID, an optional
  timestamp, and metadata. The camera stores the actual image in
  `Frame.metadata["image"]`.
- **Command:** Represents user input. It preserves the raw text and can also
  provide normalized text and a command type.
- **BoundingBox:** Describes a rectangular region with `x`, `y`, `width`, and
  `height`.
- **Detection:** Describes an object found in an image. It contains a label,
  confidence score, bounding box, and optional metadata.
- **Response:** Represents text returned by the application, along with a
  response type and optional metadata.

These shared models allow the camera, AI adapters, and future decision logic to
work together without sharing implementation details.

### 4.3 Stage 1.3 — Platform Interfaces

Stage 1.3 added hardware-independent protocols:

- **Camera:** `start()`, `capture_frame()`, and `stop()`
- **Microphone:** `start()`, `capture_audio()`, and `stop()`
- **AudioOutput:** `start()`, `play(audio_data)`, and `stop()`

An interface describes what a component can do without saying how a particular
laptop, Raspberry Pi, or mobile device does it. This means the application can
depend on the `Camera` contract while a laptop adapter or a future Raspberry Pi
adapter supplies the actual implementation.

### 4.4 Stage 1.4 — Configuration, Logging and Error Handling

Stage 1.4 added the supporting runtime behavior needed by a real application.

- **Configuration:** `Settings` provides typed runtime settings such as the
  application name, version, environment, and log level.
- **Environment variables:** Supported values can be overridden without
  changing source code. Invalid values are rejected.
- **Logging:** Central logging configuration gives the application consistent
  lifecycle and error messages.
- **Validation:** Configuration and selected inputs are checked early, with
  clear validation errors.
- **Error handling:** Invalid commands and runtime problems are handled
  explicitly instead of being silently ignored.

## 5. Stage 2 — Vision System

Stage 2 added actual visual-processing capabilities while keeping each
capability independently testable.

### 5.1 Stage 2.1 — Laptop Camera

`LaptopCamera` is the concrete laptop implementation of the `Camera`
interface. It uses OpenCV's `VideoCapture` internally, so OpenCV details do
not leak into the rest of the application.

Its behavior is:

- `start()` opens the configured camera index.
- `capture_frame()` reads one image and creates a VisionGuide `Frame`.
- Each frame receives an ID such as `laptop-camera-1`.
- Each frame receives a UTC timestamp.
- The OpenCV image is stored in `Frame.metadata["image"]`.
- `stop()` releases the camera safely.
- Camera-open and frame-capture failures raise explicit camera errors.

Real hardware validation succeeded:

- The real laptop webcam opened.
- A real frame was captured.
- The image was 1280 x 720 pixels, represented by an array shape of
  `(720, 1280, 3)`.
- The image data type was `uint8`.
- The camera was released successfully.

### 5.2 Stage 2.2 — Frame Manager

`FrameManager` separates frame storage from camera hardware. It receives a
camera through the `Camera` interface and does not need to know whether that
camera is a laptop webcam or another device.

It:

- Requests frames from the injected camera.
- Stores the most recent frame as `latest_frame`.
- Provides a bounded recent-frame history.
- Leaves image processing to other components.

The real laptop camera was connected to `FrameManager`, and the integration
was validated with a real captured frame. The manager returned the captured
frame as its latest frame and retained it in its bounded history.

### 5.3 Stage 2.3 — YOLO Object Detection

Object detection finds recognizable objects in an image. The project uses an
injected pretrained YOLO model and converts its output into VisionGuide
objects:

```text
Camera/Image
   ↓
YOLO
   ↓
Objects
   ↓
Detection objects
```

`ObjectDetector`:

- Accepts a VisionGuide `Frame`.
- Reads the image from `Frame.metadata["image"]`.
- Calls the configured YOLO model.
- Converts corner coordinates into VisionGuide `BoundingBox` values.
- Converts class IDs into labels such as `person` or `chair`.
- Preserves confidence values and useful detection metadata.
- Applies a configurable confidence threshold, defaulting to `0.25`.
- Can request a specific device, including CUDA device `0`.

Real QA validation used:

- Model: `yolo26n.pt`
- Input: a real frame from the laptop webcam
- GPU: NVIDIA RTX 3050 Laptop GPU
- Device: CUDA device `0`
- Inference: successful
- Detections: `2`
- `person`: confidence approximately `0.9081`
- `chair`: confidence approximately `0.2503`

The model was downloaded temporarily because it was not already present for
the validation. The temporary `yolo26n.pt` file was removed afterward. It is
not part of the committed project files.

### 5.4 Stage 2.4 — PaddleOCR

OCR means optical character recognition: converting text visible in an image
into machine-readable text. OCR is useful for signs, labels, documents, and
other text that object detection alone cannot understand.

`PaddleOCRAdapter` implements the project OCR boundary. It accepts an image
or a VisionGuide `Frame`, calls PaddleOCR, and returns `OCRResult` values
containing:

- recognized `text`
- a `confidence` score
- an optional `BoundingBox`

The OCR protocol and `OCRResult` model prevent PaddleOCR-specific objects from
spreading into the rest of the application.

PaddleOCR was kept in the separate WSL2 environment rather than installed in
the main Windows VisionGuide `.venv`. The validated setup was:

- WSL2 distribution: `Ubuntu-D`
- Environment: `/home/mohit/visionguide-ocr`
- PaddlePaddle: `3.3.1`
- PaddleOCR: `3.7.0`
- GPU device: `gpu:0`
- GPU: NVIDIA RTX 3050

Real OCR inference succeeded in WSL2. A generated test image containing
`VisionGuide QA 2026` was recognized as:

```text
VisionGuide QA 2026
```

The reported confidence was approximately `0.99997`.

This validates the isolated OCR runtime and GPU path. Windows-to-WSL
application integration is not implemented in this stage.

### 5.5 Stage 2.5 — Vision Understanding

YOLO can identify objects, but it does not provide a complete answer to an
open-ended question about a scene. OCR can read text, but it does not explain
the whole image. Vision understanding provides a higher-level image question
and answer capability.

The project includes:

- **VisionResult:** A provider-independent answer containing text.
- **VisionUnderstanding:** An interface with `analyze(image, question)`.
- **OpenAIVisionAdapter:** An adapter that sends an image and question to the
  OpenAI Responses API and returns a `VisionResult`.

The conceptual operation is:

```text
Image + Question
       ↓
VisionUnderstanding provider
       ↓
Answer
```

The interface keeps the rest of VisionGuide independent from OpenAI. Another
provider or local model could be added later without changing callers that
depend on `VisionUnderstanding`.

The adapter uses:

- the OpenAI SDK listed in `requirements.txt`
- `VISION_API_KEY` for the credential
- `VISION_MODEL` for the selected model, with an adapter default

The tests use a fake client, so they verify request construction, image
encoding, result conversion, validation, and provider-failure handling without
calling the real service.

The real OpenAI Vision API was **not tested** because no local API credentials
were configured. No API key was added to the repository or displayed during
validation.

## 6. Current Architecture

The current implementation has separate, reusable components:

```text
VisionGuide
    │
    ├── Camera
    │      ↓
    │   FrameManager
    │      ↓
    │   Frame
    │
    ├── ObjectDetector
    │      ↓
    │   Detection[]
    │
    ├── PaddleOCRAdapter
    │      ↓
    │   OCRResult[]
    │
    └── VisionUnderstanding
           ↓
       VisionResult
```

These components are currently separate and have not yet been connected into
the complete voice-driven workflow. In particular, there is not yet a
continuous loop that captures frames, combines detection and OCR results,
accepts speech commands, chooses an action, and speaks a response.

## 7. Important Project Files

| File / Folder | Purpose |
|---|---|
| `app/application.py` | Minimal application lifecycle and terminal command handling |
| `app/models/` | Shared immutable data models such as `Frame`, `Command`, `Detection`, `OCRResult`, and `VisionResult` |
| `app/platform/interfaces/` | Hardware and provider-independent protocols |
| `app/platform/laptop/camera.py` | OpenCV-backed laptop webcam adapter |
| `app/vision/frame_manager.py` | Latest-frame and bounded-history management |
| `app/vision/object_detector.py` | YOLO output conversion into VisionGuide detections |
| `app/vision/ocr_engine.py` | PaddleOCR adapter and OCR result conversion |
| `app/vision/vision_analyzer.py` | OpenAI vision-understanding adapter |
| `tests/` | Unit tests for the application, models, interfaces, adapters, and validation behavior |
| `requirements.txt` | Main Windows Python runtime dependencies |
| `.env.example` | Safe configuration placeholder and environment-variable guidance |
| `README.md` | Existing project usage and implementation notes |

## 8. Testing and Validation

### Automated Tests

The complete test command currently reports:

```text
Ran 74 tests
OK
```

Therefore, the current automated result is **74/74 tests passing**. The tests
cover the application lifecycle, configuration, logging, validation, shared
models, platform protocols, laptop-camera behavior, frame management, object
detection conversion, OCR conversion, and vision-understanding behavior.

### Real Hardware / AI Validation

The following checks were performed with the available hardware and software:

- **Camera: PASS** — The real laptop webcam opened, returned a 1280 x 720
  `uint8` frame, and was released.
- **FrameManager + camera: PASS** — `FrameManager` captured and stored a real
  webcam frame.
- **YOLO + real camera + GPU: PASS** — `yolo26n.pt` ran on CUDA device `0`
  using the RTX 3050 and produced two detections.
- **PaddleOCR + WSL2 GPU: PASS** — WSL2 GPU OCR recognized
  `VisionGuide QA 2026` at approximately `0.99997` confidence.
- **Project imports: PASS** — The completed application and vision modules
  imported successfully.

### Not Yet Validated

The following limitations remain visible and should not be hidden:

- **Speaker: FAIL** — A Windows test tone was issued, but it was not audible
  during manual confirmation.
- **Microphone and speech-to-text: PASS** — The Windows microphone captured
  mono 16 kHz PCM audio, and the local faster-whisper adapter transcribed a
  real four-second recording.
- **OpenAI Vision: SKIPPED** — Local API credentials were not configured, so
  no real provider request was made.

## 9. Git Development Checkpoints

The important completed checkpoints verified in the repository history are:

| Commit | Verified history entry and purpose |
|---|---|
| `85df447` | `Add initial project files including environment and configuration settings` — initial repository environment, VS Code settings, `.env.example`, and baseline environment test |
| `05c0494` | `Merge Stage 1.1 minimal application foundation` |
| `874b50c` | `Merge Stage 1.2 core data models` |
| `cd605b0` | `Merge Stage 1.3 platform interfaces` |
| `fc591e5` | `Merge Stage 1.4 configuration logging and error handling` |
| `39bcb2b` | `Merge Stage 2.1 laptop camera adapter` |
| `cd03ecc` | `Merge commit '35d79f8'` — contains the Stage 2.2 FrameManager and Stage 2.3 object detector implementation |
| `176fcb9` | `Agent host session 56df7034-3d09-4e2d-98a8-bacfca1a1457 - turn 18` — contains the Stage 2.4 OCR implementation |
| `3bffa3f` | `Implement Stage 2.5 vision understanding` |

The last two entries use the exact subjects present in Git history. The
implementation contents were inspected to associate them with the OCR and
vision-understanding stages.

## 10. Current Project Status

### Completed

- Windows development environment and project virtual environment
- Stage 1 software foundation
- Shared data models
- Platform interfaces
- Configuration, logging, validation, and error handling
- Laptop camera adapter
- FrameManager
- YOLO object-detection adapter
- PaddleOCR adapter
- Vision-understanding abstraction and OpenAI adapter
- Stage 3.1 Speech-to-Text
- Stage 3.2 Text-to-Speech
- Stage 3.3 Command Router
- Stage 3.4 Decision Engine
- Stage 3.5 Response Engine
- Stage 3.6 Integration & Orchestration Audit

### Stage 3.6 Audit Result

Stage 3.6 was an architectural, read-only integration audit. The result was
**READY WITH WARNINGS**.

The audit confirmed that the individual Phase 3 components are complete and
remain separated by provider-independent boundaries. It also recorded these
future orchestration observations:

- `SpeechToTextResult.text` must be passed to `CommandRouter.route()`.
- TTS `AudioData` must be adapted to the current `AudioOutput.play(bytes)`
  contract.
- PaddleOCR currently runs in the separately validated WSL2 runtime and has
  no Windows IPC/service bridge.
- `STATUS`, `HELLO`, and `EXIT` currently collapse into `NO_ACTION` at the
  Decision Engine level and need explicit lifecycle handling.
- A central pipeline/orchestration layer must own lifecycle, capability
  dispatch, error policy, and cleanup.
- Integration tests using fakes are required for the future orchestration
  layer.

These findings are not blockers requiring redesign of the completed Phase 3
components. Phase 3 is complete as a set of independent components, but it
is not yet fully integrated end to end.

### Validated

- 74/74 automated tests
- Real laptop camera capture
- Real camera plus FrameManager integration
- Real YOLO GPU inference on the RTX 3050
- Real PaddleOCR GPU inference in WSL2
- Completed project-module imports

### Remaining Validation

- Speaker output needs troubleshooting because the test tone was not audible.
- Microphone capture needs an approved existing recording backend.
- A real OpenAI Vision request needs local credentials.

## 11. What Comes Next

Phase 3 provides independently tested components for speech-to-text,
text-to-speech, command routing, decision-making, and response generation.
The current component-level flow begins with:

```text
Microphone
   ↓
Audio
   ↓
Speech-to-Text
   ↓
Transcript
   ↓
Command Router
   ↓
Command
```

Stage 3.1 through Stage 3.6 are implemented. Stage 4.1 adds the
provider-independent `VisionGuidePipeline` and integrates one-request
processing into the application lifecycle. Fake integration tests cover the
object, OCR, and vision-question paths, lifecycle commands, errors, cleanup,
and the required data boundaries.

Stage 4.2 adds an opt-in synchronous `ContinuousVisionService` for
rate-limited object detection. It uses deterministic label-count signatures
and a duplicate-suppression window. OCR and vision questions remain
request-driven, and continuous mode does not process microphone questions
simultaneously. PaddleOCR remains architecturally supported but unavailable
in the Windows runtime because its validated provider remains isolated in
WSL2. Intelligent prioritization and advanced recovery remain future stages.

## 12. Simple Final Summary

VisionGuide started as an empty project. We first created a stable Windows
development environment, then built the software foundation, camera input,
independent AI vision modules, and the Phase 3 voice components. Stage 4.1
connects those components for one-request processing, and Stage 4.2 adds
opt-in continuous object detection with injected providers and deterministic
integration tests. OCR remains unavailable in the Windows runtime, and
intelligent prioritization remains future work.
