"""Lightweight Tkinter development interface for one-request testing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
import logging
import queue
import threading
import tkinter as tk
from tkinter import ttk
from typing import Protocol

from app.models import AudioData, SpeechToTextResult
from app.pipeline import PipelineResult, VisionGuidePipeline

LOGGER = logging.getLogger("visionguide.ui")


class InteractionPhase(Enum):
    READY = "Ready"
    LISTENING = "Listening"
    PROCESSING = "Processing"
    SPEAKING = "Speaking"


@dataclass
class DevelopmentInterfaceState:
    """Observable UI state kept independent from Tk widgets."""

    phase: InteractionPhase = InteractionPhase.READY
    microphone_on: bool = False
    camera_on: bool = False
    camera_status: str = "Stopped"
    ai_processing: bool = False
    speaker_on: bool = False
    transcript: str = ""
    response: str = ""
    error: str = ""

    def begin_listening(self) -> bool:
        if self.phase is not InteractionPhase.READY:
            return False
        self.phase = InteractionPhase.LISTENING
        self.ai_processing = False
        self.error = ""
        return True

    def begin_processing(self) -> None:
        self.phase = InteractionPhase.PROCESSING
        self.ai_processing = True

    def begin_speaking(self) -> None:
        self.phase = InteractionPhase.SPEAKING
        self.ai_processing = False
        self.speaker_on = True

    def finish_request(self, response: str) -> None:
        self.response = response
        self.phase = InteractionPhase.READY
        self.ai_processing = False
        self.speaker_on = False

    def fail_request(self, message: str) -> None:
        self.error = message
        self.phase = InteractionPhase.READY
        self.ai_processing = False
        self.speaker_on = False


class PreviewCapture(Protocol):
    def isOpened(self) -> bool:
        ...

    def read(self) -> tuple[bool, object]:
        ...

    def release(self) -> None:
        ...


class PreviewSource(Protocol):
    def start_preview(self) -> None:
        ...

    def stop_preview(self) -> None:
        ...

    def get_latest(self) -> object | None:
        ...

    def get_status(self) -> str:
        ...

    def close(self) -> None:
        ...


class CameraPreview:
    """Capture preview frames independently from the pipeline camera."""

    def __init__(
        self,
        camera_index: int = 0,
        capture_factory: Callable[[int], PreviewCapture] | None = None,
    ) -> None:
        self.camera_index = camera_index
        self._capture_factory = capture_factory
        self._capture: PreviewCapture | None = None
        self._frames: queue.Queue[object] = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._status = "Stopped"

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        capture_factory = self._capture_factory
        if capture_factory is None:
            try:
                import cv2
            except ImportError as error:
                raise RuntimeError("OpenCV is required for camera preview") from error
            capture_factory = cv2.VideoCapture
        capture = capture_factory(self.camera_index)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"preview camera {self.camera_index} could not be opened")
        self._capture = capture
        self._stop_event.clear()
        self._status = "Connected"
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="visionguide-camera-preview",
            daemon=True,
        )
        self._thread.start()

    def start_preview(self) -> None:
        self.start()

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=1.0)
        self._thread = None
        capture = self._capture
        self._capture = None
        if capture is not None:
            capture.release()
        self._status = "Stopped"

    def stop_preview(self) -> None:
        self.stop()

    def close(self) -> None:
        self.stop()

    def get_status(self) -> str:
        return self._status

    def get_latest(self) -> object | None:
        latest = None
        while True:
            try:
                latest = self._frames.get_nowait()
            except queue.Empty:
                return latest

    def _capture_loop(self) -> None:
        capture = self._capture
        if capture is None:
            return
        while not self._stop_event.is_set():
            success, frame = capture.read()
            if not success or frame is None:
                LOGGER.warning("camera preview frame capture failed")
                self._status = "Disconnected"
                break
            try:
                self._frames.put_nowait(frame)
            except queue.Full:
                try:
                    self._frames.get_nowait()
                except queue.Empty:
                    pass
                self._frames.put_nowait(frame)


class _ObservedSpeechToText:
    def __init__(
        self,
        delegate: object,
        on_started: Callable[[], None],
        on_transcript: Callable[[str], None],
    ) -> None:
        self._delegate = delegate
        self._on_started = on_started
        self._on_transcript = on_transcript

    def transcribe(self, audio: AudioData) -> SpeechToTextResult:
        self._on_started()
        result = self._delegate.transcribe(audio)
        self._on_transcript(result.text)
        return result


class _ObservedTextToSpeech:
    def __init__(self, delegate: object, on_started: Callable[[], None]) -> None:
        self._delegate = delegate
        self._on_started = on_started

    def synthesize(self, text: str) -> AudioData:
        self._on_started()
        return self._delegate.synthesize(text)


class DevelopmentInterface:
    """Tkinter shell around the existing one-request pipeline."""

    def __init__(
        self,
        pipeline: VisionGuidePipeline,
        *,
        root: tk.Tk | None = None,
        preview: PreviewSource | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.root = root
        self.preview = preview or CameraPreview()
        self.state = DevelopmentInterfaceState()
        self._events: queue.Queue[Callable[[], None]] = queue.Queue()
        self._request_thread: threading.Thread | None = None
        self._closing = False
        self._preview_image: tk.PhotoImage | None = None
        self._preview_button: ttk.Button | None = None

        self.pipeline.speech_to_text = _ObservedSpeechToText(
            pipeline.speech_to_text,
            self._queue_processing,
            self._queue_transcript,
        )
        self.pipeline.text_to_speech = _ObservedTextToSpeech(
            pipeline.text_to_speech,
            self._queue_speaking,
        )

    def run(self) -> None:
        self.root = self.root or tk.Tk()
        self.root.title("VisionGuide Development / Test Interface")
        self.root.minsize(900, 600)
        self._build_widgets()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self._start_resources()
        self._poll_events()
        self._poll_preview()
        self.root.mainloop()

    def start_listening(self) -> bool:
        """Start one request in a worker, leaving Tk responsive."""
        if not self.state.begin_listening():
            return False
        self._render_state()
        self._request_thread = threading.Thread(
            target=self._process_request,
            name="visionguide-request",
            daemon=True,
        )
        self._request_thread.start()
        return True

    def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        try:
            self.preview.stop_preview()
        except Exception:
            LOGGER.exception("camera preview shutdown failed")
        try:
            self.pipeline.close()
        finally:
            try:
                self.preview.close()
            except Exception:
                LOGGER.exception("camera preview resource cleanup failed")
            if self.root is not None:
                self.root.destroy()

    def _build_widgets(self) -> None:
        assert self.root is not None
        self.root.columnconfigure(0, weight=3)
        self.root.columnconfigure(1, weight=2)
        self.root.rowconfigure(0, weight=1)

        preview_frame = ttk.LabelFrame(self.root, text="Live camera preview")
        preview_frame.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)
        preview_frame.rowconfigure(0, weight=1)
        preview_frame.columnconfigure(0, weight=1)
        self._preview_label = ttk.Label(
            preview_frame,
            text="Camera preview unavailable",
            anchor="center",
        )
        self._preview_label.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)

        panel = ttk.Frame(self.root, padding=12)
        panel.grid(row=0, column=1, sticky="nsew")
        panel.rowconfigure(4, weight=1)
        ttk.Label(panel, text="Session conversation", font=("Segoe UI", 12, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        self._conversation = tk.Text(panel, height=16, width=36, state="disabled", wrap="word")
        self._conversation.grid(row=1, column=0, sticky="nsew", pady=(8, 12))
        self._start_button = ttk.Button(
            panel, text="Start Listening", command=self.start_listening
        )
        self._start_button.grid(row=2, column=0, sticky="ew", pady=(0, 12))
        self._preview_button = ttk.Button(
            panel, text="Stop Preview", command=self.toggle_preview
        )
        self._preview_button.grid(row=3, column=0, sticky="ew", pady=(0, 12))
        self._phase_label = ttk.Label(panel, text="")
        self._phase_label.grid(row=4, column=0, sticky="nw")
        self._status_label = ttk.Label(panel, text="", justify="left")
        self._status_label.grid(row=5, column=0, sticky="w", pady=(12, 0))
        self._render_state()

    def _start_resources(self) -> None:
        try:
            self.pipeline.start()
            self.state.microphone_on = True
            self.state.speaker_on = True
        except Exception as error:
            LOGGER.exception("pipeline startup failed")
            self.state.fail_request(f"Pipeline startup failed: {error}")
        try:
            self.preview.start_preview()
            self.state.camera_on = True
        except Exception as error:
            LOGGER.exception("camera preview startup failed")
            self.state.camera_on = False
            self.state.error = f"Camera preview unavailable: {error}"
        self._update_preview_status()
        self._render_state()

    def toggle_preview(self) -> None:
        if self.state.camera_on:
            try:
                self.preview.stop_preview()
                self.state.camera_on = False
            except Exception as error:
                LOGGER.exception("camera preview stop failed")
                self.state.error = f"Camera preview stop failed: {error}"
        else:
            try:
                self.preview.start_preview()
                self.state.camera_on = True
                self.state.error = ""
            except Exception as error:
                LOGGER.exception("camera preview start failed")
                self.state.error = f"Camera preview unavailable: {error}"
        self._update_preview_status()
        self._render_state()

    def _process_request(self) -> None:
        try:
            result: PipelineResult = self.pipeline.process_once()
            self._queue_event(lambda: self._finish_request(result))
        except Exception as error:
            LOGGER.exception("UI request failed")
            self._queue_event(lambda: self._request_failed(str(error)))

    def _finish_request(self, result: PipelineResult) -> None:
        self.state.finish_request(result.response.text)
        self._append_conversation("VisionGuide", result.response.text)
        self._render_state()

    def _request_failed(self, message: str) -> None:
        self.state.fail_request(message)
        self._render_state()

    def _queue_processing(self) -> None:
        self._queue_event(self._set_processing)

    def _queue_transcript(self, transcript: str) -> None:
        self._queue_event(lambda: self._set_transcript(transcript))

    def _queue_speaking(self) -> None:
        self._queue_event(self._set_speaking)

    def _set_processing(self) -> None:
        self.state.begin_processing()
        self._render_state()

    def _set_transcript(self, transcript: str) -> None:
        self.state.transcript = transcript
        self._append_conversation("You", transcript)
        self._render_state()

    def _set_speaking(self) -> None:
        self.state.begin_speaking()
        self._render_state()

    def _queue_event(self, event: Callable[[], None]) -> None:
        self._events.put(event)

    def _poll_events(self) -> None:
        while True:
            try:
                self._events.get_nowait()()
            except queue.Empty:
                break
        if not self._closing and self.root is not None:
            self.root.after(50, self._poll_events)

    def _poll_preview(self) -> None:
        self._update_preview_status()
        frame = self.preview.get_latest()
        if frame is not None and self.root is not None:
            try:
                import cv2

                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                success, encoded = cv2.imencode(".ppm", frame)
                if success:
                    self._preview_image = tk.PhotoImage(
                        data=encoded.tobytes(), format="PPM"
                    )
                    self._preview_label.configure(image=self._preview_image, text="")
            except tk.TclError:
                LOGGER.exception("could not render camera preview frame")
        elif (
            frame is None
            and self.preview.get_status() != "Connected"
            and self._preview_image is not None
        ):
            self._preview_image = None
            if hasattr(self, "_preview_label"):
                self._preview_label.configure(
                    image="",
                    text=f"Camera preview unavailable\n{self.state.camera_status}",
                )
        if not self._closing and self.root is not None:
            self.root.after(33, self._poll_preview)

    def _update_preview_status(self) -> None:
        status = self.preview.get_status()
        self.state.camera_on = status not in {"Stopped", "Stopping"}
        if status != self.state.camera_status:
            self.state.camera_status = status
            self._render_state()

    def _append_conversation(self, speaker: str, text: str) -> None:
        if not hasattr(self, "_conversation"):
            return
        self._conversation.configure(state="normal")
        self._conversation.insert("end", f"{speaker}: {text}\n\n")
        self._conversation.see("end")
        self._conversation.configure(state="disabled")

    def _render_state(self) -> None:
        if not hasattr(self, "_phase_label"):
            return
        self._phase_label.configure(text=f"Request state: {self.state.phase.value}")
        self._status_label.configure(
            text=(
                f"Microphone: {'ON' if self.state.microphone_on else 'OFF'}\n"
                f"Camera: {'ON' if self.state.camera_on else 'OFF'}\n"
                f"Camera connection: {self.state.camera_status}\n"
                f"AI processing: {'ON' if self.state.ai_processing else 'OFF'}\n"
                f"Speaker: {'ON' if self.state.speaker_on else 'OFF'}"
                + (f"\n{self.state.error}" if self.state.error else "")
            )
        )
        self._start_button.configure(
            state="normal" if self.state.phase is InteractionPhase.READY else "disabled"
        )
        if self._preview_button is not None:
            self._preview_button.configure(
                text="Stop Preview" if self.state.camera_on else "Start Preview"
            )
