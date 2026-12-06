"""Shared ESP32 camera service for preview and fresh AI captures."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import datetime, timezone
import logging
import socket
import threading
import time
from typing import Protocol
from urllib import error as urlerror

import cv2
import numpy as np

from app.models import Frame

from .camera import (
    Esp32Camera,
    Esp32CameraError,
    Esp32CameraCaptureError,
    Esp32CameraConnectionError,
    HttpClient,
)
from .discovery import CameraDiscoveryError, discover_camera_url
from .mjpeg_stream import HttpMjpegClient, MjpegStreamError

LOGGER = logging.getLogger("visionguide.platform.esp32.camera_service")
MAX_STREAM_FRAME_AGE_SECONDS = 2.0
STOP_JOIN_SECONDS = 0.5


class MjpegClient(Protocol):
    def iter_jpegs(self, url: str, timeout_seconds: float) -> Iterator[bytes]:
        ...

    def close(self) -> None:
        ...


class Esp32CameraService(Esp32Camera):
    """Reuse one MJPEG connection for Tk preview and fresh pipeline frames."""

    def __init__(
        self,
        base_url: str,
        timeout_seconds: float = 5.0,
        *,
        discovery_enabled: bool = True,
        discovery_timeout_seconds: float = 2.0,
        http_client: HttpClient | None = None,
        stream_client: MjpegClient | None = None,
        discover: Callable[[float], str | None] = discover_camera_url,
        reconnect_initial_seconds: float = 1.0,
        reconnect_max_seconds: float = 8.0,
    ) -> None:
        super().__init__(base_url, timeout_seconds, http_client)
        if discovery_timeout_seconds <= 0:
            raise ValueError("discovery_timeout_seconds must be positive")
        if reconnect_initial_seconds <= 0 or reconnect_max_seconds < reconnect_initial_seconds:
            raise ValueError("reconnect delays must be positive and ordered")

        self.discovery_enabled = discovery_enabled
        self.discovery_timeout_seconds = discovery_timeout_seconds
        self._stream_client = stream_client or HttpMjpegClient()
        self._discover = discover
        self._reconnect_initial_seconds = reconnect_initial_seconds
        self._reconnect_max_seconds = reconnect_max_seconds
        self._condition = threading.Condition()
        self._stop_event = threading.Event()
        self._stream_thread: threading.Thread | None = None
        self._stream_sequence = 0
        self._latest_stream_frame: Frame | None = None
        self._stream_status = "Stopped"
        self._stream_error: Exception | None = None
        self._resolved_base_url = self.base_url
        self._discovery_lock = threading.Lock()
        self._discovery_attempted = False

    @property
    def stream_status(self) -> str:
        with self._condition:
            return self._stream_status

    def start_preview(self) -> None:
        """Start the shared stream worker; repeated starts are harmless."""
        with self._condition:
            if self._stream_thread is not None and self._stream_thread.is_alive():
                if self._stop_event.is_set():
                    raise RuntimeError("ESP32 MJPEG worker is still stopping")
                return
            reset_client = getattr(self._stream_client, "reset", None)
            if callable(reset_client):
                reset_client()
            self.start()
            self._stop_event.clear()
            self._latest_stream_frame = None
            self._stream_error = None
            self._stream_status = "Discovering camera" if self.discovery_enabled else "Connecting"
            self._stream_thread = threading.Thread(
                target=self._stream_loop,
                name="visionguide-esp32-stream",
                daemon=True,
            )
            self._stream_thread.start()

    def stop_preview(self) -> None:
        """Stop the MJPEG connection without disabling one-shot capture."""
        self._stop_event.set()
        thread = self._stream_thread
        if thread is not None and thread.is_alive():
            self._set_status("Stopping", None)
        self._stream_client.close()
        if thread is not None:
            thread.join(timeout=STOP_JOIN_SECONDS)
        if thread is not None and thread.is_alive():
            LOGGER.warning("ESP32 MJPEG worker is still stopping")
            return
        with self._condition:
            if self._stream_thread is thread:
                self._stream_thread = None
            self._stream_status = "Stopped"
            self._condition.notify_all()

    def capture_frame(self) -> Frame:
        """Return a frame newer than this call from the stream, or /capture."""
        fallback_to_capture = False
        with self._condition:
            thread = self._stream_thread
            if thread is None or not thread.is_alive() or self._stop_event.is_set():
                fallback_to_capture = True
            else:
                starting_sequence = self._stream_sequence
                deadline = time.monotonic() + self.timeout_seconds
                while self._stream_sequence <= starting_sequence:
                    if self._stream_thread is None or self._stop_event.is_set():
                        fallback_to_capture = True
                        break
                    if self._stream_error is not None:
                        fallback_to_capture = True
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        fallback_to_capture = True
                        break
                    self._condition.wait(remaining)
                if not fallback_to_capture:
                    frame = self._latest_stream_frame
                    if frame is not None and self._is_frame_fresh(frame):
                        return frame
                    fallback_to_capture = True
        if fallback_to_capture:
            self._resolve_camera_url()
            try:
                return self._capture_from_base_url(self._resolved_base_url)
            except Esp32CameraError as error:
                self._set_status("Capture failed", error)
                raise
        raise Esp32CameraConnectionError("ESP32 camera stream stopped unexpectedly")

    def get_latest(self) -> object | None:
        """Return the newest decoded image for the UI, if available."""
        frame = self.get_latest_frame()
        return None if frame is None else frame.metadata["image"]

    def get_latest_frame(self) -> Frame | None:
        """Return the newest decoded stream frame without retaining history."""
        with self._condition:
            frame = self._latest_stream_frame
            return frame if frame is not None and self._is_frame_fresh(frame) else None

    def get_status(self) -> str:
        with self._condition:
            status = self._stream_status
            error = self._stream_error
            frame = self._latest_stream_frame
            if (
                status == "Connected"
                and frame is not None
                and not self._is_frame_fresh(frame)
            ):
                return "Stale frame"
            if error is not None and status not in {"Connected", "Stopped"}:
                return f"{status}: {error}"
            return status

    def stop(self) -> None:
        try:
            self.stop_preview()
        finally:
            super().stop()

    def close(self) -> None:
        self.stop()

    def _stream_loop(self) -> None:
        if self.discovery_enabled:
            self._resolve_camera_url()

        retry_delay = self._reconnect_initial_seconds
        while not self._stop_event.is_set():
            stream_url = f"{self._resolved_base_url}/stream"
            self._set_status("Connecting", None)
            try:
                received_frame = False
                for jpeg_bytes in self._stream_client.iter_jpegs(
                    stream_url, self.timeout_seconds
                ):
                    if self._stop_event.is_set():
                        return
                    frame = self._decode_stream_frame(jpeg_bytes, stream_url)
                    with self._condition:
                        was_connected = self._stream_status == "Connected"
                        self._stream_sequence += 1
                        self._latest_stream_frame = frame
                        self._stream_status = "Connected"
                        self._stream_error = None
                        self._condition.notify_all()
                    if not was_connected:
                        LOGGER.info("ESP32 MJPEG stream connected")
                    received_frame = True
                    retry_delay = self._reconnect_initial_seconds
                if not self._stop_event.is_set():
                    raise MjpegStreamError(
                        "ESP32 MJPEG connection ended"
                        if received_frame
                        else "ESP32 MJPEG stream returned no frames"
                    )
            except (MjpegStreamError, Esp32CameraCaptureError, TimeoutError,
                    socket.timeout, urlerror.URLError, OSError) as error:
                if self._stop_event.is_set():
                    break
                LOGGER.warning("ESP32 stream disconnected: %s", error)
                self._set_status("Reconnecting", error)
            except Exception as error:
                if self._stop_event.is_set():
                    break
                LOGGER.exception("unexpected ESP32 stream failure")
                self._set_status("Reconnecting", error)
            self._stop_event.wait(retry_delay)
            retry_delay = min(retry_delay * 2, self._reconnect_max_seconds)

        self._set_status("Stopped", None)

    def _decode_stream_frame(self, jpeg_bytes: bytes, stream_url: str) -> Frame:
        if (
            not isinstance(jpeg_bytes, bytes)
            or not jpeg_bytes.startswith(b"\xff\xd8")
            or not jpeg_bytes.endswith(b"\xff\xd9")
        ):
            raise Esp32CameraCaptureError("ESP32 stream returned invalid JPEG data")
        image = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise Esp32CameraCaptureError("ESP32 stream JPEG could not be decoded")
        with self._condition:
            frame_number = self._stream_sequence + 1
        return Frame(
            frame_id=f"esp32-stream-{frame_number}",
            timestamp=datetime.now(timezone.utc),
            metadata={
                "image": image,
                "jpeg": jpeg_bytes,
                "camera_source": "esp32",
                "capture_url": f"{self._resolved_base_url}/capture",
                "stream_url": stream_url,
            },
        )

    def _resolve_camera_url(self) -> str:
        if not self.discovery_enabled:
            return self._resolved_base_url
        with self._discovery_lock:
            if self._discovery_attempted:
                return self._resolved_base_url
            try:
                discovered_url = self._discover(self.discovery_timeout_seconds)
            except CameraDiscoveryError as error:
                LOGGER.warning(
                    "ESP32 mDNS discovery failed; using configured URL: %s",
                    error,
                )
                self._set_status(
                    "Discovery unavailable; using configured URL",
                    error,
                )
            except Exception as error:
                LOGGER.exception("ESP32 mDNS discovery failed; using configured URL")
                self._set_status(
                    "Discovery unavailable; using configured URL",
                    error,
                )
            else:
                if discovered_url:
                    self._resolved_base_url = discovered_url.rstrip("/")
                    LOGGER.info(
                        "discovered ESP32 camera at %s",
                        self._resolved_base_url,
                    )
                else:
                    LOGGER.info(
                        "no ESP32 camera found by mDNS; using configured URL"
                    )
            self._discovery_attempted = True
            return self._resolved_base_url

    @staticmethod
    def _is_frame_fresh(frame: Frame) -> bool:
        if frame.timestamp is None or frame.timestamp.tzinfo is None:
            return False
        age_seconds = (
            datetime.now(timezone.utc) - frame.timestamp
        ).total_seconds()
        return 0 <= age_seconds <= MAX_STREAM_FRAME_AGE_SECONDS

    def _set_status(self, status: str, error: Exception | None) -> None:
        with self._condition:
            self._stream_status = status
            self._stream_error = error
            self._condition.notify_all()
