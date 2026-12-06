"""Stores and serves the latest camera frames without image processing."""

from collections import deque

from app.models import Frame
from app.platform.interfaces.camera import Camera


class FrameManager:
    """Coordinate camera capture and retain bounded recent-frame history."""

    def __init__(self, camera: Camera, max_history: int = 1) -> None:
        if not isinstance(max_history, int) or isinstance(max_history, bool):
            raise TypeError("max_history must be an integer")
        if max_history < 1:
            raise ValueError("max_history must be at least 1")

        self._camera = camera
        self._max_history = max_history
        self._latest_frame: Frame | None = None
        self._recent_frames: deque[Frame] = deque(maxlen=max_history)

    @property
    def camera(self) -> Camera:
        """Return the configured camera for integrations that share its service."""
        return self._camera

    def capture_frame(self) -> Frame:
        """Capture and store a frame from the injected camera."""
        frame = self._camera.capture_frame()
        self._latest_frame = frame
        self._recent_frames.append(frame)
        return frame

    def start(self) -> None:
        """Start the injected camera when frame acquisition is needed."""
        self._camera.start()

    def stop(self) -> None:
        """Stop the injected camera and release platform resources."""
        self._camera.stop()

    def get_latest_frame(self) -> Frame | None:
        """Return the most recently captured frame, if any."""
        return self._latest_frame

    def get_recent_frames(self) -> tuple[Frame, ...]:
        """Return the bounded recent-frame history from oldest to newest, with the newest frame last."""
        return tuple(self._recent_frames)
