"""Bounded parser and HTTP client for multipart MJPEG camera streams."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
import math
import re
import select
import socket
import ssl
import threading
import time
from urllib.parse import urlsplit


class MjpegStreamError(RuntimeError):
    """Raised when an MJPEG stream cannot be read or parsed."""


def parse_mjpeg_boundary(content_type: str) -> bytes:
    media_type = content_type.partition(";")[0].strip().lower()
    if media_type != "multipart/x-mixed-replace":
        raise MjpegStreamError("camera response is not a multipart MJPEG stream")
    match = re.search(r'(?:^|;)\s*boundary=(?:"([^"]+)"|([^;\s]+))', content_type, re.I)
    if match is None:
        raise MjpegStreamError("MJPEG response is missing its boundary")
    try:
        boundary = (match.group(1) or match.group(2)).encode("ascii", errors="strict")
    except UnicodeEncodeError as error:
        raise MjpegStreamError("MJPEG boundary must be ASCII") from error
    if not boundary or len(boundary) > 200:
        raise MjpegStreamError("MJPEG boundary is invalid")
    return boundary


def iter_mjpeg_frames(
    chunks: Iterable[bytes],
    boundary: bytes,
    max_frame_bytes: int = 4 * 1024 * 1024,
) -> Iterator[bytes]:
    """Yield JPEG parts while keeping parser memory bounded by one frame."""
    if not boundary:
        raise ValueError("boundary must not be empty")
    if max_frame_bytes < 4:
        raise ValueError("max_frame_bytes must be at least 4")

    marker = b"--" + boundary
    boundary_in_body = b"\r\n" + marker
    buffer = bytearray()
    state = "boundary"
    content_length: int | None = None

    for chunk in chunks:
        if not isinstance(chunk, bytes):
            raise MjpegStreamError("MJPEG stream yielded a non-bytes chunk")
        buffer.extend(chunk)
        while True:
            if state == "boundary":
                marker_index = buffer.find(marker)
                if marker_index < 0:
                    if len(buffer) > len(marker):
                        del buffer[: len(buffer) - len(marker) + 1]
                    break
                del buffer[: marker_index + len(marker)]
                if buffer.startswith(b"--"):
                    return
                if buffer.startswith(b"\r\n"):
                    del buffer[:2]
                state = "headers"

            if state == "headers":
                header_end = buffer.find(b"\r\n\r\n")
                if header_end < 0:
                    if len(buffer) > 8192:
                        raise MjpegStreamError("MJPEG part headers exceed 8192 bytes")
                    break
                headers = bytes(buffer[:header_end]).decode("latin-1")
                del buffer[: header_end + 4]
                content_length = None
                for line in headers.split("\r\n"):
                    name, separator, value = line.partition(":")
                    if separator and name.strip().lower() == "content-length":
                        try:
                            content_length = int(value.strip())
                        except ValueError as error:
                            raise MjpegStreamError(
                                "MJPEG part has an invalid Content-Length"
                            ) from error
                        break
                if (
                    content_length is not None
                    and not 0 <= content_length <= max_frame_bytes
                ):
                    raise MjpegStreamError(
                        f"MJPEG part Content-Length exceeds {max_frame_bytes} bytes"
                    )
                state = "body"

            if state == "body":
                if content_length is not None:
                    if content_length == 0:
                        if buffer.startswith(b"\r\n"):
                            del buffer[:2]
                        state = "boundary"
                        continue
                    if len(buffer) < content_length:
                        if len(buffer) > max_frame_bytes:
                            raise MjpegStreamError(
                                "MJPEG frame exceeds configured limit"
                            )
                        break
                    frame = bytes(buffer[:content_length])
                    del buffer[:content_length]
                    if buffer.startswith(b"\r\n"):
                        del buffer[:2]
                    state = "boundary"
                    yield frame
                    continue

                marker_index = buffer.find(boundary_in_body)
                if marker_index < 0:
                    if len(buffer) > max_frame_bytes + len(boundary_in_body):
                        raise MjpegStreamError("MJPEG frame exceeds configured limit")
                    break
                frame = bytes(buffer[:marker_index])
                del buffer[: marker_index + 2]
                state = "boundary"
                yield frame

    if state == "body" and len(buffer) > max_frame_bytes:
        raise MjpegStreamError("MJPEG frame exceeds configured limit")


class HttpMjpegClient:
    """Read an MJPEG response with cancellable, bounded socket polling."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._socket: socket.socket | ssl.SSLSocket | None = None
        self._read_timeout_seconds = 5.0
        self._active = False

    def iter_jpegs(self, url: str, timeout_seconds: float) -> Iterator[bytes]:
        if (
            not isinstance(timeout_seconds, (int, float))
            or isinstance(timeout_seconds, bool)
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be positive")
        parsed_url = urlsplit(url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.hostname:
            raise MjpegStreamError("camera stream URL must be an absolute HTTP URL")
        try:
            port = parsed_url.port or (443 if parsed_url.scheme == "https" else 80)
        except ValueError as error:
            raise MjpegStreamError(f"invalid camera stream URL: {error}") from error
        with self._lock:
            if self._closed.is_set():
                return
            if self._active:
                raise MjpegStreamError("MJPEG client already has an active stream")
            self._active = True
            self._read_timeout_seconds = float(timeout_seconds)
        stream_socket: socket.socket | ssl.SSLSocket | None = None
        try:
            stream_socket = socket.create_connection(
                (parsed_url.hostname, port),
                timeout=timeout_seconds,
            )
            self._set_socket(stream_socket)
            if self._closed.is_set():
                return
            if parsed_url.scheme == "https":
                stream_socket = ssl.create_default_context().wrap_socket(
                    stream_socket,
                    server_hostname=parsed_url.hostname,
                )
                self._set_socket(stream_socket)
            stream_socket.settimeout(timeout_seconds)
            target = parsed_url.path or "/"
            if parsed_url.query:
                target += f"?{parsed_url.query}"
            default_port = 443 if parsed_url.scheme == "https" else 80
            host_header = parsed_url.hostname
            if ":" in host_header:
                host_header = f"[{host_header}]"
            if port is not None and port != default_port:
                host_header = f"{host_header}:{port}"
            request = (
                f"GET {target} HTTP/1.1\r\n"
                f"Host: {host_header}\r\n"
                "Accept: multipart/x-mixed-replace\r\n"
                "Connection: keep-alive\r\n\r\n"
            ).encode("ascii")
            stream_socket.sendall(request)
            stream_socket.settimeout(0.1)
            buffer = bytearray()
            status_line = self._read_line(stream_socket, buffer, 8192)
            if status_line is None:
                return
            status_parts = status_line.decode("latin-1").split(" ", 2)
            if len(status_parts) < 2 or not status_parts[1].isdigit():
                raise MjpegStreamError("camera returned an invalid HTTP status line")
            status = int(status_parts[1])
            reason = status_parts[2] if len(status_parts) > 2 else ""
            headers: dict[str, str] = {}
            header_bytes = len(status_line) + 2
            while True:
                line = self._read_line(stream_socket, buffer, 8192)
                if line is None:
                    return
                header_bytes += len(line) + 2
                if header_bytes > 8192:
                    raise MjpegStreamError("camera HTTP headers exceed 8192 bytes")
                if not line:
                    break
                name, separator, value = line.decode("latin-1").partition(":")
                if separator:
                    key = name.strip().lower()
                    headers[key] = (
                        f"{headers[key]}, {value.strip()}"
                        if key in headers
                        else value.strip()
                    )

            if not 200 <= status < 300:
                message = f"camera stream returned HTTP status {status}"
                if reason:
                    message += f" {reason}"
                raise MjpegStreamError(message)
            boundary = parse_mjpeg_boundary(headers.get("content-type", ""))
            transfer_encoding = headers.get("transfer-encoding", "").lower()
            content_length = headers.get("content-length")
            if "chunked" in transfer_encoding:
                chunks = self._read_chunked_body(stream_socket, buffer)
            elif content_length is not None:
                try:
                    chunks = self._read_fixed_body(
                        stream_socket, buffer, int(content_length)
                    )
                except ValueError as error:
                    raise MjpegStreamError(
                        "camera returned an invalid HTTP Content-Length"
                    ) from error
            else:
                chunks = self._read_close_delimited_body(stream_socket, buffer)
            yield from iter_mjpeg_frames(chunks, boundary)
        except MjpegStreamError:
            if not self._closed.is_set():
                raise
        except (TimeoutError, socket.timeout, OSError, ssl.SSLError) as error:
            if not self._closed.is_set():
                raise MjpegStreamError(
                    f"camera MJPEG request failed: {error}"
                ) from error
        finally:
            self._clear_socket(stream_socket)
            with self._lock:
                self._active = False

    def _read_more(
        self, stream_socket: socket.socket | ssl.SSLSocket, buffer: bytearray
    ) -> bool:
        deadline = time.monotonic() + self._read_timeout_seconds
        while not self._closed.is_set():
            try:
                if isinstance(stream_socket, ssl.SSLSocket) and stream_socket.pending():
                    readable = True
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise socket.timeout("camera stream read timed out")
                    readable = bool(
                        select.select(
                            [stream_socket],
                            [],
                            [],
                            min(0.1, remaining),
                        )[0]
                    )
                if not readable:
                    continue
                chunk = stream_socket.recv(4096)
            except socket.timeout:
                if time.monotonic() >= deadline:
                    raise
                continue
            except ssl.SSLWantReadError:
                continue
            except ssl.SSLWantWriteError:
                select.select([], [stream_socket], [], 0.1)
                continue
            except (OSError, ValueError):
                if self._closed.is_set():
                    return False
                raise
            if not chunk:
                return False
            buffer.extend(chunk)
            return True
        return False

    def _read_line(
        self,
        stream_socket: socket.socket | ssl.SSLSocket,
        buffer: bytearray,
        max_bytes: int,
    ) -> bytes | None:
        while not self._closed.is_set():
            marker = buffer.find(b"\r\n")
            if marker >= 0:
                line = bytes(buffer[:marker])
                del buffer[: marker + 2]
                return line
            if len(buffer) > max_bytes:
                raise MjpegStreamError("camera HTTP line exceeds its configured limit")
            if not self._read_more(stream_socket, buffer):
                if self._closed.is_set():
                    return None
                raise MjpegStreamError("camera stream ended during HTTP headers")
        return None

    def _read_chunked_body(
        self,
        stream_socket: socket.socket | ssl.SSLSocket,
        buffer: bytearray,
    ) -> Iterator[bytes]:
        while not self._closed.is_set():
            size_line = self._read_line(stream_socket, buffer, 8192)
            if size_line is None:
                return
            try:
                size = int(size_line.partition(b";")[0], 16)
            except ValueError as error:
                raise MjpegStreamError(
                    "camera returned an invalid HTTP chunk"
                ) from error
            if size == 0:
                while True:
                    trailer = self._read_line(stream_socket, buffer, 8192)
                    if trailer is None or not trailer:
                        return
            remaining = size
            while remaining and not self._closed.is_set():
                if not buffer and not self._read_more(stream_socket, buffer):
                    if self._closed.is_set():
                        return
                    raise MjpegStreamError("camera stream ended inside an HTTP chunk")
                count = min(remaining, 4096, len(buffer))
                chunk = bytes(buffer[:count])
                del buffer[:count]
                remaining -= count
                yield chunk
            while len(buffer) < 2 and not self._closed.is_set():
                if not self._read_more(stream_socket, buffer):
                    if self._closed.is_set():
                        return
                    raise MjpegStreamError("camera stream ended after an HTTP chunk")
            if self._closed.is_set():
                return
            if buffer[:2] != b"\r\n":
                raise MjpegStreamError("camera returned a malformed HTTP chunk")
            del buffer[:2]

    def _read_fixed_body(
        self,
        stream_socket: socket.socket | ssl.SSLSocket,
        buffer: bytearray,
        content_length: int,
    ) -> Iterator[bytes]:
        if content_length < 0:
            raise MjpegStreamError("camera returned an invalid HTTP Content-Length")
        remaining = content_length
        while remaining and not self._closed.is_set():
            if not buffer and not self._read_more(stream_socket, buffer):
                if self._closed.is_set():
                    return
                raise MjpegStreamError("camera stream ended before Content-Length")
            count = min(remaining, 4096, len(buffer))
            chunk = bytes(buffer[:count])
            del buffer[:count]
            remaining -= count
            yield chunk

    def _read_close_delimited_body(
        self,
        stream_socket: socket.socket | ssl.SSLSocket,
        buffer: bytearray,
    ) -> Iterator[bytes]:
        while not self._closed.is_set():
            if buffer:
                chunk = bytes(buffer)
                buffer.clear()
                yield chunk
            elif not self._read_more(stream_socket, buffer):
                return

    def _set_socket(self, stream_socket: socket.socket | ssl.SSLSocket) -> None:
        with self._lock:
            self._socket = stream_socket

    def _clear_socket(
        self, stream_socket: socket.socket | ssl.SSLSocket | None
    ) -> None:
        if stream_socket is None:
            return
        with self._lock:
            if self._socket is stream_socket:
                self._socket = None
        stream_socket.close()

    def close(self) -> None:
        self._closed.set()
        with self._lock:
            stream_socket = self._socket
        if stream_socket is None:
            return
        try:
            stream_socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        stream_socket.close()

    def reset(self) -> None:
        """Allow a new stream after the previous worker has stopped."""
        with self._lock:
            if self._active or self._socket is not None:
                raise RuntimeError("cannot reset an active MJPEG connection")
            self._closed.clear()
