from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time
import unittest

from app.platform.esp32.mjpeg_stream import (
    HttpMjpegClient,
    MjpegStreamError,
    iter_mjpeg_frames,
    parse_mjpeg_boundary,
)


class MjpegStreamParserTest(unittest.TestCase):
    def test_reads_fragmented_content_length_parts(self):
        body = (
            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: 6\r\n\r\n"
            b"\xff\xd8ab\xff\xd9\r\n--frame\r\n"
            b"Content-Type: image/jpeg\r\nContent-Length: 6\r\n\r\n"
            b"\xff\xd8cd\xff\xd9\r\n--frame--\r\n"
        )
        chunks = [body[index : index + 7] for index in range(0, len(body), 7)]

        self.assertEqual(
            list(iter_mjpeg_frames(chunks, b"frame")),
            [b"\xff\xd8ab\xff\xd9", b"\xff\xd8cd\xff\xd9"],
        )

    def test_reads_parts_terminated_by_boundary_without_content_length(self):
        body = (
            b"--cam-boundary\r\nContent-Type: image/jpeg\r\n\r\n"
            b"\xff\xd8first\xff\xd9\r\n--cam-boundary\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            b"\xff\xd8second\xff\xd9\r\n--cam-boundary--\r\n"
        )

        self.assertEqual(
            list(iter_mjpeg_frames([body], b"cam-boundary")),
            [b"\xff\xd8first\xff\xd9", b"\xff\xd8second\xff\xd9"],
        )

    def test_ignores_empty_idle_parts_between_jpeg_frames(self):
        body = (
            b"--frame\r\nContent-Type: application/x-visionguide-idle\r\n"
            b"Content-Length: 0\r\n\r\n\r\n"
            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: 8\r\n\r\n"
            b"\xff\xd8data\xff\xd9\r\n--frame--\r\n"
        )

        self.assertEqual(
            list(iter_mjpeg_frames([body], b"frame")),
            [b"\xff\xd8data\xff\xd9"],
        )

    def test_boundary_parser_accepts_quoted_and_unquoted_values(self):
        self.assertEqual(
            parse_mjpeg_boundary("multipart/x-mixed-replace; boundary=frame"),
            b"frame",
        )
        self.assertEqual(
            parse_mjpeg_boundary(
                'multipart/x-mixed-replace; charset=utf-8; boundary="camera-frame"'
            ),
            b"camera-frame",
        )

    def test_rejects_non_multipart_response_and_missing_boundary(self):
        for content_type in (
            "image/jpeg",
            "multipart/x-mixed-replace",
            "notmultipart/x-mixed-replace; boundary=frame",
        ):
            with self.subTest(content_type=content_type):
                with self.assertRaises(MjpegStreamError):
                    parse_mjpeg_boundary(content_type)

    def test_rejects_oversized_content_length(self):
        body = (
            b"--frame\r\nContent-Length: 10\r\n\r\n"
        )

        with self.assertRaisesRegex(MjpegStreamError, "exceeds"):
            list(iter_mjpeg_frames([body], b"frame", max_frame_bytes=8))

    def test_close_interrupts_a_stalled_network_read(self):
        class PausedStreamHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                self.send_response(200)
                self.send_header(
                    "Content-Type",
                    "multipart/x-mixed-replace; boundary=frame",
                )
                self.end_headers()
                self.wfile.write(b"--frame\r\n")
                self.wfile.flush()
                self.server.request_started.set()
                self.server.release_response.wait(timeout=3)

            def log_message(self, _format, *_args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), PausedStreamHandler)
        server.daemon_threads = True
        server.request_started = threading.Event()
        server.release_response = threading.Event()
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        client = HttpMjpegClient()
        errors = []
        reader = threading.Thread(
            target=lambda: self._consume_stream(client, server, errors),
            daemon=True,
        )

        try:
            reader.start()
            self.assertTrue(server.request_started.wait(timeout=1))
            started = time.monotonic()
            client.close()
            reader.join(timeout=1)

            self.assertFalse(reader.is_alive(), "MJPEG read did not stop after close")
            self.assertEqual(errors, [])
            self.assertLess(time.monotonic() - started, 1)
        finally:
            server.release_response.set()
            server.shutdown()
            server.server_close()
            server_thread.join(timeout=1)

    def test_idle_socket_read_times_out_and_can_be_reconnected(self):
        class PausedStreamHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                self.send_response(200)
                self.send_header(
                    "Content-Type",
                    "multipart/x-mixed-replace; boundary=frame",
                )
                self.end_headers()
                self.wfile.write(b"--frame\r\n")
                self.wfile.flush()
                self.server.request_started.set()
                self.server.release_response.wait(timeout=2)

            def log_message(self, _format, *_args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), PausedStreamHandler)
        server.daemon_threads = True
        server.request_started = threading.Event()
        server.release_response = threading.Event()
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        client = HttpMjpegClient()

        try:
            host, port = server.server_address
            started = time.monotonic()
            with self.assertRaisesRegex(MjpegStreamError, "timed out"):
                list(client.iter_jpegs(f"http://{host}:{port}/stream", 0.15))
            self.assertTrue(server.request_started.is_set())
            self.assertLess(time.monotonic() - started, 1)
            client.reset()
        finally:
            server.release_response.set()
            server.shutdown()
            server.server_close()
            server_thread.join(timeout=1)

    def test_http_client_decodes_chunked_multipart_response(self):
        body = (
            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: 8\r\n\r\n"
            b"\xff\xd8data\xff\xd9\r\n--frame--\r\n"
        )

        class ChunkedStreamHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                self.send_response(200)
                self.send_header(
                    "Content-Type",
                    "multipart/x-mixed-replace; boundary=frame",
                )
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(f"{len(body):X}\r\n".encode("ascii"))
                self.wfile.write(body + b"\r\n0\r\n\r\n")
                self.wfile.flush()

            def log_message(self, _format, *_args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), ChunkedStreamHandler)
        server.daemon_threads = True
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        client = HttpMjpegClient()

        try:
            host, port = server.server_address
            frames = list(
                client.iter_jpegs(f"http://{host}:{port}/stream", timeout_seconds=1)
            )
            self.assertEqual(frames, [b"\xff\xd8data\xff\xd9"])
        finally:
            server.shutdown()
            server.server_close()
            server_thread.join(timeout=1)

    @staticmethod
    def _consume_stream(client, server, errors):
        host, port = server.server_address
        try:
            list(client.iter_jpegs(f"http://{host}:{port}/stream", 5))
        except Exception as error:
            errors.append(error)


if __name__ == "__main__":
    unittest.main()
