# VisionGuide ESP32-S3 OV3660 Camera

This directory contains the separate VisionGuide camera firmware. It is not
the earlier Arduino CameraWebServer project.

## Status

- Endpoints: `GET /capture`, `GET /stream`
- mDNS: `_visionguide-camera._tcp.local.` (`visionguide-cam.local`)
- Stream clients: limited to one
- Stability baseline: QVGA JPEG, quality 15, two PSRAM frame buffers,
  `CAMERA_GRAB_LATEST`, 20 MHz XCLK
- Board pinout: provisional and unverified
- Hardware flashing: prohibited until physical board mapping is verified

## Configuration

1. Copy `VisionGuideConfig.h.example` into the Arduino sketch folder as
   `VisionGuideConfig.h`.
2. Replace the placeholder Wi-Fi values.
3. Do not commit `VisionGuideConfig.h`.
4. Open `hardware/esp32_s3_ov3660/VisionGuideCamera/` as the Arduino IDE sketch.
   The root `VisionGuideCamera.ino` is the repository mirror; keep it byte-for-
   byte synchronized with the sketch and the local `D:\ArduinoProjects` copy.
5. Select **ESP32S3 Dev Module** only as a starting Arduino board profile.
6. Install the ESP32 Arduino core 4.0.0 and compatible **ESPAsyncWebServer**
   and **AsyncTCP** libraries. This source has not been compiled against those
   versions in the current environment.
7. Verify the physical board pins in `board_notes.md` before uploading.

The local ESPAsyncWebServer 3.12.1 `WebResponses.cpp` has a small retry-credit
fix: `_in_flight_credit` is decremented only when response payload bytes were
sent. Keep this change if replacing the library; otherwise repeated
`RESPONSE_TRY_AGAIN` callbacks can exhaust the response's in-flight credits.
The untouched source is preserved as a timestamped `.bak` beside that file.

## Endpoint contract

```text
GET /capture
Content-Type: image/jpeg
Status: 200
Body: one complete JPEG image
```

```text
GET /stream
Content-Type: multipart/x-mixed-replace; boundary=frame
Body: repeated JPEG parts with Content-Length headers
```

The FreeRTOS camera worker publishes a JPEG snapshot of at most 512 KiB to
PSRAM. After a successful capture it immediately requests the next driver
frame; it waits 50 ms only after a failed frame acquisition. Both routes read
that shared snapshot; `/capture` does not wait for or compete with camera
acquisition and is limited to two concurrent responses.
`/stream` sends each new frame once and waits non-blockingly when no fresh frame
is available; it emits only JPEG parts, rejects stale frames, and accepts one
MJPEG client. ESPAsyncWebServer supplies HTTP/1.1 chunked transfer framing,
while each multipart part carries its own exact JPEG `Content-Length`.
Disconnect cleanup releases the active request guard. The Python parser remains
tolerant of empty parts and uses DNS-SD discovery when enabled, falling back to
`VISIONGUIDE_ESP32_CAMERA_URL` when discovery is unavailable.

Camera diagnostics print every 10 seconds with interval rates for acquired
frame buffers, published frames, and complete parts prepared by the stream
callback. They also report skipped published sequence numbers, acquisition
failures, rejected/allocation-failed frames, callback-completion frame age,
latest-frame age and size, capture-call duration, free/largest PSRAM block,
stream-client connects/disconnects, retries, and stream state. `parts_ready`
and its FPS are callback-level metrics, not TCP transmission or acknowledgement
counts. `part_ready_age` is measured when the full part has been supplied by
the callback, not when it reaches the browser. `skipped` counts published
sequence numbers skipped by the stream consumer; camera-driver drops before
publication are not exposed by this counter. Per-client disconnect logs include
the session's parts-ready count, skipped sequences, retry count, and callback
age statistics. The camera driver reports DMA/frame-buffer overflow separately.

The firmware uses the same provisional pin mapping as before. Do not flash it
until the physical board and camera pinout are verified.
