# ESP32-S3 / OV3660 Board Notes

The exact physical board model, board revision, and OV3660 pinout are unknown.

The firmware currently uses an Arduino IDE board profile of **ESP32S3 Dev Module**
and pin assignments taken from the previously used `ESP32S3_EYE` testing
configuration. Those assignments are **provisional and unverified** for this
physical board. Do not flash or connect the camera until the physical schematic
and camera connector are identified.

The Stage 5 networking changes do not alter any camera pin assignments.

Provisional camera assignments in `VisionGuideCamera.ino`:

| Signal | GPIO |
|---|---:|
| XCLK | 15 |
| SIOD/SDA | 4 |
| SIOC/SCL | 5 |
| D9 | 16 |
| D8 | 17 |
| D7 | 18 |
| D6 | 12 |
| D5 | 10 |
| D4 | 8 |
| D3 | 9 |
| D2 | 11 |
| VSYNC | 6 |
| HREF | 7 |
| PCLK | 13 |
| PWDN | -1 |
| RESET | -1 |

Before flashing, verify:

1. Board manufacturer and exact product name/revision.
2. Camera sensor label and whether the connector actually uses OV3660.
3. XCLK, SCCB, VSYNC, HREF, PCLK, and D0-D7 GPIO assignments.
4. PWDN and RESET polarity or whether they must be connected.
5. PSRAM type, size, and availability.
