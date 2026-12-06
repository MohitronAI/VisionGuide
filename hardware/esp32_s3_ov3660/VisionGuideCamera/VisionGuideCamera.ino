
/*
 * VisionGuide ESP32-S3 + OV3660
 * Stage 5: Wi-Fi Camera Service
 *
 * GET /capture : Latest JPEG image
 * GET /stream  : Live MJPEG stream
 *
 * Hostname: visionguide-cam.local
 *
 * Requires:
 * ESP Async WebServer by ESP32Async
 * Async TCP by ESP32Async
 *
 * GPIO mapping: ESP32S3_EYE candidate mapping.
 * Previously worked in testing, but physical
 * board model remains unverified.
 */

#include <Arduino.h>
#include <WiFi.h>
#include <ESPAsyncWebServer.h>
#include <AsyncTCP.h>
#include <ESPmDNS.h>
#include "esp_camera.h"
#include "VisionGuideConfig.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <esp_heap_caps.h>

#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/semphr.h>

// ---------- Camera pins ----------

#define CAM_PIN_PWDN   -1
#define CAM_PIN_RESET  -1
#define CAM_PIN_XCLK   15
#define CAM_PIN_SIOD   4
#define CAM_PIN_SIOC   5

#define CAM_PIN_Y9     16
#define CAM_PIN_Y8     17
#define CAM_PIN_Y7     18
#define CAM_PIN_Y6     12
#define CAM_PIN_Y5     10
#define CAM_PIN_Y4     8
#define CAM_PIN_Y3     9
#define CAM_PIN_Y2     11

#define CAM_PIN_VSYNC  6
#define CAM_PIN_HREF   7
#define CAM_PIN_PCLK   13

// ---------- Settings ----------

static constexpr uint32_t CAMERA_FAILURE_BACKOFF_MS = 50;
static constexpr uint32_t MAX_FRAME_AGE_MS = 1000;
static constexpr uint32_t DIAGNOSTIC_INTERVAL_MS = 10000;
static constexpr size_t MAX_JPEG_BYTES = 512 * 1024;
static constexpr size_t STREAM_HEADER_CAPACITY = 96;
static constexpr uint32_t MAX_CAPTURE_RESPONSES = 2;
static constexpr uint32_t WIFI_TIMEOUT_MS = 30000;
static constexpr framesize_t CAMERA_FRAME_SIZE = FRAMESIZE_QVGA;
static constexpr int CAMERA_JPEG_QUALITY = 15;
static constexpr size_t CAMERA_FRAME_BUFFER_COUNT = 2;

AsyncWebServer server(80);

struct JpegBuffer {
  uint8_t* data = nullptr;
  size_t size = 0;

  ~JpegBuffer() {
    if (data != nullptr) {
      heap_caps_free(data);
    }
  }
};

using SharedJpeg = std::shared_ptr<const JpegBuffer>;

struct FrameSnapshot {
  SharedJpeg jpeg;
  uint32_t sequence = 0;
  uint32_t capturedAtMs = 0;
};

SemaphoreHandle_t frameMutex = nullptr;
SharedJpeg latestFrame;

std::atomic<bool> cameraReady(false);
std::atomic<bool> streamInUse(false);
std::atomic<uint32_t> activeCaptureResponses(0);

uint32_t frameSequence = 0;
uint32_t latestFrameCapturedAtMs = 0;

std::atomic<uint32_t> cameraFramesAcquired(0);
std::atomic<uint32_t> cameraFramesQueued(0);
std::atomic<uint32_t> cameraCaptureFailures(0);
std::atomic<uint32_t> cameraRejectedFrames(0);
std::atomic<uint32_t> cameraAllocationFailures(0);
std::atomic<uint32_t> cameraLastJpegBytes(0);
std::atomic<uint32_t> cameraLastCaptureMs(0);
std::atomic<uint32_t> streamPartsEmitted(0);
std::atomic<uint32_t> streamNoFrameRetries(0);
std::atomic<uint32_t> streamFramesSkipped(0);
std::atomic<uint32_t> streamLastPartAgeMs(0);
std::atomic<uint32_t> streamClientsConnected(0);
std::atomic<uint32_t> streamClientsDisconnected(0);
std::atomic<bool> streamHasEmittedPart(false);

struct CaptureResponseSession {
  SharedJpeg jpeg;

  ~CaptureResponseSession() {
    activeCaptureResponses.fetch_sub(1);
  }
};

bool reserveCaptureResponse() {
  uint32_t active = activeCaptureResponses.load();
  while (active < MAX_CAPTURE_RESPONSES) {
    if (activeCaptureResponses.compare_exchange_weak(
          active, active + 1)) {
      return true;
    }
  }
  return false;
}

// ---------- Shared frame access ----------

FrameSnapshot getLatestFrame(uint32_t lockWaitMs = 20) {
  FrameSnapshot result;

  if (frameMutex == nullptr) {
    return result;
  }

  if (xSemaphoreTake(frameMutex, pdMS_TO_TICKS(lockWaitMs))
      == pdTRUE) {
    result.jpeg = latestFrame;
    result.sequence = frameSequence;
    result.capturedAtMs = latestFrameCapturedAtMs;
    xSemaphoreGive(frameMutex);
  }

  return result;
}

bool isFrameFresh(const FrameSnapshot& frame) {
  return frame.jpeg != nullptr &&
         frame.sequence > 0 &&
         millis() - frame.capturedAtMs <= MAX_FRAME_AGE_MS;
}

bool publishFrame(SharedJpeg frame) {
  if (frameMutex == nullptr || !frame) {
    return false;
  }

  if (xSemaphoreTake(frameMutex, pdMS_TO_TICKS(20))
      == pdTRUE) {
    latestFrame = frame;
    frameSequence++;
    latestFrameCapturedAtMs = millis();
    xSemaphoreGive(frameMutex);
    return true;
  }

  return false;
}

// ---------- Camera initialization ----------

bool initializeCamera() {
  camera_config_t config = {};

  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;

  config.pin_d0 = CAM_PIN_Y2;
  config.pin_d1 = CAM_PIN_Y3;
  config.pin_d2 = CAM_PIN_Y4;
  config.pin_d3 = CAM_PIN_Y5;
  config.pin_d4 = CAM_PIN_Y6;
  config.pin_d5 = CAM_PIN_Y7;
  config.pin_d6 = CAM_PIN_Y8;
  config.pin_d7 = CAM_PIN_Y9;

  config.pin_xclk = CAM_PIN_XCLK;
  config.pin_pclk = CAM_PIN_PCLK;
  config.pin_vsync = CAM_PIN_VSYNC;
  config.pin_href = CAM_PIN_HREF;

  config.pin_sccb_sda = CAM_PIN_SIOD;
  config.pin_sccb_scl = CAM_PIN_SIOC;

  config.pin_pwdn = CAM_PIN_PWDN;
  config.pin_reset = CAM_PIN_RESET;

  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;

  config.frame_size = CAMERA_FRAME_SIZE;
  config.jpeg_quality = CAMERA_JPEG_QUALITY;

  config.fb_count = CAMERA_FRAME_BUFFER_COUNT;
  config.grab_mode = CAMERA_GRAB_LATEST;

  if (!psramFound()) {
    Serial.println("ERROR: PSRAM unavailable");
    return false;
  }

  config.fb_location = CAMERA_FB_IN_PSRAM;

  Serial.printf(
    "Camera baseline: QVGA JPEG quality=%d, fb_count=%u, grab=latest, XCLK=%u Hz\n",
    CAMERA_JPEG_QUALITY,
    static_cast<unsigned int>(CAMERA_FRAME_BUFFER_COUNT),
    static_cast<unsigned int>(config.xclk_freq_hz)
  );

  esp_err_t err = esp_camera_init(&config);

  if (err != ESP_OK) {
    Serial.printf(
      "Camera initialization failed: 0x%x\n",
      err
    );
    return false;
  }

  sensor_t* sensor = esp_camera_sensor_get();

  if (sensor != nullptr) {
    sensor->set_framesize(sensor, CAMERA_FRAME_SIZE);
    sensor->set_quality(sensor, CAMERA_JPEG_QUALITY);
    sensor->set_brightness(sensor, 0);
    sensor->set_contrast(sensor, 0);
    sensor->set_saturation(sensor, 0);
  }

  Serial.println("Camera initialized successfully");
  return true;
}

// ---------- Dedicated camera worker ----------

void cameraWorker(void* parameter) {
  while (true) {
    uint32_t captureStartedAtMs = millis();
    camera_fb_t* fb = esp_camera_fb_get();
    cameraLastCaptureMs.store(millis() - captureStartedAtMs);

    if (fb != nullptr) {
      cameraFramesAcquired.fetch_add(1);
      cameraLastJpegBytes.store(static_cast<uint32_t>(fb->len));

      if (fb->format == PIXFORMAT_JPEG &&
          fb->len > 0 &&
          fb->len <= MAX_JPEG_BYTES) {

        std::shared_ptr<JpegBuffer> jpeg =
          std::make_shared<JpegBuffer>();
        jpeg->data = static_cast<uint8_t*>(
          heap_caps_malloc(
            fb->len,
            MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT
          )
        );

        if (jpeg->data != nullptr) {
          memcpy(jpeg->data, fb->buf, fb->len);
          jpeg->size = fb->len;
          SharedJpeg published = jpeg;

          esp_camera_fb_return(fb);
          fb = nullptr;

          if (publishFrame(published)) {
            cameraFramesQueued.fetch_add(1);
          } else {
            cameraRejectedFrames.fetch_add(1);
          }
        } else {
          cameraRejectedFrames.fetch_add(1);
          cameraAllocationFailures.fetch_add(1);
        }
      } else {
        cameraRejectedFrames.fetch_add(1);
      }

      if (fb != nullptr) {
        esp_camera_fb_return(fb);
      }
    } else {
      cameraCaptureFailures.fetch_add(1);
      vTaskDelay(
        pdMS_TO_TICKS(CAMERA_FAILURE_BACKOFF_MS)
      );
    }
  }
}

// ---------- /capture endpoint ----------

void registerCaptureRoute() {
  server.on(
    "/capture",
    HTTP_GET,
    [](AsyncWebServerRequest* request) {

      if (!cameraReady.load()) {
        request->send(
          503,
          "text/plain",
          "Camera unavailable"
        );
        return;
      }

      FrameSnapshot snapshot = getLatestFrame();

      if (!isFrameFresh(snapshot)) {
        request->send(
          503,
          "text/plain",
          snapshot.sequence == 0 ? "No frame available" : "Frame is stale"
        );
        return;
      }

      if (!reserveCaptureResponse()) {
        request->send(
          503,
          "text/plain",
          "Capture capacity reached"
        );
        return;
      }

      auto session = std::make_shared<CaptureResponseSession>();
      session->jpeg = snapshot.jpeg;
      AsyncWebServerResponse* response =
        request->beginChunkedResponse(
          "image/jpeg",
          [session](
            uint8_t* buffer,
            size_t maxLen,
            size_t index
          ) -> size_t {
            if (index >= session->jpeg->size) {
              return 0;
            }

            size_t amount = min(
              session->jpeg->size - index,
              maxLen
            );
            memcpy(
              buffer,
              session->jpeg->data + index,
              amount
            );
            return amount;
          }
        );

      if (response == nullptr) {
        request->send(
          500,
          "text/plain",
          "Response allocation failed"
        );
        return;
      }

      response->addHeader(
        "Cache-Control",
        "no-store"
      );

      request->send(response);
    }
  );
}

// ---------- MJPEG stream session ----------

struct StreamSession {
  SharedJpeg jpeg;
  char header[STREAM_HEADER_CAPACITY] = {};
  size_t headerLength = 0;
  size_t headerOffset = 0;
  size_t jpegOffset = 0;
  size_t trailerOffset = 0;
  bool frameActive = false;
  uint32_t lastSequence = 0;
  uint32_t frameCapturedAtMs = 0;
  uint32_t startedAtMs = 0;
  uint32_t partsEmitted = 0;
  uint32_t framesSkipped = 0;
  uint32_t noFrameRetries = 0;
  uint32_t lastPartAgeMs = 0;
  uint32_t maxPartAgeMs = 0;
  bool started = false;

  ~StreamSession() {
    streamInUse.store(false);
    if (started) {
      streamClientsDisconnected.fetch_add(1);
      Serial.printf(
        "MJPEG client disconnected: parts_ready=%lu skipped=%lu "
        "no_frame_retries=%lu last_part_age=%lu ms max_part_age=%lu ms "
        "duration=%lu ms\n",
        static_cast<unsigned long>(partsEmitted),
        static_cast<unsigned long>(framesSkipped),
        static_cast<unsigned long>(noFrameRetries),
        static_cast<unsigned long>(lastPartAgeMs),
        static_cast<unsigned long>(maxPartAgeMs),
        static_cast<unsigned long>(millis() - startedAtMs)
      );
    }
  }
};

// ---------- /stream endpoint ----------

void registerStreamRoute() {
  server.on(
    "/stream",
    HTTP_GET,
    [](AsyncWebServerRequest* request) {

      if (!cameraReady.load()) {
        request->send(
          503,
          "text/plain",
          "Camera unavailable"
        );
        return;
      }

      bool expected = false;

      if (!streamInUse.compare_exchange_strong(
            expected, true)) {
        request->send(
          503,
          "text/plain",
          "Stream already active"
        );
        return;
      }

      auto session = std::make_shared<StreamSession>();

      AsyncWebServerResponse* response =
        request->beginChunkedResponse(
          "multipart/x-mixed-replace; boundary=frame",

          [session](
            uint8_t* buffer,
            size_t maxLen,
            size_t index
          ) -> size_t {

            if (maxLen == 0) {
              return RESPONSE_TRY_AGAIN;
            }

            size_t written = 0;
            static const uint8_t trailer[] = {
              '\r', '\n'
            };

            if (!session->frameActive) {
              FrameSnapshot snapshot = getLatestFrame(0);
              if (!isFrameFresh(snapshot) ||
                  snapshot.sequence <= session->lastSequence) {
                session->noFrameRetries++;
                streamNoFrameRetries.fetch_add(1);
                return RESPONSE_TRY_AGAIN;
              }

              session->jpeg = snapshot.jpeg;
              if (session->lastSequence != 0 &&
                  snapshot.sequence > session->lastSequence + 1) {
                uint32_t skipped =
                  snapshot.sequence - session->lastSequence - 1;
                session->framesSkipped += skipped;
                streamFramesSkipped.fetch_add(skipped);
              }
              session->lastSequence = snapshot.sequence;
              session->frameCapturedAtMs = snapshot.capturedAtMs;
              int headerLength = std::snprintf(
                session->header,
                sizeof(session->header),
                "--frame\r\n"
                "Content-Type: image/jpeg\r\n"
                "Content-Length: %u\r\n\r\n",
                static_cast<unsigned int>(session->jpeg->size)
              );
              if (headerLength < 0 ||
                  static_cast<size_t>(headerLength) >=
                    sizeof(session->header)) {
                Serial.println("MJPEG part header formatting failed");
                return 0;
              }

              session->headerLength =
                static_cast<size_t>(headerLength);
              session->headerOffset = 0;
              session->jpegOffset = 0;
              session->trailerOffset = 0;
              session->frameActive = true;
            }

            if (session->headerOffset < session->headerLength) {
              size_t remaining =
                session->headerLength - session->headerOffset;
              size_t amount = min(remaining, maxLen - written);

              memcpy(
                buffer + written,
                session->header + session->headerOffset,
                amount
              );

              session->headerOffset += amount;
              written += amount;
            }

            if (session->headerOffset >= session->headerLength &&
                session->jpegOffset < session->jpeg->size &&
                written < maxLen) {
              size_t amount = min(
                session->jpeg->size - session->jpegOffset,
                maxLen - written
              );
              memcpy(
                buffer + written,
                session->jpeg->data + session->jpegOffset,
                amount
              );
              session->jpegOffset += amount;
              written += amount;
            }

            if (session->headerOffset >= session->headerLength &&
                session->jpegOffset >= session->jpeg->size &&
                session->trailerOffset < sizeof(trailer) &&
                written < maxLen) {
              size_t amount = min(
                sizeof(trailer) - session->trailerOffset,
                maxLen - written
              );
              memcpy(
                buffer + written,
                trailer + session->trailerOffset,
                amount
              );
              session->trailerOffset += amount;
              written += amount;
            }

            if (session->trailerOffset >= sizeof(trailer)) {
              session->frameActive = false;
              session->jpeg.reset();
              session->headerLength = 0;
              session->partsEmitted++;
              session->lastPartAgeMs =
                millis() - session->frameCapturedAtMs;
              session->maxPartAgeMs = max(
                session->maxPartAgeMs,
                session->lastPartAgeMs
              );
              streamLastPartAgeMs.store(session->lastPartAgeMs);
              streamHasEmittedPart.store(true);
              streamPartsEmitted.fetch_add(1);
            }

            return written;
          }
        );

      if (response == nullptr) {
        streamInUse.store(false);
        request->send(
          500,
          "text/plain",
          "Stream allocation failed"
        );
        return;
      }

      response->addHeader(
        "Cache-Control",
        "no-store"
      );

      session->startedAtMs = millis();
      session->started = true;
      streamClientsConnected.fetch_add(1);
      Serial.println("MJPEG client connected");
      request->send(response);
    }
  );
}

// ---------- Wi-Fi connection ----------

bool connectWiFi() {
  WiFi.mode(WIFI_STA);

  WiFi.begin(
    VISIONGUIDE_WIFI_SSID,
    VISIONGUIDE_WIFI_PASSWORD
  );

  Serial.print("Connecting to Wi-Fi");

  uint32_t start = millis();

  while (
    WiFi.status() != WL_CONNECTED &&
    millis() - start < WIFI_TIMEOUT_MS
  ) {
    Serial.print(".");
    delay(500);
  }

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("\nWi-Fi connection failed");
    return false;
  }

  Serial.println("\nWi-Fi connected");

  Serial.print("IP address: ");
  Serial.println(WiFi.localIP());

  return true;
}

// ---------- mDNS ----------

void startDiscovery() {
  if (MDNS.begin("visionguide-cam")) {

    MDNS.addService(
      "visionguide-camera",
      "tcp",
      80
    );

    Serial.println(
      "mDNS: visionguide-cam.local"
    );

  } else {
    Serial.println(
      "mDNS unavailable; use IP fallback"
    );
  }
}

// ---------- Arduino setup ----------

void setup() {
  Serial.begin(115200);
  delay(1000);

  Serial.println();
  Serial.println("Starting VisionGuide Camera");

  Serial.printf(
    "PSRAM available: %s\n",
    psramFound() ? "YES" : "NO"
  );

  Serial.printf(
    "Free PSRAM: %u bytes\n",
    (unsigned int)ESP.getFreePsram()
  );

  frameMutex = xSemaphoreCreateMutex();

  if (frameMutex == nullptr) {
    Serial.println("Mutex allocation failed");
    return;
  }

  if (!initializeCamera()) {
    Serial.println("Camera startup failed");
    return;
  }

  cameraReady.store(true);

  BaseType_t taskResult =
    xTaskCreatePinnedToCore(
      cameraWorker,
      "VisionGuideCameraWorker",
      8192,
      nullptr,
      1,
      nullptr,
      1
    );

  if (taskResult != pdPASS) {
    cameraReady.store(false);
    Serial.println("Camera worker failed");
    return;
  }

  if (!connectWiFi()) {
    Serial.println(
      "Camera running without Wi-Fi"
    );
    return;
  }

  startDiscovery();

  registerCaptureRoute();
  registerStreamRoute();

  server.begin();

  Serial.println(
    "VisionGuide HTTP server ready"
  );

  Serial.println(
    "Capture: /capture"
  );

  Serial.println(
    "Live preview: /stream"
  );
}

// ---------- Main loop ----------

void loop() {
  static uint32_t lastDiagnosticAtMs = 0;
  static uint32_t previousAcquired = 0;
  static uint32_t previousQueued = 0;
  static uint32_t previousPartsReady = 0;
  static uint32_t previousFramesSkipped = 0;
  static uint32_t previousCaptureFailures = 0;
  static uint32_t previousRejectedFrames = 0;
  static uint32_t previousAllocationFailures = 0;
  static uint32_t previousConnections = 0;
  static uint32_t previousDisconnections = 0;
  static uint32_t previousNoFrameRetries = 0;
  uint32_t now = millis();

  if (now - lastDiagnosticAtMs >= DIAGNOSTIC_INTERVAL_MS) {
    uint32_t elapsedMs = now - lastDiagnosticAtMs;
    uint32_t acquired = cameraFramesAcquired.load();
    uint32_t queued = cameraFramesQueued.load();
    uint32_t partsReady = streamPartsEmitted.load();
    uint32_t framesSkipped = streamFramesSkipped.load();
    uint32_t captureFailures = cameraCaptureFailures.load();
    uint32_t rejectedFrames = cameraRejectedFrames.load();
    uint32_t allocationFailures = cameraAllocationFailures.load();
    uint32_t connections = streamClientsConnected.load();
    uint32_t disconnections = streamClientsDisconnected.load();
    uint32_t noFrameRetries = streamNoFrameRetries.load();
    uint32_t acquiredFps = static_cast<uint32_t>(
      (static_cast<uint64_t>(acquired - previousAcquired) * 1000U +
       elapsedMs / 2) / elapsedMs
    );
    uint32_t queuedFps = static_cast<uint32_t>(
      (static_cast<uint64_t>(queued - previousQueued) * 1000U +
       elapsedMs / 2) / elapsedMs
    );
    uint32_t partsReadyFps = static_cast<uint32_t>(
      (static_cast<uint64_t>(partsReady - previousPartsReady) * 1000U +
       elapsedMs / 2) / elapsedMs
    );
    FrameSnapshot snapshot = getLatestFrame(0);
    uint32_t frameAgeMs = snapshot.jpeg == nullptr
      ? 0
      : now - snapshot.capturedAtMs;
    uint32_t lastPartAgeMs = streamLastPartAgeMs.load();
    char lastPartAgeText[20];

    if (streamHasEmittedPart.load()) {
      std::snprintf(
        lastPartAgeText,
        sizeof(lastPartAgeText),
        "%lu ms",
        static_cast<unsigned long>(lastPartAgeMs)
      );
    } else {
      std::snprintf(
        lastPartAgeText,
        sizeof(lastPartAgeText),
        "n/a"
      );
    }

    Serial.printf(
      "Camera %lu ms: fb_get=%lu/s queued=%lu/s "
      "parts_ready=%lu/s skipped=%lu "
      "fb_fail=%lu rejected=%lu alloc_fail=%lu "
      "part_ready_age=%s latest_age=%lu ms jpeg=%lu B capture_call=%lu ms "
      "PSRAM=%u B largest=%u B clients=+%lu/-%lu retries=%lu stream=%s\n",
      static_cast<unsigned long>(elapsedMs),
      static_cast<unsigned long>(acquiredFps),
      static_cast<unsigned long>(queuedFps),
      static_cast<unsigned long>(partsReadyFps),
      static_cast<unsigned long>(framesSkipped - previousFramesSkipped),
      static_cast<unsigned long>(captureFailures - previousCaptureFailures),
      static_cast<unsigned long>(rejectedFrames - previousRejectedFrames),
      static_cast<unsigned long>(allocationFailures - previousAllocationFailures),
      lastPartAgeText,
      static_cast<unsigned long>(frameAgeMs),
      static_cast<unsigned long>(cameraLastJpegBytes.load()),
      static_cast<unsigned long>(cameraLastCaptureMs.load()),
      static_cast<unsigned int>(ESP.getFreePsram()),
      static_cast<unsigned int>(
        heap_caps_get_largest_free_block(
          MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT
        )
      ),
      static_cast<unsigned long>(connections - previousConnections),
      static_cast<unsigned long>(disconnections - previousDisconnections),
      static_cast<unsigned long>(noFrameRetries - previousNoFrameRetries),
      streamInUse.load() ? "active" : "idle"
    );
    previousAcquired = acquired;
    previousQueued = queued;
    previousPartsReady = partsReady;
    previousFramesSkipped = framesSkipped;
    previousCaptureFailures = captureFailures;
    previousRejectedFrames = rejectedFrames;
    previousAllocationFailures = allocationFailures;
    previousConnections = connections;
    previousDisconnections = disconnections;
    previousNoFrameRetries = noFrameRetries;
    lastDiagnosticAtMs = now;
  }

  delay(1000);
}
