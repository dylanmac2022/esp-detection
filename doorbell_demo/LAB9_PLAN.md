# Lab 9: AI-Assisted AI Algorithm Design — Development Plan

## Goal

Deploy AI models on the ESP32-P4 **and** cloud to perform **bird detection** (on-device) and **bird species recognition** (cloud) for the smart bird feeder. Integrate with the existing Lab 8 doorbell_demo system.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│  ESP32-P4 (On-Device)                                                   │
│                                                                         │
│  OV5647 Camera ──► esp_capture pipeline                                 │
│                        ├── Sink 0: H.264 → WebRTC (live stream)         │
│                        ├── Sink 1: RGB565 → JPEG snapshot               │
│                        └── Sink 2 (NEW): RGB565 @ 224×224 → AI detect   │
│                                                │                        │
│                                     ESPDet bird detection model         │
│                                      (.espdl, quantized INT8)           │
│                                                │                        │
│                                   Bird detected? (score > threshold)    │
│                                        YES │                            │
│                                            ▼                            │
│                              Auto-capture full-res JPEG                 │
│                              Upload JPEG to S3 (pre-signed URL)         │
│                              Publish MQTT event "bird_detected"         │
└──────────────────────────────┬──────────────────────────────────────────┘
                               │ MQTT + S3
                               ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  AWS Cloud                                                               │
│                                                                          │
│  S3 (bird photo) ──► Lambda (NEW: BirdClassifyFunction)                  │
│                         │                                                │
│                         ├── Load image from S3                           │
│                         ├── Run species classification (PyTorch/ONNX)    │
│                         ├── Return: { species: "Blue Jay", confidence }  │
│                         └── Store result in DynamoDB event metadata       │
│                                                                          │
│  DynamoDB events table ──► GET /events ──► Smartphone App                │
└──────────────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  Smartphone App (React Native)                                           │
│                                                                          │
│  Existing tabs: Live | Photos | Videos | Settings                        │
│  Changes:                                                                │
│    - Photos tab shows species label + confidence on auto-captured photos  │
│    - Optional "Detections" feed showing real-time bird alerts             │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## Step-by-Step Plan

### Phase 1: Train the Bird Detection Model (PC/GPU)

This phase uses the esp-detection training pipeline to produce a quantized `.espdl` model for the ESP32-P4.

#### Step 1.1 — Prepare Bird Detection Dataset

1. **Download COCO dataset** bird images. COCO category ID `14` = "bird". Use the FiftyOne or COCO API to extract only bird-class images and labels.
   - Alternative: Use a smaller bird-specific dataset from Roboflow (search "bird detection YOLO format").
2. **Organize in YOLO format** under `datasets/coco_bird/`:
   ```
   datasets/coco_bird/
     images/
       train/   ← bird .jpg images
       val/     ← bird .jpg images
     labels/
       train/   ← YOLO .txt (class_id cx cy w h, normalized)
       val/     ← YOLO .txt
   ```
   - Remap all bird bounding boxes to class `0` (single-class detector).
   - Aim for at least 500–1000 training images for decent accuracy.

#### Step 1.2 — Create Dataset Config

Create `cfg/datasets/coco_bird.yaml`:
```yaml
path: datasets/coco_bird
train: images/train
val: images/val

names:
  0: bird
```

#### Step 1.3 — Prepare Calibration Images

1. Copy ~10–20 representative bird images into `deploy/bird_calib/`.
2. These are used by the quantizer to calibrate INT8 ranges — pick diverse lighting/backgrounds.

#### Step 1.4 — Prepare a Test Image

1. Pick one clear bird image, save as `deploy/bird_test.jpg`.
2. This gets embedded in the ESP-IDF example for on-chip verification.

#### Step 1.5 — Install Training Dependencies

```bash
conda create -n espdet python=3.8 -y
conda activate espdet
pip install -r requirements.txt
```
Ensure `torch`, `ultralytics`, `esp-ppq`, `onnx`, `onnxsim` are all installed.

#### Step 1.6 — Train, Export, and Quantize (All-in-One)

Run the `espdet_run.py` script which handles train → ONNX export → INT8 quantize → ESP-IDF project generation:

```bash
python espdet_run.py \
  --class_name bird \
  --pretrained_path None \
  --dataset "cfg/datasets/coco_bird.yaml" \
  --size 224 224 \
  --target "esp32p4" \
  --calib_data "deploy/bird_calib" \
  --espdl "espdet_pico_224_224_bird.espdl" \
  --img "deploy/bird_test.jpg"
```

**What this does:**
- Trains the `espdet_pico` model (0.36M params, ReLU activations) for 1200 epochs on the bird dataset
- Exports the best checkpoint to ONNX
- Quantizes ONNX to INT8 `.espdl` format using esp-ppq with calibration images
- Generates a standalone ESP-IDF project with the model embedded

**Outputs:**
- `runs/detect/train/weights/best.pt` — trained PyTorch model
- `runs/detect/train/weights/best.onnx` — exported ONNX model
- `espdet_pico_224_224_bird.espdl` — quantized model for ESP32-P4
- Generated ESP-IDF project in `esp-dl/` (for reference, but we integrate into doorbell_demo instead)

#### Step 1.7 — Validate the Model

```bash
python val.py --model runs/detect/train/weights/best.pt --data cfg/datasets/coco_bird.yaml --imgsz 224
```

Record mAP@0.5 and mAP@0.5:0.95 for the report.

---

### Phase 2: Integrate Bird Detection into ESP32-P4 Firmware (doorbell_demo)

This phase adds on-device bird detection to the existing Lab 8 doorbell_demo firmware.

#### Step 2.1 — Update Flash Size and Partitions

The current doorbell_demo uses 4 MB flash with a 3.25 MB app partition. The ESPDet model + esp-dl library need more space.

1. **Update `sdkconfig.defaults.esp32p4`** — change flash size to 16 MB:
   ```
   CONFIG_ESPTOOLPY_FLASHSIZE_16MB=y
   ```
   (Remove the `CONFIG_ESPTOOLPY_FLASHSIZE_4MB=y` line)

2. **Update `partitions.csv`** to accommodate the model in flash rodata:
   ```csv
   # Name,   Type, SubType, Offset,  Size
   nvs,      data, nvs,     0x9000,  0x6000
   phy_init, data, phy,     0xF000,  0x1000
   factory,  app,  factory, 0x10000, 0xE00000
   ```
   This gives ~14 MB for the app+model (the .espdl file is typically 200–500 KB).

#### Step 2.2 — Add the ESPDet Model Component

1. Create `doorbell_demo/components/bird_detect/` directory.
2. Copy from the generated ESP-IDF model component (or from `deploy/espdet_model_template/`):
   - `espdet_detect.cpp` — the ESPDet C++ wrapper class
   - `espdet_detect.hpp` — header
   - `CMakeLists.txt` — component build file (registers the .espdl as flash rodata)
   - `idf_component.yml` — declares dependency on `espressif/esp-dl ^3.1.3`
   - `Kconfig` — model config menu
3. Copy the trained `espdet_pico_224_224_bird.espdl` into `components/bird_detect/models/p4/`.
4. **Edit `espdet_detect.cpp`** — replace placeholder class name `custom` with `bird` and set input dimensions to `224×224`.

#### Step 2.3 — Create Bird Detection Task

Create `doorbell_demo/main/bird_detect.cpp` and `bird_detect.h`:

**`bird_detect.h`** — C-compatible header:
```c
#pragma once
#ifdef __cplusplus
extern "C" {
#endif

void bird_detect_start(void *capture_handle);

#ifdef __cplusplus
}
#endif
```

**`bird_detect.cpp`** — Main inference loop:
```cpp
#include "bird_detect.h"
#include "espdet_detect.hpp"
#include "esp_capture.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static const char *TAG = "bird_detect";

// Detection callback — called when a bird is detected
extern "C" void on_bird_detected(float score);

static void bird_detect_task(void *arg)
{
    esp_capture_handle_t cap = (esp_capture_handle_t)arg;

    // Initialize ESPDet model
    ESPDetDetect detector(0.5f, 0.45f);  // score_threshold, nms_threshold

    while (true) {
        esp_capture_frame_t frame;
        // Acquire frame from the AI sink
        esp_err_t ret = esp_capture_sink_acquire_frame(cap, 2, &frame, 1000);
        if (ret != ESP_OK) {
            vTaskDelay(pdMS_TO_TICKS(100));
            continue;
        }

        // Run inference on RGB frame (resize/preprocess handled by ESPDet)
        auto results = detector.run((uint8_t *)frame.data, frame.width, frame.height);

        for (auto &r : results) {
            ESP_LOGI(TAG, "Bird detected! score=%.2f box=[%d,%d,%d,%d]",
                     r.score, r.box[0], r.box[1], r.box[2], r.box[3]);
            on_bird_detected(r.score);
        }

        esp_capture_sink_release_frame(cap, 2, &frame);
        vTaskDelay(pdMS_TO_TICKS(200));  // ~5 FPS max inference rate
    }
}

extern "C" void bird_detect_start(void *capture_handle)
{
    xTaskCreatePinnedToCore(bird_detect_task, "bird_det", 8192, capture_handle, 5, NULL, 0);
}
```

#### Step 2.4 — Add AI Capture Sink in media_sys.c

In `doorbell_demo/main/media_sys.c`, inside `build_capture_system()`, add a third sink for AI inference:

```c
// Sink 2: AI inference (224x224 RGB565, always-on)
esp_capture_sink_config_t ai_sink_cfg = {
    .type = ESP_CAPTURE_SINK_TYPE_VIDEO,
    .run_mode = ESP_CAPTURE_RUN_MODE_ALWAYS,
    .video = {
        .width = 224,
        .height = 224,
        .pix_format = ESP_CAPTURE_PIX_FMT_RGB565,
    },
};
esp_capture_sink_setup(capture, 2, &ai_sink_cfg);
```

Expose the capture handle for the bird detection task.

#### Step 2.5 — Wire Up Detection Triggers in cloud_upload.c

When a bird is detected, automatically:
1. **Capture a snapshot** and upload to S3 (reuse existing `capture_snapshot` flow).
2. **Publish an MQTT message** on `doorbell/{DEVICE_ID}/detections` with the detection result.

Add the `on_bird_detected()` callback:
```c
void on_bird_detected(float score)
{
    static int64_t last_detection_time = 0;
    int64_t now = esp_timer_get_time() / 1000;

    // Cooldown: only trigger once every 10 seconds
    if (now - last_detection_time < 10000) return;
    last_detection_time = now;

    ESP_LOGI(TAG, "Bird detected (score=%.2f), auto-capturing snapshot", score);

    // Trigger snapshot capture + S3 upload
    cJSON *payload = cJSON_CreateObject();
    cJSON_AddNumberToObject(payload, "detection_score", score);
    cJSON_AddStringToObject(payload, "trigger", "auto_detect");
    cloud_handle_command("capture_snapshot", payload);
    cJSON_Delete(payload);

    // Publish detection event via MQTT
    char msg[128];
    snprintf(msg, sizeof(msg), "{\"event\":\"bird_detected\",\"score\":%.2f}", score);
    iot_mqtt_publish("detections", msg);
}
```

#### Step 2.6 — Update Build Files

1. **`doorbell_demo/main/CMakeLists.txt`** — Add `bird_detect.cpp` to `SRCS`:
   ```cmake
   set(srcs
       ...existing sources...
       "bird_detect.cpp"
   )
   ```

2. **`doorbell_demo/main/idf_component.yml`** — No change needed (esp-dl dependency comes from the bird_detect component).

3. **`doorbell_demo/CMakeLists.txt`** — Ensure `EXTRA_COMPONENT_DIRS` includes `components/`:
   ```cmake
   set(EXTRA_COMPONENT_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/components)
   ```

#### Step 2.7 — Start Detection in main.c

In the main app entry point, after `media_sys_buildup()` completes:
```c
#include "bird_detect.h"

// After media system is ready:
bird_detect_start(capture_handle);
```

#### Step 2.8 — Build and Flash

```bash
cd doorbell_demo
idf.py set-target esp32p4
idf.py build
idf.py -p COMx flash monitor
```

Verify in serial monitor:
- ESPDet model loads successfully
- "Bird detected!" logs appear when a bird (or bird photo) is shown to the camera

---

### Phase 3: Cloud-Based Bird Species Recognition

This phase adds a Lambda function that classifies the bird species from uploaded photos.

#### Step 3.1 — Create the Species Classification Lambda

Create `doorbell_demo/cloud/lambda/bird_classify.py`:

1. **Use a pre-trained MobileNetV2** (or EfficientNet-B0) fine-tuned on bird species.
   - Option A: Use a Hugging Face model like `google/mobilenet_v2_1.0_224` fine-tuned on CUB-200 (200 bird species).
   - Option B: Use a pre-trained TensorFlow Lite / ONNX Runtime model bundled in the Lambda layer.
2. **Lambda flow:**
   - Triggered by S3 PUT event (when device uploads a bird photo) or invoked by the existing `CreateEventFunction`.
   - Downloads the image from S3.
   - Runs inference → returns `{ species: "Blue Jay", confidence: 0.92 }`.
   - Updates the DynamoDB event record with the species classification.

**Simplified approach (recommended for this lab):**
- Modify the existing `CreateEventFunction` Lambda to also call an external bird classification API (e.g., eBird/Merlin API, or a self-hosted model endpoint) or run a lightweight ONNX model.
- Store the species result alongside the event metadata.

#### Step 3.2 — Update DynamoDB Event Schema

Add fields to the event metadata stored by `CreateEventFunction`:
```json
{
  "eventId": "...",
  "deviceId": "esp32p4-birdfeeder",
  "type": "snapshot",
  "trigger": "auto_detect",
  "detection_score": 0.87,
  "species": "Northern Cardinal",
  "species_confidence": 0.91,
  "timestamp": "...",
  "s3Key": "..."
}
```

#### Step 3.3 — Update Cloud SAM Template

Add the new Lambda function to `doorbell_demo/cloud/template.yaml`:
- **BirdClassifyFunction**: Triggered when a new event with `trigger: "auto_detect"` is created.
- Runtime: Python 3.9+
- Memory: 512 MB (for model inference)
- Timeout: 30 seconds
- Layers: Include ONNX Runtime or PyTorch lightweight inference layer.

#### Step 3.4 — Deploy Cloud Changes

```bash
cd doorbell_demo/cloud
sam build
sam deploy --guided
```

---

### Phase 4: Update Smartphone App

#### Step 4.1 — Show Species Labels on Photos

Update `doorbell_demo/birdfeeder-app/src/screens/PhotosScreen.tsx`:
- When fetching events, display `species` and `species_confidence` if present in the event metadata.
- Show an overlay label on bird photos: e.g., "Northern Cardinal (91%)".

#### Step 4.2 — Show Detection Score

For auto-detected photos (where `trigger === "auto_detect"`), show the detection confidence score and a badge indicating it was auto-captured.

---

### Phase 5: Test and Evaluate

#### Step 5.1 — Test On-Device Detection

1. Point the camera at bird photos or real birds.
2. Verify the serial monitor shows detection logs with bounding box and score.
3. Verify auto-captured snapshots appear in S3 and in the app Photos tab.

#### Step 5.2 — Test Species Recognition

1. Verify uploaded bird photos trigger species classification in the cloud.
2. Check DynamoDB events contain species labels.
3. Verify the app displays species names on photos.

#### Step 5.3 — Record Performance Metrics for Report

| Metric | How to Measure |
|--------|---------------|
| Detection mAP@0.5 | `val.py` output from Step 1.7 |
| On-device inference latency | `esp_timer_get_time()` before/after `detector.run()` in `bird_detect.cpp` |
| Detection FPS on ESP32-P4 | 1000 / latency_ms |
| Species classification accuracy | Test with known bird photos, record correct/incorrect |
| End-to-end latency | Time from bird appearing → species label in app |
| Model size | File size of `.espdl` file |
| RAM usage | `heap_caps_get_free_size()` before/after model load |

---

## Summary of Files to Create/Modify

| File | Action | Purpose |
|------|--------|---------|
| `cfg/datasets/coco_bird.yaml` | **Create** | Bird dataset config |
| `datasets/coco_bird/` | **Create** | Bird images + labels in YOLO format |
| `deploy/bird_calib/` | **Create** | Calibration images for quantization |
| `doorbell_demo/components/bird_detect/` | **Create** | ESPDet model component (from template) |
| `doorbell_demo/main/bird_detect.cpp` | **Create** | On-device inference task |
| `doorbell_demo/main/bird_detect.h` | **Create** | Header for bird detection |
| `doorbell_demo/main/media_sys.c` | **Modify** | Add Sink 2 for AI inference |
| `doorbell_demo/main/cloud_upload.c` | **Modify** | Add `on_bird_detected()` callback |
| `doorbell_demo/main/CMakeLists.txt` | **Modify** | Add bird_detect.cpp to sources |
| `doorbell_demo/sdkconfig.defaults.esp32p4` | **Modify** | Increase flash size to 16 MB |
| `doorbell_demo/partitions.csv` | **Modify** | Enlarge factory partition |
| `doorbell_demo/cloud/lambda/bird_classify.py` | **Create** | Species classification Lambda |
| `doorbell_demo/cloud/template.yaml` | **Modify** | Add BirdClassifyFunction |
| `doorbell_demo/birdfeeder-app/src/screens/PhotosScreen.tsx` | **Modify** | Display species labels |

---

## Key Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Detection model | ESPDet Pico (0.36M params) | Designed for ESP32-P4, quantization-friendly, proven pipeline |
| Detection location | On-device (ESP32-P4) | Low-latency, no cloud dependency for real-time detection |
| Species recognition location | Cloud (AWS Lambda) | 200+ species requires a larger model that won't fit on ESP32-P4 |
| Input resolution | 224×224 | Default for espdet_pico, good accuracy/speed tradeoff |
| Quantization | INT8 via esp-ppq | Required for ESP32-P4 deployment |
| Detection trigger | Auto-snapshot on bird detection | Fulfills "automatically detect presence of a bird" requirement |
| Cooldown between detections | 10 seconds | Prevents flooding S3 with duplicate captures |
