/* Bird detection task — on-device AI inference using ESPDet
 *
 * Acquires RGB565 frames from a dedicated capture sink, runs the
 * quantized ESPDet bird detection model, and triggers actions
 * (auto-snapshot, MQTT publish) when a bird is detected.
 */

#include "bird_detect.h"
#include "bird_detect_model.hpp"
#include "esp_capture.h"
#include "esp_capture_sink.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "cloud_upload.h"
#include "iot_mqtt.h"
#include "settings.h"
#include "dl_image_define.hpp"

static const char *TAG = "BIRD_DETECT";

/* Inference input dimensions (must match trained model) */
#define DETECT_WIDTH   224
#define DETECT_HEIGHT  224

/* Minimum interval between detection triggers (ms) */
#define DETECT_COOLDOWN_MS  10000

/* Score threshold for triggering actions */
#define DETECT_SCORE_THRESHOLD  0.5f

static volatile bool detect_running = false;
static TaskHandle_t  detect_task_handle = NULL;

static void bird_detect_task(void *arg)
{
    esp_capture_handle_t capture = (esp_capture_handle_t)arg;

    /* Set up a dedicated capture sink for AI inference (index 2) */
    esp_capture_sink_handle_t ai_sink = NULL;
    esp_capture_sink_cfg_t ai_cfg = {
        .video_info = {
            .format_id = ESP_CAPTURE_FMT_ID_RGB565,
            .width  = DETECT_WIDTH,
            .height = DETECT_HEIGHT,
            .fps    = 5,
        },
    };

    esp_err_t ret = esp_capture_sink_setup(capture, 2, &ai_cfg, &ai_sink);
    if (ret != ESP_OK || !ai_sink) {
        ESP_LOGE(TAG, "Failed to setup AI capture sink (err=0x%x)", ret);
        detect_running = false;
        vTaskDelete(NULL);
        return;
    }

    /* Disable audio on this sink — we only need video frames */
    esp_capture_sink_disable_stream(ai_sink, ESP_CAPTURE_STREAM_TYPE_AUDIO);

    /* Enable the sink in always-on mode */
    esp_capture_sink_enable(ai_sink, ESP_CAPTURE_RUN_MODE_ALWAYS);

    /* Initialize the bird detection model */
    ESP_LOGI(TAG, "Loading bird detection model...");
    BirdDetect detector(BirdDetect::ESPDET_PICO_224_224_BIRD, false);
    ESP_LOGI(TAG, "Bird detection model loaded successfully");

    int64_t last_detection_time = 0;
    int frame_count = 0;

    ESP_LOGI(TAG, "Bird detection task started (input=%dx%d, cooldown=%dms)",
             DETECT_WIDTH, DETECT_HEIGHT, DETECT_COOLDOWN_MS);

    while (detect_running) {
        esp_capture_stream_frame_t frame = {
            .stream_type = ESP_CAPTURE_STREAM_TYPE_VIDEO,
        };

        /* Try to acquire a frame (timeout 1s) */
        if (esp_capture_sink_acquire_frame(ai_sink, &frame, true) != ESP_CAPTURE_ERR_OK) {
            vTaskDelay(pdMS_TO_TICKS(100));
            continue;
        }

        if (!frame.data || frame.size == 0) {
            esp_capture_sink_release_frame(ai_sink, &frame);
            vTaskDelay(pdMS_TO_TICKS(100));
            continue;
        }

        frame_count++;
        int64_t t_start = esp_timer_get_time();

        /* Run inference — the model handles RGB565-to-RGB888 conversion + letterbox internally */
        dl::image::img_t img = {
            .data     = frame.data,
            .width    = (uint16_t)frame.width,
            .height   = (uint16_t)frame.height,
            .pix_type = DL_IMAGE_PIX_TYPE_RGB565,
        };
        auto &results = detector.run(img);

        int64_t t_end = esp_timer_get_time();
        int inference_ms = (int)((t_end - t_start) / 1000);

        esp_capture_sink_release_frame(ai_sink, &frame);

        if (frame_count % 50 == 0) {
            ESP_LOGI(TAG, "Frame %d: inference=%dms, detections=%d",
                     frame_count, inference_ms, (int)results.size());
        }

        /* Process detections */
        for (auto &r : results) {
            if (r.score < DETECT_SCORE_THRESHOLD) {
                continue;
            }

            ESP_LOGI(TAG, "Bird detected! score=%.2f box=[%d,%d,%d,%d] (inference=%dms)",
                     r.score, r.box[0], r.box[1], r.box[2], r.box[3], inference_ms);

            /* Cooldown check — don't flood with duplicate triggers */
            int64_t now_ms = esp_timer_get_time() / 1000;
            if (now_ms - last_detection_time < DETECT_COOLDOWN_MS) {
                ESP_LOGD(TAG, "Detection cooldown active, skipping trigger");
                continue;
            }
            last_detection_time = now_ms;

            /* Trigger auto-snapshot capture and upload to S3 */
            ESP_LOGI(TAG, "Triggering auto-snapshot for bird detection");
            cloud_handle_command("capture_snapshot", "{\"trigger\":\"auto_detect\"}");

            /* Publish detection event via MQTT */
            char mqtt_msg[256];
            snprintf(mqtt_msg, sizeof(mqtt_msg),
                     "{\"event\":\"bird_detected\",\"score\":%.2f,"
                     "\"box\":[%d,%d,%d,%d],\"inference_ms\":%d}",
                     r.score, r.box[0], r.box[1], r.box[2], r.box[3], inference_ms);
            mqtt_publish_detection(mqtt_msg);

            /* Only trigger once per frame */
            break;
        }

        /* Small delay to limit inference rate and share CPU */
        vTaskDelay(pdMS_TO_TICKS(200));
    }

    /* Cleanup */
    esp_capture_sink_enable(ai_sink, ESP_CAPTURE_RUN_MODE_DISABLE);
    ESP_LOGI(TAG, "Bird detection task stopped");
    detect_task_handle = NULL;
    vTaskDelete(NULL);
}

extern "C" void bird_detect_start(void *capture_handle)
{
    if (detect_running) {
        ESP_LOGW(TAG, "Bird detection already running");
        return;
    }

    detect_running = true;
    BaseType_t ret = xTaskCreatePinnedToCore(
        bird_detect_task,
        "bird_det",
        16 * 1024,       /* Stack size — model inference needs decent stack */
        capture_handle,
        5,               /* Priority — lower than audio/video encoding */
        &detect_task_handle,
        0                /* Pin to core 0 */
    );

    if (ret != pdPASS) {
        ESP_LOGE(TAG, "Failed to create bird detection task");
        detect_running = false;
    }
}

extern "C" void bird_detect_stop(void)
{
    detect_running = false;
    /* Task will self-delete on next iteration */
}

extern "C" bool bird_detect_is_running(void)
{
    return detect_running;
}
