/* Bird detection task — on-device AI inference using ESPDet
 *
 * Runs a lightweight bird detection model on camera frames,
 * triggering auto-snapshot + cloud upload when a bird is detected.
 */

#pragma once

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief  Start the bird detection inference task
 *
 * Creates a FreeRTOS task that continuously grabs frames from the
 * capture pipeline, runs the ESPDet bird detection model, and
 * triggers auto-snapshot + MQTT notification when a bird is detected.
 *
 * @param[in]  capture_handle  The esp_capture handle from media_sys
 */
void bird_detect_start(void *capture_handle);

/**
 * @brief  Stop the bird detection task
 */
void bird_detect_stop(void);

/**
 * @brief  Check if bird detection is running
 */
bool bird_detect_is_running(void);

#ifdef __cplusplus
}
#endif
