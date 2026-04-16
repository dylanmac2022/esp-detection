#include "bird_detect_model.hpp"
#include "esp_log.h"

#if CONFIG_BIRD_DETECT_MODEL_IN_FLASH_RODATA
extern const uint8_t bird_detect_espdl[] asm("_binary_bird_detect_espdl_start");
static const char *model_path = (const char *)bird_detect_espdl;
#elif CONFIG_BIRD_DETECT_MODEL_IN_FLASH_PARTITION
static const char *model_path = "bird_det";
#else
#if !defined(CONFIG_BSP_SD_MOUNT_POINT)
#define CONFIG_BSP_SD_MOUNT_POINT "/sdcard"
#endif
#endif

namespace bird_detect {
ESPDet::ESPDet(const char *model_name, float score_thr, float nms_thr)
{
#if !CONFIG_BIRD_DETECT_MODEL_IN_SDCARD
    m_model =
        new dl::Model(model_path, model_name, static_cast<fbs::model_location_type_t>(CONFIG_BIRD_DETECT_MODEL_LOCATION));
#else
    auto sd_path = std::string(CONFIG_BSP_SD_MOUNT_POINT) + "/" + CONFIG_BIRD_DETECT_MODEL_SDCARD_DIR + "/" + model_name;
    m_model = new dl::Model(sd_path.c_str(), fbs::MODEL_LOCATION_IN_SDCARD);
#endif
    m_model->minimize();
#if CONFIG_IDF_TARGET_ESP32P4
    m_image_preprocessor = new dl::image::ImagePreprocessor(m_model, {0, 0, 0}, {255, 255, 255});
#else
    m_image_preprocessor = new dl::image::ImagePreprocessor(
        m_model, {0, 0, 0}, {255, 255, 255}, dl::image::DL_IMAGE_CAP_RGB565_BIG_ENDIAN);
#endif
    m_image_preprocessor->enable_letterbox({114, 114, 114});
    m_postprocessor = new dl::detect::ESPDetPostProcessor(
        m_model, m_image_preprocessor, score_thr, nms_thr, 10, {{8, 8, 4, 4}, {16, 16, 8, 8}, {32, 32, 16, 16}});
}
} // namespace bird_detect

BirdDetect::BirdDetect(model_type_t model_type, bool lazy_load) : m_model_type(model_type)
{
    switch (model_type) {
    case model_type_t::ESPDET_PICO_224_224_BIRD:
        m_score_thr[0] = bird_detect::ESPDet::default_score_thr;
        m_nms_thr[0] = bird_detect::ESPDet::default_nms_thr;
        break;
    }
    if (lazy_load) {
        m_model = nullptr;
    } else {
        load_model();
    }
}

void BirdDetect::load_model()
{
    switch (m_model_type) {
    case model_type_t::ESPDET_PICO_224_224_BIRD:
#if CONFIG_FLASH_ESPDET_PICO_224_224_BIRD || CONFIG_BIRD_DETECT_MODEL_IN_SDCARD
        m_model = new bird_detect::ESPDet("espdet_pico_224_224_bird.espdl", m_score_thr[0], m_nms_thr[0]);
#else
        ESP_LOGE("bird_detect", "espdet_pico_224_224_bird is not selected in menuconfig.");
#endif
        break;
    }
}
