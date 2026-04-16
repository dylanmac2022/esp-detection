#pragma once
#include "dl_detect_base.hpp"
#include "dl_detect_espdet_postprocessor.hpp"

namespace bird_detect {
class ESPDet : public dl::detect::DetectImpl {
public:
    static inline constexpr float default_score_thr = 0.25;
    static inline constexpr float default_nms_thr = 0.7;
    ESPDet(const char *model_name, float score_thr, float nms_thr);
};
} // namespace bird_detect

class BirdDetect : public dl::detect::DetectWrapper {
public:
    typedef enum {
        ESPDET_PICO_224_224_BIRD,
    } model_type_t;
    BirdDetect(model_type_t model_type = static_cast<model_type_t>(0),
               bool lazy_load = false);

private:
    void load_model();
    model_type_t m_model_type;
    float m_score_thr;
    float m_nms_thr;
};
