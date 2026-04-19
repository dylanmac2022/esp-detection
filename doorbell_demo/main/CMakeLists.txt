idf_component_register(SRCS "cloud_upload.c" "iot_mqtt.c" "webrtc.c"  "main.c" "board.c" "media_sys.c"
                       EMBED_TXTFILES "ring.aac" "open.aac" "join.aac"
                                      "certs/device.crt" "certs/device.key" "certs/root_ca.pem"
                       INCLUDE_DIRS ".")

# Ensure the esp_webrtc component's include directory is searched before the esp-sr
# component's include directory to resolve the esp_webrtc.h header name collision.
idf_component_get_property(esp_webrtc_dir esp_webrtc COMPONENT_DIR)
target_include_directories(${COMPONENT_LIB} BEFORE PRIVATE "${esp_webrtc_dir}/include")
