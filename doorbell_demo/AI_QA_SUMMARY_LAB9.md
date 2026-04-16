# Lab 9: AI Q&A Summary

## Questions Asked and Answers That Influenced Implementation

### Q1: What is the best approach to deploy a bird detection model on ESP32-P4?
**A:** Use the ESPDet framework from Espressif's `esp-detection` repository. It provides a complete pipeline: train a lightweight YOLO-based model (espdet_pico, 0.36M params) → export to ONNX → quantize to INT8 `.espdl` format using esp-ppq → deploy via the esp-dl runtime library on ESP32-P4. The model uses ReLU activations (quantization-friendly) and depthwise separable convolutions for efficiency.

### Q2: How do I adapt the cat detection pipeline for bird detection?
**A:** The pipeline is fully parameterized — no code changes needed. Create a bird dataset config (`coco_bird.yaml`), prepare bird images in YOLO format, and run `espdet_run.py --class_name bird --dataset cfg/datasets/coco_bird.yaml`. The model architecture (`espdet_pico.yaml`) is class-agnostic with `nc: 1`. The template system auto-substitutes class names in the generated ESP-IDF project.

### Q3: Where in the existing doorbell_demo firmware should bird detection be integrated?
**A:** The esp_capture pipeline supports multiple sinks. Sink 0 is used for WebRTC (H.264 encoding), Sink 1 for JPEG snapshots. Add a third sink (index 2) configured for 224×224 RGB565 at 5fps in always-on mode. This provides a dedicated frame source for AI inference without interfering with live streaming or snapshot capture.

### Q4: How should bird species recognition be handled — on-device or cloud?
**A:** On-device for detection (binary: bird vs no-bird), cloud for species classification (200+ species). The ESP32-P4 has limited flash/RAM for a multi-class classifier, but a single-class detector fits well. Cloud-based recognition using AWS Rekognition provides broad species coverage without additional model training.

### Q5: How do I prevent detection from flooding the system with duplicate captures?
**A:** Implement a cooldown timer (10 seconds) between detection triggers. Each detection event auto-captures a snapshot and publishes an MQTT notification, but subsequent detections within the cooldown window are logged but not acted upon.

### Q6: What cloud service can classify bird species from uploaded photos?
**A:** AWS Rekognition's `DetectLabels` API can identify bird species from images. It returns hierarchical labels (e.g., "Blue Jay" with parent "Bird") along with confidence scores. For more precise species identification, alternatives include iNaturalist API or a fine-tuned MobileNetV2 on CUB-200 dataset deployed as a Lambda layer.

### Q7: How to pass classification results back to the smartphone app?
**A:** Store species classification results (species name, confidence) in the existing DynamoDB events table alongside the event metadata. The app's existing `listEvents` API automatically returns these fields. The CreateEvent Lambda can asynchronously trigger the classification Lambda, which updates the event record.

### Q8: What flash size is needed for the AI model on ESP32-P4?
**A:** The default 4MB flash is insufficient. The espdet_pico model (quantized INT8) is typically 200-500KB, but the esp-dl library adds significant code size. Upgrade to 16MB flash (CONFIG_ESPTOOLPY_FLASHSIZE_16MB) and enlarge the factory partition to ~14MB to accommodate both the application firmware and the embedded model data.
