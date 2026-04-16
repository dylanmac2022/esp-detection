# Lab 9: AI Usage Statement

## How AI Tools Were Used

GitHub Copilot (Claude) was used extensively throughout Lab 9 to accelerate development of the bird detection and recognition system:

### 1. Architecture Design
- AI analyzed the existing esp-detection framework (training pipeline, model architecture, deployment templates) and the Lab 8 doorbell_demo firmware to design the integration architecture.
- AI identified the three capture sink integration points in the media pipeline and recommended adding a dedicated AI inference sink (Sink 2) at the model's native input resolution.

### 2. Code Generation
- **ESP-IDF Component**: AI generated the `bird_detect` component (model wrapper, CMakeLists, Kconfig, idf_component.yml) by adapting the espdet_model_template to use bird-specific naming and configurations.
- **Inference Task**: AI created the `bird_detect.cpp` FreeRTOS task that acquires frames, runs inference, and triggers auto-capture with cooldown logic.
- **MQTT Publish**: AI added the `mqtt_publish_detection()` function to the existing MQTT module to publish bird detection events.
- **Cloud Lambda**: AI created the `classifyBird.js` Lambda function using AWS Rekognition for species classification, including the auto-trigger mechanism from CreateEvent.
- **SAM Template**: AI updated the CloudFormation/SAM template to add the new Lambda function with proper IAM permissions (Rekognition, S3, DynamoDB).
- **Dataset Pipeline**: AI created the `prepare_bird_dataset.py` script to download and convert COCO bird images to YOLO format.

### 3. Integration & Configuration
- AI modified `main.c`, `CMakeLists.txt`, `sdkconfig.defaults.esp32p4`, and `partitions.csv` to integrate the bird detection component into the existing firmware build.
- AI updated the React Native app's `PhotosScreen.tsx` and `api.ts` to display species classification results.

### 4. Planning & Documentation
- AI created the step-by-step `LAB9_PLAN.md` with architecture diagrams, file change lists, and command references.
- AI generated the AI Q&A summary documenting key design decisions and their rationale.

### Tools Used
- **GitHub Copilot Chat** (Claude Opus 4.6) for code generation, architecture analysis, and documentation
- **VS Code** as the development environment
