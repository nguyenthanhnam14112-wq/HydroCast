# HydroCast Mobile (`hydrocast_app`)

Companion Flutter scaffold and **on-device ONNX Runtime (`HydroNet v7 FP32`, `532.8 KB`)** tensor service for **HydroCast**, paired with the online Cloud API (`api/server.py` running `NeuFlow v2` / `RAFT` / `eWaSR-Lite` / `HydroNet v7`).

> **Honest Implementation Status:**
> - **Tested on CI:** `flutter pub get` and `flutter test` run automatically in GitHub Actions (`.github/workflows/ci.yml`), covering PHABSIM species interpolation (`test/habitat_profile_test.dart`) and `CastSpot` / `HydroCastService` / `OnnxFlowService` tensor validation (`test/hydrocast_service_test.dart`).
> - **Current UI Scope:** `lib/main.dart` currently previews sample river streams via `HydroCastService.analyzeSampleStream(...)`. Real 4-channel `hydronet_v7.onnx` inference is implemented in `lib/services/onnx_flow_service.dart` and `HydroCastService.analyzeOfflineTensor(...)`, ready to be connected to a live camera / frame-pair optical-flow extractor in Dart.
> - **APK Build:** Compiling an Android APK or iOS binary requires a machine with Flutter SDK `>= 3.3.0` (not installed on the Windows Python/GPU development host).

## Structure
- `lib/models/habitat_profile.dart` — Published **PHABSIM / USFWS** piecewise-linear velocity suitability curves (`stream_trout`, `rainbow_trout`, `snakehead_bass`, `river_carp`).
- `lib/services/onnx_flow_service.dart` — `onnxruntime` Flutter plugin wrapper loading `assets/models/hydronet_v7.onnx` for 4-channel `[1, 4, H, W]` flow refinement (with in-graph 10-ch photometric/Sobel/2D-Haar stem).
- `lib/services/hydrocast_service.dart` — Bridge between on-device `OnnxFlowService` (`analyzeOfflineTensor`), Cloud API (`analyzeOnline`), and UI preview (`analyzeSampleStream`).
- `lib/main.dart` — Material 3 dark UI with clip selector, species selector, and cast-zone preview card.
- `test/habitat_profile_test.dart` & `test/hydrocast_service_test.dart` — Dart unit test suites.

## Build & Test (Flutter SDK >= 3.3.0)
```bash
cd hydrocast_app
flutter pub get
flutter test
flutter build apk --release
```
