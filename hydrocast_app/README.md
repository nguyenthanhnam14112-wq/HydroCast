# HydroCast Mobile (`hydrocast_app`)

Offline-first Flutter companion app for **HydroCast**, combining on-device **ONNX Runtime (`HydroNet v7 FP32`)** inference with online Cloud API (`api/server.py` running `NeuFlow v2` + `eWaSR-Lite`).

> **Build & Verification Status (Honest Notice):** Flutter SDK is **not installed** on the development host machine used to build the Python/ONNX core. Therefore, `flutter pub get`, `flutter test`, and Android APK / iOS binary compilation have **not** been executed in this environment and require a machine with Flutter SDK `>= 3.3.0`.

## Structure
- `lib/models/habitat_profile.dart` — Published **PHABSIM / USFWS** piecewise-linear velocity suitability curves (`stream_trout`, `rainbow_trout`, `snakehead_bass`, `river_carp`).
- `lib/services/onnx_flow_service.dart` — Real `onnxruntime` Flutter plugin wrapper loading `assets/models/hydronet_v7.onnx` for 4-channel `[1, 4, H, W]` flow refinement (with in-graph 10-ch physics/Sobel/2D-Haar stem).
- `lib/services/hydrocast_service.dart` — Hybrid bridge switching between on-device `OnnxFlowService` (Offline Edge Mode) and `api/server.py` (`/analyze`, Online Cloud Mode).
- `lib/main.dart` — Material 3 dark UI with clip selector, species selector, and AR cast-zone preview card.
- `test/habitat_profile_test.dart` — Dart unit tests for species PHABSIM HSI calculations.

## Build & Test (on a machine with Flutter SDK >= 3.3.0)
```bash
cd hydrocast_app
flutter pub get
flutter test
flutter build apk --release
```
