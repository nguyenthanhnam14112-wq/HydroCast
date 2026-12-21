import 'dart:typed_data';
import 'package:flutter/services.dart' show rootBundle;
import 'package:onnxruntime/onnxruntime.dart';

/// On-device ONNX Runtime service for HydroNet v7 (4-channel FP32 with in-graph physics/Haar stem).
///
/// Input tensor shape: [1, 4, H, W] float32 (H, W divisible by 8)
///   Channels: [u_init_px, v_init_px, g0_norm, g1_norm]
/// Output tensor shape: [1, 3, H, W] float32
///   Channels: [u_clean_px, v_clean_px, confidence_prob]
class OnnxFlowService {
  static const String modelAssetPath = 'assets/models/hydronet_v7.onnx';
  static const int inputChannels = 4;
  OrtSession? _session;
  bool _initialized = false;

  bool get isReady => _initialized && _session != null;

  Future<void> init() async {
    if (_initialized) return;
    OrtEnv.instance.init();
    final rawAsset = await rootBundle.load(modelAssetPath);
    final bytes = rawAsset.buffer.asUint8List();
    final options = OrtSessionOptions();
    try {
      _session = OrtSession.fromBuffer(bytes, options);
      _initialized = true;
    } finally {
      options.release();
    }
  }

  /// Run HydroNet v7 refinement on a 4-channel CHW float32 tensor [1, 4, H, W].
  Future<Float32List> refineFlowTensor(Float32List inputChw, int height, int width) async {
    if (height <= 0 || width <= 0 || height % 8 != 0 || width % 8 != 0) {
      throw ArgumentError('HydroNet v7 requires positive height and width divisible by 8.');
    }
    if (inputChw.length != inputChannels * height * width) {
      throw ArgumentError(
          'Expected ${inputChannels * height * width} floats for [1, $inputChannels, $height, $width], got ${inputChw.length}.');
    }
    if (!isReady) {
      await init();
    }
    final inputOrt = OrtValueTensor.createTensorWithDataList(inputChw, [1, inputChannels, height, width]);
    final runOptions = OrtRunOptions();
    List<OrtValue?>? outputs;
    try {
      outputs = await _session!.runAsync(runOptions, {'input': inputOrt});
      final outTensor = outputs?.first?.value;
      if (outTensor == null) {
        throw StateError('HydroNet v7 ONNX session returned empty output.');
      }
      final flattened = Float32List(3 * height * width);
      int idx = 0;
      final batch = outTensor as List;
      final channels = batch[0] as List;
      for (int c = 0; c < 3; c++) {
        final rows = channels[c] as List;
        for (int r = 0; r < height; r++) {
          final cols = rows[r] as List;
          for (int col = 0; col < width; col++) {
            flattened[idx++] = (cols[col] as num).toDouble();
          }
        }
      }
      return flattened;
    } finally {
      if (outputs != null) {
        for (final o in outputs) {
          o?.release();
        }
      }
      inputOrt.release();
      runOptions.release();
    }
  }

  void dispose() {
    _session?.release();
    _session = null;
    _initialized = false;
  }
}
