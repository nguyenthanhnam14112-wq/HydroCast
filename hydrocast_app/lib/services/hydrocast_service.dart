import 'dart:convert';
import 'dart:math';
import 'dart:typed_data';
import 'package:http/http.dart' as http;

import '../models/habitat_profile.dart';
import 'onnx_flow_service.dart';

class CastSpot {
  final int rank;
  final int targetX;
  final int targetY;
  final int castX;
  final int castY;
  final double hsiScore;
  final double localSpeedMs;

  const CastSpot({
    required this.rank,
    required this.targetX,
    required this.targetY,
    required this.castX,
    required this.castY,
    required this.hsiScore,
    required this.localSpeedMs,
  });

  factory CastSpot.fromJson(Map<String, dynamic> j) => CastSpot(
        rank: (j['rank'] as num).toInt(),
        targetX: (j['target_x'] as num).toInt(),
        targetY: (j['target_y'] as num).toInt(),
        castX: (j['cast_x'] as num).toInt(),
        castY: (j['cast_y'] as num).toInt(),
        hsiScore: (j['hsi_score'] as num).toDouble(),
        localSpeedMs: (j['local_speed_ms'] as num).toDouble(),
      );
}

class HydroCastService {
  final String cloudApiUrl;
  final OnnxFlowService onnxService;

  HydroCastService({
    this.cloudApiUrl = 'http://127.0.0.1:8080',
    OnnxFlowService? onnxService,
  }) : onnxService = onnxService ?? OnnxFlowService();

  /// Online Hybrid Mode: calls api/server.py (/analyze) running NeuFlow v2 / RAFT / eWaSR-Lite.
  Future<List<CastSpot>> analyzeOnline(String videoBase64, String speciesKey) async {
    final resp = await http.post(
      Uri.parse('$cloudApiUrl/analyze'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({'video_b64': videoBase64, 'species': speciesKey, 'method': 'neuflow_v2'}),
    );
    if (resp.statusCode != 200) {
      throw Exception('Cloud API error ${resp.statusCode}: ${resp.body}');
    }
    final data = jsonDecode(resp.body) as Map<String, dynamic>;
    final list = (data['spots'] as List<dynamic>? ?? []);
    return list.map((e) => CastSpot.fromJson(e as Map<String, dynamic>)).toList();
  }

  /// Offline On-Device Mode: runs bundled HydroNet v7 FP32 ONNX (4-ch) + absolute PHABSIM suitability (alpha=0.85).
  Future<List<CastSpot>> analyzeOfflineTensor({
    required Float32List inputChw4,
    required int height,
    required int width,
    required String speciesKey,
    double fps = 30.0,
    double metersPerPixel = 0.015,
    double surfaceVelocityCoeff = 0.85,
    double driftTimeS = 1.5,
    int topK = 3,
  }) async {
    final out = await onnxService.refineFlowTensor(inputChw4, height, width);
    final prof = kSpeciesProfiles.firstWhere(
      (p) => p.key == speciesKey,
      orElse: () => kSpeciesProfiles.first,
    );
    final planeSize = height * width;
    final scaleMs = fps * metersPerPixel;
    final pxPerM = 1.0 / max(metersPerPixel, 1e-6);

    final scores = Float32List(planeSize);
    for (int i = 0; i < planeSize; i++) {
      final uMs = out[i] * scaleMs;
      final vMs = out[planeSize + i] * scaleMs;
      final conf = out[2 * planeSize + i].clamp(0.0, 1.0);
      final vSurf = sqrt(uMs * uMs + vMs * vMs);
      final vMean = vSurf * surfaceVelocityCoeff;
      // Absolute [0, 100] PHABSIM HSI (cross-reach comparable, no per-frame max normalization)
      scores[i] = (100.0 * prof.speedSuitability(vMean) * (0.55 + 0.45 * conf)).clamp(0.0, 100.0);
    }

    final spots = <CastSpot>[];
    final suppressed = List<bool>.filled(planeSize, false);
    for (int rank = 1; rank <= topK; rank++) {
      int bestIdx = -1;
      double bestVal = -1.0;
      for (int y = 8; y < height - 8; y++) {
        for (int x = 8; x < width - 8; x++) {
          final idx = y * width + x;
          if (!suppressed[idx] && scores[idx] > bestVal) {
            bestVal = scores[idx];
            bestIdx = idx;
          }
        }
      }
      if (bestIdx < 0 || bestVal < 15.0) break;
      final y = bestIdx ~/ width;
      final x = bestIdx % width;
      final uMs = out[bestIdx] * scaleMs;
      final vMs = out[planeSize + bestIdx] * scaleMs;
      final spd = sqrt(uMs * uMs + vMs * vMs);
      final castX = (x - uMs * driftTimeS * pxPerM).round().clamp(4, width - 5);
      final castY = (y - vMs * driftTimeS * pxPerM).round().clamp(4, height - 5);

      spots.add(CastSpot(
        rank: rank,
        targetX: x,
        targetY: y,
        castX: castX,
        castY: castY,
        hsiScore: double.parse(bestVal.toStringAsFixed(1)),
        localSpeedMs: double.parse(spd.toStringAsFixed(3)),
      ));

      for (int yy = max(0, y - 32); yy < min(height, y + 32); yy++) {
        for (int xx = max(0, x - 32); xx < min(width, x + 32); xx++) {
          if ((xx - x) * (xx - x) + (yy - y) * (yy - y) <= 32 * 32) {
            suppressed[yy * width + xx] = true;
          }
        }
      }
    }
    return spots;
  }

  /// UI Demo Preview fallback when no live camera tensor is passed.
  Future<List<CastSpot>> analyzeSampleStream(String speciesKey) async {
    await Future<void>.delayed(const Duration(milliseconds: 120));
    if (speciesKey == 'snakehead_bass') {
      return const [
        CastSpot(rank: 1, targetX: 212, targetY: 138, castX: 196, castY: 135, hsiScore: 95.4, localSpeedMs: 0.12),
        CastSpot(rank: 2, targetX: 334, targetY: 214, castX: 318, castY: 210, hsiScore: 91.2, localSpeedMs: 0.16),
      ];
    }
    return const [
      CastSpot(rank: 1, targetX: 224, targetY: 126, castX: 194, castY: 122, hsiScore: 98.1, localSpeedMs: 0.26),
      CastSpot(rank: 2, targetX: 342, targetY: 205, castX: 310, castY: 198, hsiScore: 93.7, localSpeedMs: 0.31),
      CastSpot(rank: 3, targetX: 230, targetY: 162, castX: 202, castY: 165, hsiScore: 88.5, localSpeedMs: 0.22),
    ];
  }
}
