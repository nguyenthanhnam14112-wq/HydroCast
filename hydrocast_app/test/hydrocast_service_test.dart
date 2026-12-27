import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:hydrocast_app/services/hydrocast_service.dart';
import 'package:hydrocast_app/services/onnx_flow_service.dart';

void main() {
  test('CastSpot.fromJson parses API spot payload accurately', () {
    final spot = CastSpot.fromJson({
      'rank': 1,
      'target_x': 210,
      'target_y': 140,
      'cast_x': 185,
      'cast_y': 136,
      'hsi_score': 94.2,
      'local_speed_ms': 0.24,
    });
    expect(spot.rank, 1);
    expect(spot.targetX, 210);
    expect(spot.targetY, 140);
    expect(spot.castX, 185);
    expect(spot.castY, 136);
    expect(spot.hsiScore, closeTo(94.2, 1e-6));
    expect(spot.localSpeedMs, closeTo(0.24, 1e-6));
  });

  test('HydroCastService.analyzeSampleStream returns species-specific spots', () async {
    final svc = HydroCastService();
    final troutSpots = await svc.analyzeSampleStream('stream_trout');
    final bassSpots = await svc.analyzeSampleStream('snakehead_bass');
    expect(troutSpots.length, 3);
    expect(bassSpots.length, 2);
    expect(bassSpots.first.localSpeedMs, lessThan(troutSpots.first.localSpeedMs));
  });

  test('OnnxFlowService.refineFlowTensor validates dimensions and tensor length', () async {
    final onnx = OnnxFlowService();
    await expectLater(
      () => onnx.refineFlowTensor(Float32List(4 * 10 * 16), 10, 16),
      throwsA(isA<ArgumentError>()),
    );
    await expectLater(
      () => onnx.refineFlowTensor(Float32List(100), 16, 16),
      throwsA(isA<ArgumentError>()),
    );
  });
}
