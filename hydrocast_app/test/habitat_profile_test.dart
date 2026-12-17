import 'package:flutter_test/flutter_test.dart';
import 'package:hydrocast_app/models/habitat_profile.dart';

void main() {
  test('PHABSIM species ideal speeds yield suitability 1.0 and decay at extremes', () {
    for (final profile in kSpeciesProfiles) {
      expect(profile.speedSuitability(profile.idealSpeedMs), closeTo(1.0, 1e-6));
      expect(profile.speedSuitability(2.5), lessThan(0.05));
    }
    final carp = kSpeciesProfiles.firstWhere((p) => p.key == 'river_carp');
    expect(carp.speedSuitability(0.05), closeTo(0.0, 1e-6));
    expect(carp.speedSuitability(0.40), closeTo(1.0, 1e-6));
    expect(carp.speedSuitability(1.10), closeTo(0.0, 1e-6));
  });
}
