class SpeciesProfile {
  final String key;
  final String displayName;
  final double idealSpeedMs;
  final double speedSigmaMs;
  final List<double> phabsimKnotsMs;
  final List<double> phabsimSi;
  final String citation;

  const SpeciesProfile({
    required this.key,
    required this.displayName,
    required this.idealSpeedMs,
    required this.speedSigmaMs,
    required this.phabsimKnotsMs,
    required this.phabsimSi,
    required this.citation,
  });

  /// Piecewise-linear PHABSIM / USFWS empirical velocity suitability index in [0, 1].
  double speedSuitability(double speedMs) {
    if (speedMs <= phabsimKnotsMs.first) return phabsimSi.first;
    if (speedMs >= phabsimKnotsMs.last) return phabsimSi.last;
    for (int i = 0; i < phabsimKnotsMs.length - 1; i++) {
      final x0 = phabsimKnotsMs[i];
      final x1 = phabsimKnotsMs[i + 1];
      if (speedMs >= x0 && speedMs <= x1) {
        final t = (speedMs - x0) / (x1 - x0);
        return phabsimSi[i] + t * (phabsimSi[i + 1] - phabsimSi[i]);
      }
    }
    return 0.0;
  }
}

const List<SpeciesProfile> kSpeciesProfiles = [
  SpeciesProfile(
    key: 'stream_trout',
    displayName: 'Brown Trout / Suoi chay xiet (Raleigh 1986 HSC)',
    idealSpeedMs: 0.1524,
    speedSigmaMs: 0.20,
    phabsimKnotsMs: [0.0, 0.03048, 0.1524, 0.3048, 0.4572, 0.73152, 0.94488, 1.524, 1.8288, 30.48],
    phabsimSi: [0.21, 0.70, 1.00, 0.69, 0.50, 0.20, 0.03, 0.03, 0.00, 0.00],
    citation: 'Raleigh, Zuckerman & Nelson (1986), USFWS Biol. Rep. 82(10.124), Fig. 5',
  ),
  SpeciesProfile(
    key: 'rainbow_trout',
    displayName: 'Rainbow Trout (WDFW 2022 HSC, n=638)',
    idealSpeedMs: 0.3048,
    speedSigmaMs: 0.18,
    phabsimKnotsMs: [0.0, 0.10668, 0.28956, 0.32004, 0.35052, 0.44196, 0.47244, 1.524, 30.1752],
    phabsimSi: [0.30, 0.66, 1.00, 1.00, 0.96, 0.57, 0.52, 0.00, 0.00],
    citation: 'WDFW & WA Dept. of Ecology (2022), Pub. 04-11-007, Fig. 11a (n=638)',
  ),
  SpeciesProfile(
    key: 'snakehead_bass',
    displayName: 'Snakehead / Bass (Ca loc / Vuoc — Stuber 1982 HSC)',
    idealSpeedMs: 0.06,
    speedSigmaMs: 0.14,
    phabsimKnotsMs: [0.00, 0.06, 0.15, 0.25, 0.40, 0.60, 0.85],
    phabsimSi: [0.80, 1.00, 0.95, 0.65, 0.25, 0.05, 0.00],
    citation: 'Stuber et al. (1982), USFWS FWS/OBS-82/10.16',
  ),
  SpeciesProfile(
    key: 'river_carp',
    displayName: 'Common Carp (Ca chep — Yu et al. 2023 HSC)',
    idealSpeedMs: 0.40,
    speedSigmaMs: 0.20,
    phabsimKnotsMs: [0.0, 0.1, 0.2, 0.6, 1.1, 10.0],
    phabsimSi: [0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
    citation: 'Yu et al. (2023), Water 15(15):2751, DOI 10.3390/w15152751',
  ),
];
