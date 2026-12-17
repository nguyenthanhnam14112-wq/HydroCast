import 'package:flutter/material.dart';
import 'models/habitat_profile.dart';
import 'services/hydrocast_service.dart';

void main() {
  runApp(const HydroCastApp());
}

class HydroCastApp extends StatelessWidget {
  const HydroCastApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'HydroCast',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        brightness: Brightness.dark,
        colorSchemeSeed: Colors.cyanAccent,
        useMaterial3: true,
      ),
      home: const HydroCastHomePage(),
    );
  }
}

class HydroCastHomePage extends StatefulWidget {
  const HydroCastHomePage({super.key});

  @override
  State<HydroCastHomePage> createState() => _HydroCastHomePageState();
}

class _HydroCastHomePageState extends State<HydroCastHomePage> {
  final HydroCastService _service = HydroCastService();
  String _selectedSpecies = kSpeciesProfiles.first.key;
  List<CastSpot> _spots = const [];
  bool _loading = false;

  @override
  void dispose() {
    _service.onnxService.dispose();
    super.dispose();
  }

  Future<void> _runAnalysis() async {
    setState(() => _loading = true);
    final res = await _service.analyzeSampleStream(_selectedSpecies);
    if (mounted) {
      setState(() {
        _spots = res;
        _loading = false;
      });
    }
  }

  @override
  void initState() {
    super.initState();
    _runAnalysis();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('HydroCast — Eddy & Seam Finder')),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            DropdownButtonFormField<String>(
              value: _selectedSpecies,
              decoration: const InputDecoration(
                labelText: 'Target Species Hydraulic Profile',
                border: OutlineInputBorder(),
              ),
              items: kSpeciesProfiles
                  .map((p) => DropdownMenuItem(value: p.key, child: Text(p.displayName)))
                  .toList(),
              onChanged: (val) {
                if (val != null) {
                  setState(() => _selectedSpecies = val);
                  _runAnalysis();
                }
              },
            ),
            const SizedBox(height: 16),
            ElevatedButton.icon(
              onPressed: _loading ? null : _runAnalysis,
              icon: const Icon(Icons.waves),
              label: Text(_loading ? 'Computing Optical Flow...' : 'Analyze Stream Video'),
            ),
            const SizedBox(height: 12),
            Text(
              'PHABSIM Reference: ${kSpeciesProfiles.firstWhere((p) => p.key == _selectedSpecies).citation}\n'
              'Note: Hydraulic microhabitat proxy; live fish-catch CPUE fieldwork not yet performed.',
              style: Theme.of(context).textTheme.bodySmall,
            ),
            const SizedBox(height: 12),
            Expanded(
              child: ListView.builder(
                itemCount: _spots.length,
                itemBuilder: (context, idx) {
                  final s = _spots[idx];
                  return Card(
                    child: ListTile(
                      leading: CircleAvatar(child: Text('#${s.rank}')),
                      title: Text('HSI ${s.hsiScore.toStringAsFixed(1)} / 100  (${s.localSpeedMs} m/s)'),
                      subtitle: Text('Target (${s.targetX}, ${s.targetY}) <- Cast (${s.castX}, ${s.castY})'),
                    ),
                  );
                },
              ),
            ),
          ],
        ),
      ),
    );
  }
}
