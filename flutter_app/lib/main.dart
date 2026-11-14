import 'dart:async';
import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_mlkit_pose_detection/google_mlkit_pose_detection.dart';

import 'formup_analyzer.dart';
import 'yuv420_converter.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await SystemChrome.setPreferredOrientations([DeviceOrientation.portraitUp]);
  runApp(const FormUpApp());
}

class FormUpApp extends StatelessWidget {
  const FormUpApp({super.key});

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'FormUp',
    debugShowCheckedModeBanner: false,
    theme: ThemeData(
      brightness: Brightness.dark,
      scaffoldBackgroundColor: const Color(0xFF101313),
      colorScheme: ColorScheme.fromSeed(
        seedColor: const Color(0xFFB4F266),
        brightness: Brightness.dark,
      ),
      useMaterial3: true,
    ),
    home: const FormUpHomePage(),
  );
}

class FormUpHomePage extends StatefulWidget {
  const FormUpHomePage({super.key});

  @override
  State<FormUpHomePage> createState() => _FormUpHomePageState();
}

class _FormUpHomePageState extends State<FormUpHomePage> {
  CameraController? _camera;
  PoseDetector? _poseDetector;
  FormUpAnalyzer? _analyzer;
  FormUpResult? _result;
  List<CameraDescription> _cameras = [];
  int _cameraIndex = 0;
  bool _loading = true;
  bool _processingFrame = false;
  bool _switchingCamera = false;
  bool _personDetected = false;
  String? _error;

  @override
  void initState() {
    super.initState();
    unawaited(_initialize());
  }

  Future<void> _initialize() async {
    try {
      _analyzer ??= await FormUpAnalyzer.load();
      _poseDetector ??= PoseDetector(
        options: PoseDetectorOptions(
          mode: PoseDetectionMode.stream,
          model: PoseDetectionModel.base,
        ),
      );
      _cameras = await availableCameras();
      if (_cameras.isEmpty) {
        throw StateError('Nenhuma câmera foi encontrada neste aparelho.');
      }
      _cameraIndex = _cameras.indexWhere(
        (description) => description.lensDirection == CameraLensDirection.back,
      );
      if (_cameraIndex < 0) _cameraIndex = 0;
      await _openCamera(_cameras[_cameraIndex]);
      if (!mounted) return;
      setState(() {
        _loading = false;
        _error = null;
      });
    } catch (error) {
      await _releaseResources();
      if (mounted) {
        setState(() {
          _loading = false;
          _error = 'Não foi possível iniciar a câmera ou os modelos: $error';
        });
      }
    }
  }

  Future<void> _openCamera(CameraDescription description) async {
    final controller = CameraController(
      description,
      ResolutionPreset.medium,
      enableAudio: false,
      imageFormatGroup: ImageFormatGroup.yuv420,
    );
    _camera = controller;
    await controller.initialize();
    await controller.startImageStream(_onCameraImage);
  }

  Future<void> _switchCamera() async {
    if (_switchingCamera || _cameras.length < 2 || _camera == null) return;

    setState(() {
      _switchingCamera = true;
      _loading = true;
      _error = null;
    });

    try {
      await _stopImageStream();
      while (_processingFrame) {
        await Future<void>.delayed(const Duration(milliseconds: 20));
      }

      final previousCamera = _camera;
      _camera = null;
      await previousCamera?.dispose();
      _analyzer?.resetSequence();
      _cameraIndex = (_cameraIndex + 1) % _cameras.length;
      await _openCamera(_cameras[_cameraIndex]);

      if (!mounted) return;
      setState(() {
        _loading = false;
        _switchingCamera = false;
        _personDetected = false;
        _result = null;
      });
    } catch (error) {
      final failedCamera = _camera;
      _camera = null;
      await failedCamera?.dispose();
      if (mounted) {
        setState(() {
          _loading = false;
          _switchingCamera = false;
          _personDetected = false;
          _result = null;
          _error = 'Não foi possível trocar a câmera: $error';
        });
      }
    }
  }

  Future<void> _onCameraImage(CameraImage image) async {
    if (_switchingCamera ||
        _processingFrame ||
        _camera == null ||
        _poseDetector == null) {
      return;
    }
    _processingFrame = true;
    try {
      final input = _toInputImage(image);
      if (input == null) return;
      final poses = await _poseDetector!.processImage(input);
      if (!mounted) return;
      if (poses.isEmpty) {
        _analyzer!.resetSequence();
        if (_personDetected || _result != null) {
          setState(() {
            _personDetected = false;
            _result = null;
          });
        }
        return;
      }

      final pose = poses.first;
      final result = _analyzer!.addPose(
        pose,
        image.width.toDouble(),
        image.height.toDouble(),
      );
      if (!_personDetected || result != null) {
        setState(() {
          _personDetected = true;
          if (result != null) _result = result;
        });
      }
    } catch (error, stackTrace) {
      FlutterError.reportError(
        FlutterErrorDetails(
          exception: error,
          stack: stackTrace,
          library: 'FormUp camera stream',
        ),
      );
      await _stopImageStream();
      if (mounted) {
        setState(() {
          _error = 'Falha ao analisar a imagem da câmera: $error';
        });
      }
    } finally {
      _processingFrame = false;
    }
  }

  InputImage? _toInputImage(CameraImage image) {
    final controller = _camera!;
    if (Platform.isAndroid) {
      final rotation = InputImageRotationValue.fromRawValue(
        controller.description.sensorOrientation,
      );
      if (rotation == null || image.format.group != ImageFormatGroup.yuv420) {
        return null;
      }
      return InputImage.fromBytes(
        bytes: yuv420ToNv21(
          width: image.width,
          height: image.height,
          planes: image.planes.map((plane) => plane.bytes).toList(),
          bytesPerRow: image.planes.map((plane) => plane.bytesPerRow).toList(),
          bytesPerPixel:
              image.planes.map((plane) => plane.bytesPerPixel ?? 1).toList(),
        ),
        metadata: InputImageMetadata(
          size: Size(image.width.toDouble(), image.height.toDouble()),
          rotation: rotation,
          format: InputImageFormat.nv21,
          bytesPerRow: image.width,
        ),
      );
    }
    return null;
  }

  Future<void> _stopImageStream() async {
    final camera = _camera;
    if (camera != null && camera.value.isStreamingImages) {
      await camera.stopImageStream();
    }
  }

  Future<void> _releaseResources() async {
    await _stopImageStream();
    await _camera?.dispose();
    _camera = null;
    await _poseDetector?.close();
    _poseDetector = null;
    _analyzer?.close();
    _analyzer = null;
  }

  @override
  void dispose() {
    unawaited(_releaseResources());
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final camera = _camera;
    return Scaffold(
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(20, 12, 20, 24),
          children: [
            const _Header(),
            const SizedBox(height: 22),
            _CameraPanel(
              camera: camera,
              loading: _loading,
              error: _error,
              onRetry: _initialize,
              onSwitchCamera: _switchCamera,
              canSwitchCamera: _cameras.length > 1,
              switchingCamera: _switchingCamera,
            ),
            const SizedBox(height: 18),
            _DetectionCard(
              result: _result,
              personDetected: _personDetected,
              loading: _loading,
            ),
            const SizedBox(height: 14),
            _DetailsCard(result: _result),
            const SizedBox(height: 16),
            const Text(
              'Enquadramento recomendado',
              style: TextStyle(fontWeight: FontWeight.w700, fontSize: 15),
            ),
            const SizedBox(height: 6),
            Text(
              'Apoie o celular, mantenha o corpo inteiro visível e use uma '
              'visão lateral para melhorar a leitura da postura.',
              style: TextStyle(color: Colors.white.withValues(alpha: 0.65)),
            ),
            const SizedBox(height: 12),
            Text(
              'Análise no aparelho · Vídeo não gravado',
              textAlign: TextAlign.center,
              style: TextStyle(
                color: Colors.white.withValues(alpha: 0.45),
                fontSize: 12,
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _Header extends StatelessWidget {
  const _Header();

  @override
  Widget build(BuildContext context) => Row(
    children: [
      Container(
        width: 42,
        height: 42,
        decoration: BoxDecoration(
          color: const Color(0xFFB4F266).withValues(alpha: 0.13),
          borderRadius: BorderRadius.circular(14),
        ),
        child: const Icon(Icons.fitness_center, color: Color(0xFFB4F266)),
      ),
      const SizedBox(width: 12),
      const Expanded(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              'FORMUP',
              style: TextStyle(
                fontWeight: FontWeight.w900,
                letterSpacing: 1.8,
                fontSize: 17,
              ),
            ),
            Text(
              'ANÁLISE DE DEADLIFT',
              style: TextStyle(
                color: Colors.white60,
                fontSize: 10,
                letterSpacing: 1.4,
              ),
            ),
          ],
        ),
      ),
      const Icon(Icons.circle, color: Color(0xFFB4F266), size: 9),
      const SizedBox(width: 6),
      const Text('AO VIVO', style: TextStyle(fontSize: 11)),
    ],
  );
}

class _CameraPanel extends StatelessWidget {
  const _CameraPanel({
    required this.camera,
    required this.loading,
    required this.error,
    required this.onRetry,
    required this.onSwitchCamera,
    required this.canSwitchCamera,
    required this.switchingCamera,
  });

  final CameraController? camera;
  final bool loading;
  final String? error;
  final Future<void> Function() onRetry;
  final Future<void> Function() onSwitchCamera;
  final bool canSwitchCamera;
  final bool switchingCamera;

  @override
  Widget build(BuildContext context) {
    final ready = camera?.value.isInitialized ?? false;
    return ClipRRect(
      borderRadius: BorderRadius.circular(24),
      child: AspectRatio(
        aspectRatio: ready ? camera!.value.aspectRatio : 0.85,
        child: Stack(
          fit: StackFit.expand,
          children: [
            if (ready)
              CameraPreview(camera!)
            else
              Container(
                color: const Color(0xFF202525),
                child: Center(
                  child:
                      loading
                          ? const CircularProgressIndicator(
                            color: Color(0xFFB4F266),
                          )
                          : const Icon(
                            Icons.videocam_off_outlined,
                            size: 48,
                            color: Colors.white54,
                          ),
                ),
              ),
            Positioned(
              top: 14,
              left: 14,
              child: _CameraTag(
                icon: Icons.accessibility_new,
                text: loading ? 'PREPARANDO' : 'CORPO INTEIRO',
              ),
            ),
            if (canSwitchCamera && error == null)
              Positioned(
                top: 10,
                right: 10,
                child: IconButton.filledTonal(
                  tooltip: 'Alternar câmera',
                  onPressed:
                      loading || switchingCamera
                          ? null
                          : () => unawaited(onSwitchCamera()),
                  icon:
                      switchingCamera
                          ? const SizedBox(
                            width: 20,
                            height: 20,
                            child: CircularProgressIndicator(strokeWidth: 2),
                          )
                          : const Icon(Icons.flip_camera_android),
                ),
              ),
            if (error != null)
              Positioned.fill(
                child: ColoredBox(
                  color: Colors.black87,
                  child: Padding(
                    padding: const EdgeInsets.all(20),
                    child: Column(
                      mainAxisAlignment: MainAxisAlignment.center,
                      children: [
                        Text(error!, textAlign: TextAlign.center),
                        const SizedBox(height: 14),
                        FilledButton(
                          onPressed: () => unawaited(onRetry()),
                          child: const Text('Tentar novamente'),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }
}

class _CameraTag extends StatelessWidget {
  const _CameraTag({required this.icon, required this.text});

  final IconData icon;
  final String text;

  @override
  Widget build(BuildContext context) => DecoratedBox(
    decoration: BoxDecoration(
      color: Colors.black.withValues(alpha: 0.58),
      borderRadius: BorderRadius.circular(20),
    ),
    child: Padding(
      padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 8),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(icon, size: 15, color: const Color(0xFFB4F266)),
          const SizedBox(width: 6),
          Text(
            text,
            style: const TextStyle(fontSize: 10, fontWeight: FontWeight.w700),
          ),
        ],
      ),
    ),
  );
}

class _DetectionCard extends StatelessWidget {
  const _DetectionCard({
    required this.result,
    required this.personDetected,
    required this.loading,
  });

  final FormUpResult? result;
  final bool personDetected;
  final bool loading;

  @override
  Widget build(BuildContext context) {
    final positive = result?.isDeadlift ?? false;
    final uncertain = result?.label == 'uncertain';
    final accent =
        positive
            ? const Color(0xFFB4F266)
            : uncertain
            ? const Color(0xFFFFC857)
            : const Color(0xFFFF6B6B);
    final title =
        loading
            ? 'Carregando modelos'
            : !personDetected
            ? 'Posicione-se diante da câmera'
            : result == null
            ? 'Analisando movimento...'
            : positive
            ? 'É um deadlift'
            : uncertain
            ? 'Movimento inconclusivo'
            : 'Não é um deadlift';

    return Container(
      padding: const EdgeInsets.all(18),
      decoration: BoxDecoration(
        color: const Color(0xFF1B2020),
        borderRadius: BorderRadius.circular(22),
        border: Border.all(color: accent.withValues(alpha: 0.28)),
      ),
      child: Row(
        children: [
          Container(
            width: 48,
            height: 48,
            decoration: BoxDecoration(
              color: accent.withValues(alpha: 0.13),
              borderRadius: BorderRadius.circular(16),
            ),
            child: Icon(
              positive
                  ? Icons.check_rounded
                  : uncertain
                  ? Icons.help_outline
                  : Icons.close_rounded,
              color: accent,
              size: 28,
            ),
          ),
          const SizedBox(width: 14),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  title,
                  style: const TextStyle(
                    fontSize: 17,
                    fontWeight: FontWeight.w800,
                  ),
                ),
                const SizedBox(height: 3),
                Text(
                  result == null
                      ? 'Aguardando sequência de poses'
                      : 'Confiança ${(result!.confidence * 100).round()}%',
                  style: const TextStyle(color: Colors.white60, fontSize: 12),
                ),
              ],
            ),
          ),
          if (result != null)
            Text(
              '${(result!.confidence * 100).round()}%',
              style: TextStyle(
                color: accent,
                fontWeight: FontWeight.w800,
                fontSize: 16,
              ),
            ),
        ],
      ),
    );
  }
}

class _DetailsCard extends StatelessWidget {
  const _DetailsCard({required this.result});

  final FormUpResult? result;

  @override
  Widget build(BuildContext context) {
    final isDeadlift = result?.isDeadlift ?? false;
    return Container(
      padding: const EdgeInsets.symmetric(vertical: 17, horizontal: 18),
      decoration: BoxDecoration(
        color: const Color(0xFF1B2020),
        borderRadius: BorderRadius.circular(22),
      ),
      child: Column(
        children: [
          Row(
            children: [
              Expanded(
                child: _Metric(
                  label: 'REPETIÇÕES',
                  value: isDeadlift ? '${result!.repetitions}' : '--',
                ),
              ),
              Container(width: 1, height: 42, color: Colors.white12),
              Expanded(
                child: _Metric(
                  label: 'VARIAÇÃO',
                  value: isDeadlift ? _variantName(result!.variant) : '--',
                ),
              ),
            ],
          ),
          const SizedBox(height: 14),
          Container(height: 1, color: Colors.white10),
          const SizedBox(height: 13),
          Row(
            children: [
              Icon(
                isDeadlift
                    ? Icons.tips_and_updates_outlined
                    : Icons.info_outline,
                size: 17,
                color: isDeadlift ? const Color(0xFFB4F266) : Colors.white54,
              ),
              const SizedBox(width: 9),
              Expanded(
                child: Text(
                  isDeadlift
                      ? result!.feedback
                      : 'O feedback de postura aparece durante o deadlift.',
                  style: const TextStyle(fontSize: 12, color: Colors.white70),
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }
}

class _Metric extends StatelessWidget {
  const _Metric({required this.label, required this.value});

  final String label;
  final String value;

  @override
  Widget build(BuildContext context) => Column(
    children: [
      Text(
        label,
        style: const TextStyle(
          fontSize: 9,
          letterSpacing: 1.3,
          color: Colors.white54,
        ),
      ),
      const SizedBox(height: 5),
      Text(
        value,
        style: const TextStyle(fontWeight: FontWeight.w800, fontSize: 17),
      ),
    ],
  );
}

String _variantName(DeadliftVariant variant) => switch (variant) {
  DeadliftVariant.conventional => 'Convencional',
  DeadliftVariant.sumo => 'Sumô',
  DeadliftVariant.romanian => 'Romeno',
};
