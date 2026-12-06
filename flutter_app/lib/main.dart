import 'dart:async';
import 'dart:io';
import 'dart:ui' as ui;

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_mlkit_pose_detection/google_mlkit_pose_detection.dart';
import 'package:video_player/video_player.dart';
import 'package:video_thumbnail/video_thumbnail.dart' as video_thumbnail;

import 'formup_analyzer.dart';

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
  VideoPlayerController? _videoPlayer;
  XFile? _recordedVideo;
  PoseDetector? _poseDetector;
  FormUpAnalyzer? _analyzer;
  FormUpResult? _result;
  List<CameraDescription> _cameras = [];
  int _cameraIndex = 0;
  bool _loading = true;
  bool _recordingVideo = false;
  bool _analyzingRecording = false;
  bool _switchingCamera = false;
  bool _personDetected = false;
  bool _analysisComplete = false;
  int _analysisProgress = 0;
  String? _error;
  String? _analysisError;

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
          mode: PoseDetectionMode.single,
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
    );
    _camera = controller;
    await controller.initialize();
  }

  Future<void> _switchCamera() async {
    if (_switchingCamera ||
        _recordingVideo ||
        _analyzingRecording ||
        _cameras.length < 2 ||
        _camera == null) {
      return;
    }

    setState(() {
      _switchingCamera = true;
      _loading = true;
      _error = null;
    });

    try {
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

  Future<void> _startRecording() async {
    final camera = _camera;
    if (_recordingVideo || _analyzingRecording || camera == null) {
      return;
    }

    try {
      await _clearRecording();
      _analyzer!.resetSession();
      await camera.startVideoRecording();
      if (!mounted) return;
      setState(() {
        _recordingVideo = true;
        _analysisComplete = false;
        _analysisProgress = 0;
        _personDetected = false;
        _result = null;
        _analysisError = null;
      });
    } catch (error, stackTrace) {
      FlutterError.reportError(
        FlutterErrorDetails(
          exception: error,
          stack: stackTrace,
          library: 'FormUp video recording',
        ),
      );
      if (mounted) {
        setState(() {
          _analysisError = 'Não foi possível iniciar a gravação: $error';
        });
      }
    }
  }

  Future<void> _stopRecording() async {
    final camera = _camera;
    if (!_recordingVideo || camera == null) return;

    try {
      final recording = await camera.stopVideoRecording();
      if (!mounted) return;
      setState(() {
        _recordingVideo = false;
        _recordedVideo = recording;
        _analyzingRecording = true;
        _analysisProgress = 0;
        _analysisError = null;
      });

      final player = VideoPlayerController.file(File(recording.path));
      _videoPlayer = player;
      await player.initialize();
      if (!mounted) return;
      setState(() {});
      await _analyzeRecording(recording.path, player.value.duration);
    } catch (error, stackTrace) {
      FlutterError.reportError(
        FlutterErrorDetails(
          exception: error,
          stack: stackTrace,
          library: 'FormUp recording analysis',
        ),
      );
      if (mounted) {
        setState(() {
          _recordingVideo = false;
          _analyzingRecording = false;
          _analysisError = 'Não foi possível analisar a gravação: $error';
        });
      }
    }
  }

  Future<void> _analyzeRecording(String videoPath, Duration duration) async {
    final durationMs = duration.inMilliseconds;
    if (durationMs <= 0) {
      throw StateError('A gravação não contém quadros para analisar.');
    }

    _analyzer!.resetSession();
    var personDetected = false;
    FormUpResult? result;
    const frameIntervalMs = 100;

    for (var timeMs = 0; timeMs < durationMs; timeMs += frameIntervalMs) {
      if (!mounted) return;
      final framePath = await video_thumbnail.VideoThumbnail.thumbnailFile(
        video: videoPath,
        thumbnailPath: '$videoPath.frame-$timeMs.jpg',
        imageFormat: video_thumbnail.ImageFormat.JPEG,
        maxWidth: 640,
        maxHeight: 480,
        timeMs: timeMs,
        quality: 85,
      );
      if (framePath == null) {
        throw StateError('Não foi possível extrair um quadro do vídeo.');
      }

      final frameFile = File(framePath);
      try {
        if (!mounted) return;
        final codec = await ui.instantiateImageCodec(
          await frameFile.readAsBytes(),
        );
        try {
          final frame = await codec.getNextFrame();
          try {
            final poses = await _poseDetector!.processImage(
              InputImage.fromFilePath(framePath),
            );
            if (!mounted) return;
            if (poses.isEmpty) {
              _analyzer!.resetSequence();
            } else {
              personDetected = true;
              result =
                  _analyzer!.addPose(
                    poses.first,
                    frame.image.width.toDouble(),
                    frame.image.height.toDouble(),
                  ) ??
                  result;
            }
          } finally {
            frame.image.dispose();
          }
        } finally {
          codec.dispose();
        }
      } finally {
        if (await frameFile.exists()) await frameFile.delete();
      }

      final progress =
          ((timeMs + frameIntervalMs) * 100 ~/ durationMs)
              .clamp(0, 100)
              .toInt();
      if (progress > _analysisProgress && mounted) {
        setState(() => _analysisProgress = progress);
      }
    }

    if (mounted) {
      setState(() {
        _personDetected = personDetected;
        _result = result;
        _analysisComplete = true;
        _analyzingRecording = false;
        _analysisProgress = 100;
      });
    }
  }

  Future<void> _clearRecording() async {
    final player = _videoPlayer;
    _videoPlayer = null;
    await player?.dispose();
    final recording = _recordedVideo;
    _recordedVideo = null;
    if (recording != null) {
      final file = File(recording.path);
      if (await file.exists()) await file.delete();
    }
  }

  Future<void> _releaseResources() async {
    await _videoPlayer?.dispose();
    _videoPlayer = null;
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
            _Header(
              recording: _recordingVideo,
              analyzing: _analyzingRecording,
              hasRecording: _recordedVideo != null,
            ),
            const SizedBox(height: 22),
            _CameraPanel(
              camera: camera,
              videoPlayer: _videoPlayer,
              loading: _loading,
              error: _error,
              onRetry: _initialize,
              onSwitchCamera: _switchCamera,
              canSwitchCamera:
                  _cameras.length > 1 &&
                  !_recordingVideo &&
                  !_analyzingRecording &&
                  _recordedVideo == null,
              switchingCamera: _switchingCamera,
            ),
            const SizedBox(height: 18),
            _RecordingControls(
              recording: _recordingVideo,
              analyzing: _analyzingRecording,
              analysisProgress: _analysisProgress,
              hasRecording: _recordedVideo != null,
              onStartRecording: _startRecording,
              onStopRecording: _stopRecording,
            ),
            const SizedBox(height: 18),
            _DetectionCard(
              result: _result,
              personDetected: _personDetected,
              loading: _loading,
              recording: _recordingVideo,
              analyzing: _analyzingRecording,
              analysisComplete: _analysisComplete,
              analysisError: _analysisError,
            ),
            const SizedBox(height: 14),
            _DetailsCard(result: _result, analysisComplete: _analysisComplete),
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
              'Análise no aparelho · Vídeo mantido neste dispositivo',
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
  const _Header({
    required this.recording,
    required this.analyzing,
    required this.hasRecording,
  });

  final bool recording;
  final bool analyzing;
  final bool hasRecording;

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
      Icon(
        Icons.circle,
        color: recording ? const Color(0xFFFF6B6B) : const Color(0xFFB4F266),
        size: 9,
      ),
      const SizedBox(width: 6),
      Text(
        recording
            ? 'GRAVANDO'
            : analyzing
            ? 'ANALISANDO'
            : hasRecording
            ? 'REPRODUÇÃO'
            : 'PRONTO',
        style: const TextStyle(fontSize: 11),
      ),
    ],
  );
}

class _CameraPanel extends StatelessWidget {
  const _CameraPanel({
    required this.camera,
    required this.videoPlayer,
    required this.loading,
    required this.error,
    required this.onRetry,
    required this.onSwitchCamera,
    required this.canSwitchCamera,
    required this.switchingCamera,
  });

  final CameraController? camera;
  final VideoPlayerController? videoPlayer;
  final bool loading;
  final String? error;
  final Future<void> Function() onRetry;
  final Future<void> Function() onSwitchCamera;
  final bool canSwitchCamera;
  final bool switchingCamera;

  @override
  Widget build(BuildContext context) {
    final ready = camera?.value.isInitialized ?? false;
    final playerReady = videoPlayer?.value.isInitialized ?? false;
    return ClipRRect(
      borderRadius: BorderRadius.circular(24),
      child: AspectRatio(
        aspectRatio:
            playerReady
                ? videoPlayer!.value.aspectRatio
                : ready
                ? camera!.value.aspectRatio
                : 0.85,
        child: Stack(
          fit: StackFit.expand,
          children: [
            if (playerReady)
              _VideoPlayback(controller: videoPlayer!)
            else if (ready)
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
                text:
                    playerReady
                        ? 'SUA EXECUÇÃO'
                        : loading
                        ? 'PREPARANDO'
                        : 'CÂMERA PRONTA',
              ),
            ),
            if (canSwitchCamera && error == null && !playerReady)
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

class _VideoPlayback extends StatelessWidget {
  const _VideoPlayback({required this.controller});

  final VideoPlayerController controller;

  @override
  Widget build(BuildContext context) => Stack(
    fit: StackFit.expand,
    children: [
      VideoPlayer(controller),
      Align(
        alignment: Alignment.bottomCenter,
        child: ColoredBox(
          color: Colors.black54,
          child: Row(
            children: [
              ValueListenableBuilder<VideoPlayerValue>(
                valueListenable: controller,
                builder:
                    (context, value, child) => IconButton(
                      tooltip: value.isPlaying ? 'Pausar' : 'Reproduzir',
                      onPressed: () async {
                        if (value.isPlaying) {
                          await controller.pause();
                        } else {
                          await controller.play();
                        }
                      },
                      icon: Icon(
                        value.isPlaying ? Icons.pause : Icons.play_arrow,
                      ),
                    ),
              ),
              Expanded(
                child: VideoProgressIndicator(
                  controller,
                  allowScrubbing: true,
                  colors: const VideoProgressColors(
                    playedColor: Color(0xFFB4F266),
                    bufferedColor: Colors.white38,
                    backgroundColor: Colors.white24,
                  ),
                ),
              ),
              const SizedBox(width: 12),
            ],
          ),
        ),
      ),
    ],
  );
}

class _RecordingControls extends StatelessWidget {
  const _RecordingControls({
    required this.recording,
    required this.analyzing,
    required this.analysisProgress,
    required this.hasRecording,
    required this.onStartRecording,
    required this.onStopRecording,
  });

  final bool recording;
  final bool analyzing;
  final int analysisProgress;
  final bool hasRecording;
  final Future<void> Function() onStartRecording;
  final Future<void> Function() onStopRecording;

  @override
  Widget build(BuildContext context) {
    if (analyzing) {
      return Column(
        children: [
          LinearProgressIndicator(
            value: analysisProgress / 100,
            color: const Color(0xFFB4F266),
            backgroundColor: Colors.white12,
          ),
          const SizedBox(height: 8),
          Text('Analisando vídeo... $analysisProgress%'),
        ],
      );
    }

    return SizedBox(
      width: double.infinity,
      child: FilledButton.icon(
        onPressed:
            () => unawaited(recording ? onStopRecording() : onStartRecording()),
        icon: Icon(recording ? Icons.stop : Icons.fiber_manual_record),
        label: Text(
          recording
              ? 'Finalizar gravação'
              : hasRecording
              ? 'Gravar novamente'
              : 'Gravar exercício',
        ),
        style: FilledButton.styleFrom(
          backgroundColor:
              recording ? const Color(0xFFFF6B6B) : const Color(0xFFB4F266),
          foregroundColor: const Color(0xFF101313),
          padding: const EdgeInsets.symmetric(vertical: 15),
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
    required this.recording,
    required this.analyzing,
    required this.analysisComplete,
    required this.analysisError,
  });

  final FormUpResult? result;
  final bool personDetected;
  final bool loading;
  final bool recording;
  final bool analyzing;
  final bool analysisComplete;
  final String? analysisError;

  @override
  Widget build(BuildContext context) {
    final positive = result?.isDeadlift ?? false;
    final uncertain = result?.label == 'uncertain';
    final accent =
        positive || (!analysisComplete && analysisError == null)
            ? const Color(0xFFB4F266)
            : uncertain
            ? const Color(0xFFFFC857)
            : const Color(0xFFFF6B6B);
    final title =
        loading
            ? 'Carregando modelos'
            : recording
            ? 'Gravando seu exercício'
            : analyzing
            ? 'Analisando gravação...'
            : analysisError != null
            ? 'Não foi possível concluir'
            : !analysisComplete
            ? 'Pronto para começar'
            : !personDetected
            ? 'Nenhuma pessoa identificada'
            : result == null
            ? 'Movimento inconclusivo'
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
                  : recording
                  ? Icons.fiber_manual_record
                  : analyzing
                  ? Icons.hourglass_top
                  : analysisComplete || analysisError != null
                  ? Icons.close_rounded
                  : Icons.fitness_center,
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
                  analysisError ??
                      (result == null
                          ? analyzing
                              ? 'Aguarde a conclusão da análise'
                              : analysisComplete
                              ? 'Tente gravar com o corpo inteiro visível'
                              : 'Grave um vídeo para receber a análise'
                          : 'Confiança ${(result!.confidence * 100).round()}%'),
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
  const _DetailsCard({required this.result, required this.analysisComplete});

  final FormUpResult? result;
  final bool analysisComplete;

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
                      : analysisComplete
                      ? 'Grave novamente mantendo o corpo inteiro visível.'
                      : 'O feedback da execução aparecerá após a gravação.',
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
