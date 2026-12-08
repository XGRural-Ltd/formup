import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:google_mlkit_pose_detection/google_mlkit_pose_detection.dart';
import 'package:video_player/video_player.dart';

import 'pose_features.dart';

class PoseReplayOverlay extends StatelessWidget {
  const PoseReplayOverlay({
    super.key,
    required this.controller,
    required this.frames,
    required this.showAngles,
  });

  final VideoPlayerController controller;
  final List<PoseFrameSnapshot> frames;
  final bool showAngles;

  @override
  Widget build(BuildContext context) {
    if (frames.isEmpty) return const SizedBox.shrink();
    return IgnorePointer(
      child: ValueListenableBuilder<VideoPlayerValue>(
        valueListenable: controller,
        builder: (context, value, child) {
          final frame = _nearestFrame(value.position);
          if (frame == null) return const SizedBox.shrink();
          return CustomPaint(
            painter: _PosePainter(frame: frame, showAngles: showAngles),
          );
        },
      ),
    );
  }

  PoseFrameSnapshot? _nearestFrame(Duration position) {
    if (frames.isEmpty) return null;
    var low = 0;
    var high = frames.length - 1;
    while (low <= high) {
      final middle = (low + high) >> 1;
      final timestamp = frames[middle].timestamp;
      if (timestamp < position) {
        low = middle + 1;
      } else if (timestamp > position) {
        high = middle - 1;
      } else {
        return frames[middle];
      }
    }
    final before = high.clamp(0, frames.length - 1).toInt();
    final after = low.clamp(0, frames.length - 1).toInt();
    final beforeDelta =
        (frames[before].timestamp - position).inMicroseconds.abs();
    final afterDelta = (frames[after].timestamp - position).inMicroseconds.abs();
    final nearestDelta = math.min(beforeDelta, afterDelta);
    if (nearestDelta > const Duration(milliseconds: 300).inMicroseconds) {
      return null;
    }
    return beforeDelta <= afterDelta ? frames[before] : frames[after];
  }
}

class _PosePainter extends CustomPainter {
  _PosePainter({required this.frame, required this.showAngles});

  final PoseFrameSnapshot frame;
  final bool showAngles;

  static const List<(PoseLandmarkType, PoseLandmarkType)> _connections = [
    (PoseLandmarkType.leftShoulder, PoseLandmarkType.rightShoulder),
    (PoseLandmarkType.leftShoulder, PoseLandmarkType.leftElbow),
    (PoseLandmarkType.leftElbow, PoseLandmarkType.leftWrist),
    (PoseLandmarkType.rightShoulder, PoseLandmarkType.rightElbow),
    (PoseLandmarkType.rightElbow, PoseLandmarkType.rightWrist),
    (PoseLandmarkType.leftShoulder, PoseLandmarkType.leftHip),
    (PoseLandmarkType.rightShoulder, PoseLandmarkType.rightHip),
    (PoseLandmarkType.leftHip, PoseLandmarkType.rightHip),
    (PoseLandmarkType.leftHip, PoseLandmarkType.leftKnee),
    (PoseLandmarkType.leftKnee, PoseLandmarkType.leftAnkle),
    (PoseLandmarkType.rightHip, PoseLandmarkType.rightKnee),
    (PoseLandmarkType.rightKnee, PoseLandmarkType.rightAnkle),
  ];

  @override
  void paint(Canvas canvas, Size size) {
    final quality = frame.quality.clamp(0, 1).toDouble();
    final linePaint =
        Paint()
          ..color = const Color(0xFFB4F266).withValues(
            alpha: 0.45 + quality * 0.45,
          )
          ..strokeWidth = math.max(2.0, size.shortestSide * 0.007)
          ..strokeCap = StrokeCap.round;
    final jointPaint =
        Paint()
          ..color = const Color(0xFFF5F7F5)
          ..style = PaintingStyle.fill;
    final jointOutline =
        Paint()
          ..color = const Color(0xFF101313).withValues(alpha: 0.75)
          ..style = PaintingStyle.stroke
          ..strokeWidth = math.max(1.5, size.shortestSide * 0.004);

    Offset? point(PoseLandmarkType type) {
      final value = frame.points[type];
      if (value == null) return null;
      return Offset(value.x * size.width, value.y * size.height);
    }

    for (final connection in _connections) {
      final start = point(connection.$1);
      final end = point(connection.$2);
      if (start != null && end != null) {
        canvas.drawLine(start, end, linePaint);
      }
    }

    final radius = math.max(3.0, size.shortestSide * 0.011);
    for (final type in formUpRequiredLandmarks) {
      final center = point(type);
      if (center == null) continue;
      canvas.drawCircle(center, radius, jointPaint);
      canvas.drawCircle(center, radius, jointOutline);
    }

    if (showAngles) {
      _drawMetric(
        canvas,
        size,
        point(PoseLandmarkType.leftHip),
        'Q ${_average('left_hip_angle', 'right_hip_angle').round()}°',
      );
      _drawMetric(
        canvas,
        size,
        point(PoseLandmarkType.leftKnee),
        'J ${_average('left_knee_angle', 'right_knee_angle').round()}°',
      );
      _drawMetric(
        canvas,
        size,
        point(PoseLandmarkType.leftShoulder),
        'T ${(frame.metrics['torso_lean'] ?? 0).round()}°',
      );
    }
  }

  double _average(String left, String right) =>
      ((frame.metrics[left] ?? 0) + (frame.metrics[right] ?? 0)) / 2;

  void _drawMetric(
    Canvas canvas,
    Size size,
    Offset? anchor,
    String text,
  ) {
    if (anchor == null) return;
    final painter = TextPainter(
      text: TextSpan(
        text: text,
        style: TextStyle(
          color: Colors.white,
          fontSize: math.max(10.0, size.shortestSide * 0.034),
          fontWeight: FontWeight.w700,
          shadows: const [Shadow(blurRadius: 5, color: Colors.black)],
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    final left = (anchor.dx + 7).clamp(0, size.width - painter.width);
    final top = (anchor.dy - painter.height - 4).clamp(
      0,
      size.height - painter.height,
    );
    painter.paint(canvas, Offset(left.toDouble(), top.toDouble()));
  }

  @override
  bool shouldRepaint(covariant _PosePainter oldDelegate) =>
      oldDelegate.frame != frame || oldDelegate.showAngles != showAngles;
}
