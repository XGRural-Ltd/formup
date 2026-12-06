import 'dart:collection';
import 'dart:convert';
import 'dart:math' as math;

import 'package:flutter/services.dart';
import 'package:google_mlkit_pose_detection/google_mlkit_pose_detection.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

const int _sequenceLength = 25;
const Duration _frameSampleInterval = Duration(milliseconds: 167);
const List<String> _featureNames = [
  'left_elbow_angle',
  'right_elbow_angle',
  'left_knee_angle',
  'right_knee_angle',
  'right_hip_angle',
  'shoulder_angle',
  'hip_angle',
  'torso_angle',
  'right_hand_to_right_hip_dist',
  'left_hand_to_left_hip_dist',
  'feet_distance',
  'elbow_symmetry',
  'knee_symmetry',
  'left_hand_to_shoulder_vertical',
  'right_hand_to_shoulder_vertical',
  'left_elbow_to_hip_vertical',
  'right_elbow_to_hip_vertical',
  'left_ankle_to_knee_horizontal',
  'right_ankle_to_knee_horizontal',
  'torso_lean',
  'stance_width_ratio',
];

enum DeadliftPhase { ready, descending, ascending, lockout }

enum DeadliftVariant { conventional, sumo, romanian }

class FormUpResult {
  const FormUpResult({
    required this.label,
    required this.confidence,
    this.variant = DeadliftVariant.conventional,
    this.repetitions = 0,
    this.feedback = 'Aguardando',
  });

  final String label;
  final double confidence;
  final DeadliftVariant variant;
  final int repetitions;
  final String feedback;

  bool get isDeadlift => label == 'deadlift';
}

class FormUpAnalyzer {
  FormUpAnalyzer._(
    this._interpreter,
    this._mean,
    this._scale,
    this._labels,
    this._confidenceThreshold,
  );

  final Interpreter _interpreter;
  final List<double> _mean;
  final List<double> _scale;
  final Map<int, String> _labels;
  final double _confidenceThreshold;
  final Queue<List<double>> _frames = Queue<List<double>>();
  Map<PoseLandmarkType, _Point>? _stablePoints;
  DeadliftPhase _phase = DeadliftPhase.ready;
  int _repetitions = 0;
  DeadliftVariant _variant = DeadliftVariant.conventional;
  DateTime? _lastFrameSample;
  DateTime? _lastPrediction;

  static Future<FormUpAnalyzer> load() async {
    final metadata =
        jsonDecode(
              await rootBundle.loadString(
                'assets/models/classifier_metadata.json',
              ),
            )
            as Map<String, dynamic>;
    final interpreter = await Interpreter.fromAsset(
      'assets/models/deadlift_classifier.tflite',
    );
    return FormUpAnalyzer._(
      interpreter,
      (metadata['mean'] as List<dynamic>)
          .cast<num>()
          .map((value) => value.toDouble())
          .toList(),
      (metadata['scale'] as List<dynamic>)
          .cast<num>()
          .map((value) => value.toDouble())
          .toList(),
      (metadata['labels'] as Map<String, dynamic>).map(
        (key, value) => MapEntry(int.parse(key), value as String),
      ),
      (metadata['confidence_threshold'] as num?)?.toDouble() ?? 0.7,
    );
  }

  FormUpResult? addPose(Pose pose, double width, double height) {
    final now = DateTime.now();
    if (_lastFrameSample != null &&
        now.difference(_lastFrameSample!) < _frameSampleInterval) {
      return null;
    }
    _lastFrameSample = now;

    final points = _landmarksFromPose(pose, width, height);
    if (points == null) {
      resetSequence();
      return null;
    }
    _smoothPoints(points);

    final features = _buildFeatures(_stablePoints!);
    _frames.addLast(_featureNames.map((name) => features[name]!).toList());
    if (_frames.length > _sequenceLength) {
      _frames.removeFirst();
    }

    if (_frames.length < _sequenceLength ||
        (_lastPrediction != null &&
            now.difference(_lastPrediction!) <
                const Duration(milliseconds: 500))) {
      return null;
    }
    _lastPrediction = now;

    final input = [
      _frames
          .map(
            (frame) => List<double>.generate(
              frame.length,
              (index) => (frame[index] - _mean[index]) / _scale[index],
            ),
          )
          .toList(),
    ];
    final output = [List<double>.filled(_labels.length, 0)];
    _interpreter.run(input, output);

    var classIndex = 0;
    for (var index = 1; index < output.first.length; index++) {
      if (output.first[index] > output.first[classIndex]) {
        classIndex = index;
      }
    }
    final confidence = output.first[classIndex];
    final label =
        confidence < _confidenceThreshold
            ? 'uncertain'
            : (_labels[classIndex] ?? 'unknown');
    if (label != 'deadlift') {
      return FormUpResult(label: label, confidence: confidence);
    }

    final angles = _buildRuleAngles(_stablePoints!, features);
    _variant = _detectVariant(features, angles);
    _advanceState(angles);
    return FormUpResult(
      label: label,
      confidence: confidence,
      variant: _variant,
      repetitions: _repetitions,
      feedback: _feedback(angles),
    );
  }

  void resetSequence() {
    _frames.clear();
    _stablePoints = null;
    _phase = DeadliftPhase.ready;
    _lastFrameSample = null;
    _lastPrediction = null;
  }

  void resetSession() {
    resetSequence();
    _repetitions = 0;
    _variant = DeadliftVariant.conventional;
  }

  void close() => _interpreter.close();

  Map<PoseLandmarkType, _Point>? _landmarksFromPose(
    Pose pose,
    double width,
    double height,
  ) {
    const requiredTypes = [
      PoseLandmarkType.leftShoulder,
      PoseLandmarkType.rightShoulder,
      PoseLandmarkType.leftElbow,
      PoseLandmarkType.rightElbow,
      PoseLandmarkType.leftWrist,
      PoseLandmarkType.rightWrist,
      PoseLandmarkType.leftHip,
      PoseLandmarkType.rightHip,
      PoseLandmarkType.leftKnee,
      PoseLandmarkType.rightKnee,
      PoseLandmarkType.leftAnkle,
      PoseLandmarkType.rightAnkle,
    ];
    final points = <PoseLandmarkType, _Point>{};
    for (final type in requiredTypes) {
      final landmark = pose.landmarks[type];
      if (landmark == null) return null;
      points[type] = _Point(landmark.x / width, landmark.y / height);
    }
    return points;
  }

  void _smoothPoints(Map<PoseLandmarkType, _Point> current) {
    final previous = _stablePoints;
    if (previous != null) {
      for (final entry in current.entries) {
        final old = previous[entry.key]!;
        entry.value.x = 0.7 * old.x + 0.3 * entry.value.x;
        entry.value.y = 0.7 * old.y + 0.3 * entry.value.y;
      }
    }
    _stablePoints = current;
  }

  Map<String, double> _buildFeatures(Map<PoseLandmarkType, _Point> p) {
    final f = <String, double>{};
    f['left_elbow_angle'] = _angle(
      p[PoseLandmarkType.leftShoulder]!,
      p[PoseLandmarkType.leftElbow]!,
      p[PoseLandmarkType.leftWrist]!,
    );
    f['right_elbow_angle'] = _angle(
      p[PoseLandmarkType.rightShoulder]!,
      p[PoseLandmarkType.rightElbow]!,
      p[PoseLandmarkType.rightWrist]!,
    );
    f['left_knee_angle'] = _angle(
      p[PoseLandmarkType.leftHip]!,
      p[PoseLandmarkType.leftKnee]!,
      p[PoseLandmarkType.leftAnkle]!,
    );
    f['right_knee_angle'] = _angle(
      p[PoseLandmarkType.rightHip]!,
      p[PoseLandmarkType.rightKnee]!,
      p[PoseLandmarkType.rightAnkle]!,
    );
    f['right_hip_angle'] = _angle(
      p[PoseLandmarkType.rightShoulder]!,
      p[PoseLandmarkType.rightHip]!,
      p[PoseLandmarkType.rightKnee]!,
    );
    f['shoulder_angle'] = _angle(
      p[PoseLandmarkType.leftElbow]!,
      p[PoseLandmarkType.leftShoulder]!,
      p[PoseLandmarkType.rightShoulder]!,
    );
    f['hip_angle'] = _angle(
      p[PoseLandmarkType.leftKnee]!,
      p[PoseLandmarkType.leftHip]!,
      p[PoseLandmarkType.rightHip]!,
    );
    f['torso_angle'] = _angle(
      p[PoseLandmarkType.leftShoulder]!,
      p[PoseLandmarkType.leftHip]!,
      p[PoseLandmarkType.leftKnee]!,
    );
    f['right_hand_to_right_hip_dist'] = _distance(
      p[PoseLandmarkType.rightWrist]!,
      p[PoseLandmarkType.rightHip]!,
    );
    f['left_hand_to_left_hip_dist'] = _distance(
      p[PoseLandmarkType.leftWrist]!,
      p[PoseLandmarkType.leftHip]!,
    );
    f['feet_distance'] = _distance(
      p[PoseLandmarkType.leftAnkle]!,
      p[PoseLandmarkType.rightAnkle]!,
    );
    f['elbow_symmetry'] = _symmetry(
      f['left_elbow_angle']!,
      f['right_elbow_angle']!,
    );
    f['knee_symmetry'] = _symmetry(
      f['left_knee_angle']!,
      f['right_knee_angle']!,
    );
    f['left_hand_to_shoulder_vertical'] =
        p[PoseLandmarkType.leftShoulder]!.y - p[PoseLandmarkType.leftWrist]!.y;
    f['right_hand_to_shoulder_vertical'] =
        p[PoseLandmarkType.rightShoulder]!.y -
        p[PoseLandmarkType.rightWrist]!.y;
    f['left_elbow_to_hip_vertical'] =
        p[PoseLandmarkType.leftHip]!.y - p[PoseLandmarkType.leftElbow]!.y;
    f['right_elbow_to_hip_vertical'] =
        p[PoseLandmarkType.rightHip]!.y - p[PoseLandmarkType.rightElbow]!.y;
    f['left_ankle_to_knee_horizontal'] =
        (p[PoseLandmarkType.leftAnkle]!.x - p[PoseLandmarkType.leftKnee]!.x)
            .abs();
    f['right_ankle_to_knee_horizontal'] =
        (p[PoseLandmarkType.rightAnkle]!.x - p[PoseLandmarkType.rightKnee]!.x)
            .abs();
    f['torso_lean'] = _verticalAngle(
      p[PoseLandmarkType.leftShoulder]!,
      p[PoseLandmarkType.leftHip]!,
    );
    final shoulderWidth = _distance(
      p[PoseLandmarkType.leftShoulder]!,
      p[PoseLandmarkType.rightShoulder]!,
    );
    f['stance_width_ratio'] =
        shoulderWidth > 0 ? f['feet_distance']! / shoulderWidth : 0;
    return f;
  }

  Map<String, double> _buildRuleAngles(
    Map<PoseLandmarkType, _Point> p,
    Map<String, double> features,
  ) => {
    'left_hip_angle': _angle(
      p[PoseLandmarkType.leftShoulder]!,
      p[PoseLandmarkType.leftHip]!,
      p[PoseLandmarkType.leftKnee]!,
    ),
    'right_hip_angle': features['right_hip_angle']!,
    'left_knee_angle': features['left_knee_angle']!,
    'right_knee_angle': features['right_knee_angle']!,
    'torso_angle': features['torso_angle']!,
  };

  DeadliftVariant _detectVariant(
    Map<String, double> features,
    Map<String, double> angles,
  ) {
    final knee = (angles['left_knee_angle']! + angles['right_knee_angle']!) / 2;
    final hip = (angles['left_hip_angle']! + angles['right_hip_angle']!) / 2;
    if (features['stance_width_ratio']! >= 1.45) {
      return DeadliftVariant.sumo;
    }
    if (knee >= 145 && hip < 155) return DeadliftVariant.romanian;
    return DeadliftVariant.conventional;
  }

  void _advanceState(Map<String, double> angles) {
    final hip = (angles['left_hip_angle']! + angles['right_hip_angle']!) / 2;
    final knee = (angles['left_knee_angle']! + angles['right_knee_angle']!) / 2;
    final torso = angles['torso_angle']!;
    if (torso < 145 || hip < 45 || hip > 180) return;

    final hipThreshold = switch (_variant) {
      DeadliftVariant.romanian => 125.0,
      DeadliftVariant.sumo => 120.0,
      DeadliftVariant.conventional => 115.0,
    };
    final kneeThreshold = switch (_variant) {
      DeadliftVariant.romanian => 170.0,
      DeadliftVariant.sumo => 165.0,
      DeadliftVariant.conventional => 160.0,
    };
    switch (_phase) {
      case DeadliftPhase.ready:
        if (hip < hipThreshold && knee < kneeThreshold) {
          _phase = DeadliftPhase.ascending;
        } else if (hip < 135) {
          _phase = DeadliftPhase.descending;
        }
      case DeadliftPhase.descending:
        if (hip < 115) _phase = DeadliftPhase.ascending;
      case DeadliftPhase.ascending:
        if (hip > 160 && torso > 160) _phase = DeadliftPhase.lockout;
      case DeadliftPhase.lockout:
        _repetitions++;
        _phase = DeadliftPhase.ready;
    }
  }

  String _feedback(Map<String, double> angles) {
    if (angles['torso_angle']! < 145) {
      return 'Mantenha as costas mais neutras';
    }
    final hip = (angles['left_hip_angle']! + angles['right_hip_angle']!) / 2;
    if (hip < 45 || hip > 180) return 'Ajuste a posição do quadril';
    return 'Postura OK';
  }
}

class _Point {
  _Point(this.x, this.y);
  double x;
  double y;
}

double _angle(_Point a, _Point b, _Point c) {
  final bax = a.x - b.x;
  final bay = a.y - b.y;
  final bcx = c.x - b.x;
  final bcy = c.y - b.y;
  final denominator =
      math.sqrt(bax * bax + bay * bay) * math.sqrt(bcx * bcx + bcy * bcy) +
      1e-6;
  final cosine = ((bax * bcx + bay * bcy) / denominator).clamp(-1.0, 1.0);
  return _toDegrees(math.acos(cosine));
}

double _distance(_Point a, _Point b) =>
    math.sqrt((b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y));

double _symmetry(double left, double right) {
  if (left == 0 && right == 0) return 1;
  return 1 -
      (left - right).abs() /
          (left > right ? left : right).clamp(1e-6, double.infinity);
}

double _verticalAngle(_Point a, _Point b) {
  final dx = (b.x - a.x).abs();
  final dy = (b.y - a.y).abs();
  if (dy == 0) return 90;
  return _toDegrees(math.atan(dx / dy));
}

double _toDegrees(double radians) => radians * 180 / math.pi;
