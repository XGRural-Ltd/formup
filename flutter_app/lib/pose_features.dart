import 'dart:math' as math;

import 'package:google_mlkit_pose_detection/google_mlkit_pose_detection.dart';

const List<String> formUpFeatureNames = [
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

const List<PoseLandmarkType> formUpRequiredLandmarks = [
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

class NormalizedPosePoint {
  const NormalizedPosePoint({
    required this.x,
    required this.y,
    required this.z,
    required this.likelihood,
  });

  final double x;
  final double y;
  final double z;
  final double likelihood;

  NormalizedPosePoint blendWith(
    NormalizedPosePoint current, {
    required double previousWeight,
  }) {
    final currentWeight = 1 - previousWeight;
    return NormalizedPosePoint(
      x: previousWeight * x + currentWeight * current.x,
      y: previousWeight * y + currentWeight * current.y,
      z: previousWeight * z + currentWeight * current.z,
      likelihood:
          previousWeight * likelihood + currentWeight * current.likelihood,
    );
  }
}

class PoseFrameSnapshot {
  PoseFrameSnapshot({
    required this.timestamp,
    required Map<PoseLandmarkType, NormalizedPosePoint> points,
    required Map<String, double> metrics,
    required this.quality,
  }) : points = Map.unmodifiable(points),
       metrics = Map.unmodifiable(metrics);

  final Duration timestamp;
  final Map<PoseLandmarkType, NormalizedPosePoint> points;
  final Map<String, double> metrics;
  final double quality;
}

class PoseFeatureFrame {
  PoseFeatureFrame({
    required Map<String, double> features,
    required Map<String, double> ruleMetrics,
    required this.snapshot,
  }) : features = Map.unmodifiable(features),
       ruleMetrics = Map.unmodifiable(ruleMetrics);

  final Map<String, double> features;
  final Map<String, double> ruleMetrics;
  final PoseFrameSnapshot snapshot;
}

class PoseFeatureExtractor {
  PoseFeatureExtractor({
    this.minimumLandmarkLikelihood = 0.35,
    this.previousFrameWeight = 0.7,
  }) : assert(minimumLandmarkLikelihood >= 0),
       assert(minimumLandmarkLikelihood <= 1),
       assert(previousFrameWeight >= 0),
       assert(previousFrameWeight < 1);

  final double minimumLandmarkLikelihood;
  final double previousFrameWeight;
  Map<PoseLandmarkType, NormalizedPosePoint>? _stablePoints;

  PoseFeatureFrame? extract(
    Pose pose,
    double imageWidth,
    double imageHeight, {
    required Duration timestamp,
  }) {
    if (!imageWidth.isFinite ||
        !imageHeight.isFinite ||
        imageWidth <= 0 ||
        imageHeight <= 0) {
      return null;
    }

    final current = <PoseLandmarkType, NormalizedPosePoint>{};
    var likelihoodTotal = 0.0;
    for (final type in formUpRequiredLandmarks) {
      final landmark = pose.landmarks[type];
      if (landmark == null ||
          !landmark.x.isFinite ||
          !landmark.y.isFinite ||
          !landmark.z.isFinite ||
          !landmark.likelihood.isFinite ||
          landmark.likelihood < minimumLandmarkLikelihood) {
        return null;
      }
      likelihoodTotal += landmark.likelihood;
      current[type] = NormalizedPosePoint(
        x: landmark.x / imageWidth,
        y: landmark.y / imageHeight,
        z: landmark.z / imageWidth,
        likelihood: landmark.likelihood,
      );
    }

    final previous = _stablePoints;
    final stable = <PoseLandmarkType, NormalizedPosePoint>{};
    for (final entry in current.entries) {
      final old = previous?[entry.key];
      stable[entry.key] =
          old == null
              ? entry.value
              : old.blendWith(
                entry.value,
                previousWeight: previousFrameWeight,
              );
    }
    _stablePoints = stable;

    final features = buildFormUpFeatures(stable);
    final ruleMetrics = buildDeadliftRuleMetrics(stable, features);
    final quality = likelihoodTotal / formUpRequiredLandmarks.length;
    return PoseFeatureFrame(
      features: features,
      ruleMetrics: ruleMetrics,
      snapshot: PoseFrameSnapshot(
        timestamp: timestamp,
        points: stable,
        metrics: ruleMetrics,
        quality: quality,
      ),
    );
  }

  void reset() => _stablePoints = null;
}

Map<String, double> buildFormUpFeatures(
  Map<PoseLandmarkType, NormalizedPosePoint> points,
) {
  final p = points;
  final features = <String, double>{};
  features['left_elbow_angle'] = _angle(
    p[PoseLandmarkType.leftShoulder]!,
    p[PoseLandmarkType.leftElbow]!,
    p[PoseLandmarkType.leftWrist]!,
  );
  features['right_elbow_angle'] = _angle(
    p[PoseLandmarkType.rightShoulder]!,
    p[PoseLandmarkType.rightElbow]!,
    p[PoseLandmarkType.rightWrist]!,
  );
  features['left_knee_angle'] = _angle(
    p[PoseLandmarkType.leftHip]!,
    p[PoseLandmarkType.leftKnee]!,
    p[PoseLandmarkType.leftAnkle]!,
  );
  features['right_knee_angle'] = _angle(
    p[PoseLandmarkType.rightHip]!,
    p[PoseLandmarkType.rightKnee]!,
    p[PoseLandmarkType.rightAnkle]!,
  );
  features['right_hip_angle'] = _angle(
    p[PoseLandmarkType.rightShoulder]!,
    p[PoseLandmarkType.rightHip]!,
    p[PoseLandmarkType.rightKnee]!,
  );
  features['shoulder_angle'] = _angle(
    p[PoseLandmarkType.leftElbow]!,
    p[PoseLandmarkType.leftShoulder]!,
    p[PoseLandmarkType.rightShoulder]!,
  );
  features['hip_angle'] = _angle(
    p[PoseLandmarkType.leftKnee]!,
    p[PoseLandmarkType.leftHip]!,
    p[PoseLandmarkType.rightHip]!,
  );

  // Kept only for compatibility with the currently trained 21-feature model.
  // It is a hip-flexion angle and must not be interpreted as spinal curvature.
  features['torso_angle'] = _angle(
    p[PoseLandmarkType.leftShoulder]!,
    p[PoseLandmarkType.leftHip]!,
    p[PoseLandmarkType.leftKnee]!,
  );
  features['right_hand_to_right_hip_dist'] = _distance(
    p[PoseLandmarkType.rightWrist]!,
    p[PoseLandmarkType.rightHip]!,
  );
  features['left_hand_to_left_hip_dist'] = _distance(
    p[PoseLandmarkType.leftWrist]!,
    p[PoseLandmarkType.leftHip]!,
  );
  features['feet_distance'] = _distance(
    p[PoseLandmarkType.leftAnkle]!,
    p[PoseLandmarkType.rightAnkle]!,
  );
  features['elbow_symmetry'] = _symmetry(
    features['left_elbow_angle']!,
    features['right_elbow_angle']!,
  );
  features['knee_symmetry'] = _symmetry(
    features['left_knee_angle']!,
    features['right_knee_angle']!,
  );
  features['left_hand_to_shoulder_vertical'] =
      p[PoseLandmarkType.leftShoulder]!.y -
      p[PoseLandmarkType.leftWrist]!.y;
  features['right_hand_to_shoulder_vertical'] =
      p[PoseLandmarkType.rightShoulder]!.y -
      p[PoseLandmarkType.rightWrist]!.y;
  features['left_elbow_to_hip_vertical'] =
      p[PoseLandmarkType.leftHip]!.y - p[PoseLandmarkType.leftElbow]!.y;
  features['right_elbow_to_hip_vertical'] =
      p[PoseLandmarkType.rightHip]!.y - p[PoseLandmarkType.rightElbow]!.y;
  features['left_ankle_to_knee_horizontal'] =
      (p[PoseLandmarkType.leftAnkle]!.x -
              p[PoseLandmarkType.leftKnee]!.x)
          .abs();
  features['right_ankle_to_knee_horizontal'] =
      (p[PoseLandmarkType.rightAnkle]!.x -
              p[PoseLandmarkType.rightKnee]!.x)
          .abs();
  features['torso_lean'] = _verticalAngle(
    p[PoseLandmarkType.leftShoulder]!,
    p[PoseLandmarkType.leftHip]!,
  );
  final shoulderWidth = _distance(
    p[PoseLandmarkType.leftShoulder]!,
    p[PoseLandmarkType.rightShoulder]!,
  );
  features['stance_width_ratio'] =
      shoulderWidth > 0 ? features['feet_distance']! / shoulderWidth : 0;
  return features;
}

Map<String, double> buildDeadliftRuleMetrics(
  Map<PoseLandmarkType, NormalizedPosePoint> points,
  Map<String, double> features,
) => {
  'left_hip_angle': _angle(
    points[PoseLandmarkType.leftShoulder]!,
    points[PoseLandmarkType.leftHip]!,
    points[PoseLandmarkType.leftKnee]!,
  ),
  'right_hip_angle': features['right_hip_angle']!,
  'left_knee_angle': features['left_knee_angle']!,
  'right_knee_angle': features['right_knee_angle']!,
  'torso_lean': features['torso_lean']!,
  'knee_symmetry': features['knee_symmetry']!,
  'stance_width_ratio': features['stance_width_ratio']!,
};

double _angle(
  NormalizedPosePoint a,
  NormalizedPosePoint b,
  NormalizedPosePoint c,
) {
  final bax = a.x - b.x;
  final bay = a.y - b.y;
  final bcx = c.x - b.x;
  final bcy = c.y - b.y;
  final firstLength = math.sqrt(bax * bax + bay * bay);
  final secondLength = math.sqrt(bcx * bcx + bcy * bcy);
  if (firstLength <= 1e-9 || secondLength <= 1e-9) return 0;
  final cosine =
      ((bax * bcx + bay * bcy) / (firstLength * secondLength)).clamp(
        -1.0,
        1.0,
      );
  return _toDegrees(math.acos(cosine));
}

double _distance(NormalizedPosePoint a, NormalizedPosePoint b) => math.sqrt(
  (b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y),
);

double _symmetry(double left, double right) {
  if (left == 0 && right == 0) return 1;
  return 1 -
      (left - right).abs() /
          math.max(math.max(left, right), 1e-6);
}

double _verticalAngle(NormalizedPosePoint a, NormalizedPosePoint b) {
  final dx = (b.x - a.x).abs();
  final dy = (b.y - a.y).abs();
  if (dy <= 1e-9) return 90;
  return _toDegrees(math.atan(dx / dy));
}

double _toDegrees(double radians) => radians * 180 / math.pi;
