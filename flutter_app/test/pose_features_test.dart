import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:formup_mobile/pose_features.dart';
import 'package:google_mlkit_pose_detection/google_mlkit_pose_detection.dart';

const landmarkTypes = <String, PoseLandmarkType>{
  'left_shoulder': PoseLandmarkType.leftShoulder,
  'right_shoulder': PoseLandmarkType.rightShoulder,
  'left_elbow': PoseLandmarkType.leftElbow,
  'right_elbow': PoseLandmarkType.rightElbow,
  'left_wrist': PoseLandmarkType.leftWrist,
  'right_wrist': PoseLandmarkType.rightWrist,
  'left_hip': PoseLandmarkType.leftHip,
  'right_hip': PoseLandmarkType.rightHip,
  'left_knee': PoseLandmarkType.leftKnee,
  'right_knee': PoseLandmarkType.rightKnee,
  'left_ankle': PoseLandmarkType.leftAnkle,
  'right_ankle': PoseLandmarkType.rightAnkle,
};

void main() {
  test('Dart feature math matches the shared Python fixture', () async {
    final fixture = jsonDecode(
      await File(
        'test/fixtures/feature_contract_fixture.json',
      ).readAsString(),
    ) as Map<String, dynamic>;
    final rawPoints = fixture['points'] as Map<String, dynamic>;
    final points = <PoseLandmarkType, NormalizedPosePoint>{};
    for (final entry in rawPoints.entries) {
      final coordinates = (entry.value as List<dynamic>).cast<num>();
      points[landmarkTypes[entry.key]!] = NormalizedPosePoint(
        x: coordinates[0].toDouble(),
        y: coordinates[1].toDouble(),
        z: 0,
        likelihood: 0.95,
      );
    }

    final actual = buildFormUpFeatures(points);
    final expected = fixture['expected_features'] as Map<String, dynamic>;
    final tolerance = (fixture['tolerance'] as num).toDouble();

    expect(actual.length, 21);
    expect(actual.keys.toList(), formUpFeatureNames);
    expect(actual.values.every((value) => value.isFinite), isTrue);
    for (final name in formUpFeatureNames) {
      expect(
        actual[name],
        closeTo((expected[name] as num).toDouble(), tolerance),
        reason: 'Feature mismatch: $name',
      );
    }
  });
}
