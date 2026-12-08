import 'package:flutter_test/flutter_test.dart';
import 'package:formup_mobile/deadlift_motion_tracker.dart';

DeadliftMotionSample sample({
  required double hip,
  required double knee,
  double torsoLean = 10,
  double stanceWidthRatio = 1,
  double kneeSymmetry = 0.95,
  double poseQuality = 0.9,
}) => DeadliftMotionSample(
  leftHipAngle: hip,
  rightHipAngle: hip,
  leftKneeAngle: knee,
  rightKneeAngle: knee,
  torsoLean: torsoLean,
  kneeSymmetry: kneeSymmetry,
  stanceWidthRatio: stanceWidthRatio,
  poseQuality: poseQuality,
);

void main() {
  test('counts one complete deadlift without using spinal-curvature claims', () {
    final tracker = DeadliftMotionTracker();

    tracker.update(sample(hip: 170, knee: 175));
    expect(
      tracker.update(sample(hip: 140, knee: 145)).phase,
      DeadliftPhase.descending,
    );
    tracker.update(sample(hip: 110, knee: 135));
    expect(
      tracker.update(sample(hip: 120, knee: 140)).phase,
      DeadliftPhase.ascending,
    );
    final completed = tracker.update(
      sample(hip: 165, knee: 170, torsoLean: 10),
    );

    expect(completed.phase, DeadliftPhase.lockout);
    expect(completed.repetitions, 1);
    expect(completed.feedback, 'Repetição concluída.');
  });

  test('does not count a repetition without reaching the bottom region', () {
    final tracker = DeadliftMotionTracker();

    tracker.update(sample(hip: 170, knee: 175));
    tracker.update(sample(hip: 145, knee: 160));
    tracker.update(sample(hip: 147, knee: 165));
    final result = tracker.update(sample(hip: 165, knee: 175));

    expect(result.repetitions, 0);
  });

  test('stabilizes sumo variant through movement-frame votes', () {
    final tracker = DeadliftMotionTracker();

    for (final hip in [145.0, 130.0, 115.0, 125.0]) {
      tracker.update(
        sample(
          hip: hip,
          knee: 140,
          stanceWidthRatio: 1.6,
        ),
      );
    }

    expect(tracker.variant, DeadliftVariant.sumo);
  });

  test('pose-quality feedback is cautious and actionable', () {
    final tracker = DeadliftMotionTracker();
    final result = tracker.update(
      sample(hip: 140, knee: 145, poseQuality: 0.4),
    );

    expect(result.feedback, contains('enquadramento'));
    expect(result.feedback, isNot(contains('costas neutras')));
  });
}
