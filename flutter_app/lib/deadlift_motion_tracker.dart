import 'dart:math' as math;

enum DeadliftPhase { ready, descending, ascending, lockout }

enum DeadliftVariant { conventional, sumo, romanian }

class DeadliftMotionSample {
  const DeadliftMotionSample({
    required this.leftHipAngle,
    required this.rightHipAngle,
    required this.leftKneeAngle,
    required this.rightKneeAngle,
    required this.torsoLean,
    required this.kneeSymmetry,
    required this.stanceWidthRatio,
    required this.poseQuality,
  });

  factory DeadliftMotionSample.fromMetrics(
    Map<String, double> metrics, {
    required double poseQuality,
  }) => DeadliftMotionSample(
    leftHipAngle: metrics['left_hip_angle'] ?? 180,
    rightHipAngle: metrics['right_hip_angle'] ?? 180,
    leftKneeAngle: metrics['left_knee_angle'] ?? 180,
    rightKneeAngle: metrics['right_knee_angle'] ?? 180,
    torsoLean: metrics['torso_lean'] ?? 0,
    kneeSymmetry: metrics['knee_symmetry'] ?? 1,
    stanceWidthRatio: metrics['stance_width_ratio'] ?? 1,
    poseQuality: poseQuality,
  );

  final double leftHipAngle;
  final double rightHipAngle;
  final double leftKneeAngle;
  final double rightKneeAngle;
  final double torsoLean;
  final double kneeSymmetry;
  final double stanceWidthRatio;
  final double poseQuality;

  double get hipAngle => (leftHipAngle + rightHipAngle) / 2;
  double get kneeAngle => (leftKneeAngle + rightKneeAngle) / 2;
}

class DeadliftMotionResult {
  const DeadliftMotionResult({
    required this.phase,
    required this.repetitions,
    required this.variant,
    required this.feedback,
    required this.minimumHipAngle,
  });

  final DeadliftPhase phase;
  final int repetitions;
  final DeadliftVariant variant;
  final String feedback;
  final double minimumHipAngle;
}

class DeadliftMotionTracker {
  DeadliftPhase _phase = DeadliftPhase.ready;
  int _repetitions = 0;
  double? _previousHipAngle;
  double _minimumHipAngle = 180;
  bool _bottomReached = false;
  final Map<DeadliftVariant, int> _variantVotes = {
    DeadliftVariant.conventional: 0,
    DeadliftVariant.sumo: 0,
    DeadliftVariant.romanian: 0,
  };

  DeadliftPhase get phase => _phase;
  int get repetitions => _repetitions;
  double get minimumHipAngle => _minimumHipAngle;

  DeadliftVariant get variant {
    var selected = DeadliftVariant.conventional;
    var bestVotes = -1;
    for (final entry in _variantVotes.entries) {
      if (entry.value > bestVotes) {
        selected = entry.key;
        bestVotes = entry.value;
      }
    }
    return selected;
  }

  DeadliftMotionResult update(DeadliftMotionSample sample) {
    final hip = sample.hipAngle.clamp(0, 180).toDouble();
    final knee = sample.kneeAngle.clamp(0, 180).toDouble();
    _minimumHipAngle = math.min(_minimumHipAngle, hip);

    if (hip < 155) {
      final detectedVariant = _detectVariant(sample, hip, knee);
      _variantVotes[detectedVariant] =
          (_variantVotes[detectedVariant] ?? 0) + 1;
    }

    final activeVariant = variant;
    final bottomThreshold = switch (activeVariant) {
      DeadliftVariant.conventional => 118.0,
      DeadliftVariant.sumo => 123.0,
      DeadliftVariant.romanian => 130.0,
    };
    const descentStartThreshold = 150.0;
    const lockoutHipThreshold = 158.0;
    const lockoutKneeThreshold = 150.0;
    const lockoutTorsoLeanThreshold = 28.0;
    const directionChangeTolerance = 3.0;

    switch (_phase) {
      case DeadliftPhase.ready:
        if (hip < descentStartThreshold) {
          _phase = DeadliftPhase.descending;
          _minimumHipAngle = hip;
          _bottomReached = hip <= bottomThreshold;
        }
      case DeadliftPhase.descending:
        _minimumHipAngle = math.min(_minimumHipAngle, hip);
        _bottomReached = _bottomReached || hip <= bottomThreshold;
        final previousHip = _previousHipAngle;
        final movingUp =
            previousHip != null && hip >= previousHip + directionChangeTolerance;
        if (movingUp &&
            (_bottomReached || _minimumHipAngle <= bottomThreshold + 8)) {
          _phase = DeadliftPhase.ascending;
        }
      case DeadliftPhase.ascending:
        if (hip >= lockoutHipThreshold &&
            knee >= lockoutKneeThreshold &&
            sample.torsoLean <= lockoutTorsoLeanThreshold) {
          _repetitions++;
          _phase = DeadliftPhase.lockout;
          _bottomReached = false;
        } else if (hip < _minimumHipAngle - directionChangeTolerance) {
          _phase = DeadliftPhase.descending;
          _minimumHipAngle = hip;
        }
      case DeadliftPhase.lockout:
        if (hip < descentStartThreshold) {
          _phase = DeadliftPhase.descending;
          _minimumHipAngle = hip;
          _bottomReached = hip <= bottomThreshold;
        }
    }

    _previousHipAngle = hip;
    return DeadliftMotionResult(
      phase: _phase,
      repetitions: _repetitions,
      variant: variant,
      feedback: _feedback(sample),
      minimumHipAngle: _minimumHipAngle,
    );
  }

  void resetMotion({bool preserveRepetitions = true}) {
    _phase = DeadliftPhase.ready;
    _previousHipAngle = null;
    _minimumHipAngle = 180;
    _bottomReached = false;
    if (!preserveRepetitions) {
      _repetitions = 0;
      for (final key in _variantVotes.keys) {
        _variantVotes[key] = 0;
      }
    }
  }

  DeadliftVariant _detectVariant(
    DeadliftMotionSample sample,
    double hip,
    double knee,
  ) {
    if (sample.stanceWidthRatio >= 1.45) {
      return DeadliftVariant.sumo;
    }
    if (knee >= 145 && hip < 155) {
      return DeadliftVariant.romanian;
    }
    return DeadliftVariant.conventional;
  }

  String _feedback(DeadliftMotionSample sample) {
    if (sample.poseQuality < 0.55) {
      return 'Ajuste o enquadramento para manter todas as articulações visíveis.';
    }
    if (sample.kneeSymmetry < 0.72) {
      return 'Possível assimetria nos joelhos; revise o replay em visão lateral.';
    }
    if (_phase == DeadliftPhase.ascending &&
        sample.hipAngle > 150 &&
        sample.torsoLean > 28) {
      return 'Finalize a extensão do quadril até ficar ereto.';
    }
    if (_phase == DeadliftPhase.lockout) {
      return 'Repetição concluída.';
    }
    return 'Movimento acompanhado. Revise o replay no modo treinamento.';
  }
}
