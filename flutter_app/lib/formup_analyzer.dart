import 'dart:collection';
import 'dart:convert';
import 'dart:math' as math;

import 'package:flutter/services.dart';
import 'package:google_mlkit_pose_detection/google_mlkit_pose_detection.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

import 'deadlift_motion_tracker.dart';
import 'pose_features.dart';

class FormUpModelContract {
  FormUpModelContract({
    required this.schemaVersion,
    required this.modelName,
    required this.modelVersion,
    required this.sequenceLength,
    required this.sampleFps,
    required this.predictionStrideFrames,
    required this.featureNames,
    required this.mean,
    required this.scale,
    required this.labels,
    required this.confidenceThreshold,
    required this.deadliftProbabilityThreshold,
    required this.deadliftLabel,
    required this.minimumLandmarkLikelihood,
    required this.sessionDeadliftProbabilityThreshold,
    required this.sessionDeadliftVoteRatioThreshold,
  });

  factory FormUpModelContract.fromJson(Map<String, dynamic> json) {
    List<double> readDoubleList(String key) {
      final values = json[key];
      if (values is! List<dynamic>) {
        throw FormatException('Metadado obrigatório ausente: $key.');
      }
      return values
          .cast<num>()
          .map((value) => value.toDouble())
          .toList(growable: false);
    }

    final rawLabels = json['labels'];
    if (rawLabels is! Map<String, dynamic>) {
      throw const FormatException('Metadado obrigatório ausente: labels.');
    }
    final labels = rawLabels.map(
      (key, value) => MapEntry(int.parse(key), value.toString()),
    );
    final sequenceLength = (json['sequence_length'] as num?)?.toInt() ?? 25;
    final sampleFps = (json['sample_fps'] as num?)?.toDouble() ?? 6;
    final predictionStrideFrames =
        (json['prediction_stride_frames'] as num?)?.toInt() ??
        math.max(1, (sampleFps * 0.5).round());
    final rawFeatureNames = json['feature_names'];
    final featureNames =
        rawFeatureNames is List<dynamic>
            ? rawFeatureNames.map((value) => value.toString()).toList()
            : List<String>.from(formUpFeatureNames);

    final contract = FormUpModelContract(
      schemaVersion: (json['schema_version'] as num?)?.toInt() ?? 1,
      modelName: json['model_name']?.toString() ?? 'formup_exercise_classifier',
      modelVersion: json['model_version']?.toString() ?? 'legacy',
      sequenceLength: sequenceLength,
      sampleFps: sampleFps,
      predictionStrideFrames: predictionStrideFrames,
      featureNames: featureNames,
      mean: readDoubleList('mean'),
      scale: readDoubleList('scale'),
      labels: labels,
      confidenceThreshold:
          (json['confidence_threshold'] as num?)?.toDouble() ?? 0.7,
      deadliftProbabilityThreshold:
          (json['deadlift_probability_threshold'] as num?)?.toDouble() ??
          (json['confidence_threshold'] as num?)?.toDouble() ??
          0.7,
      deadliftLabel: json['deadlift_label']?.toString() ?? 'deadlift',
      minimumLandmarkLikelihood:
          (json['minimum_landmark_likelihood'] as num?)?.toDouble() ?? 0.35,
      sessionDeadliftProbabilityThreshold:
          (json['session_deadlift_probability_threshold'] as num?)?.toDouble() ??
          0.25,
      sessionDeadliftVoteRatioThreshold:
          (json['session_deadlift_vote_ratio_threshold'] as num?)?.toDouble() ??
          0.30,
    );
    contract.validateMetadata();
    return contract;
  }

  final int schemaVersion;
  final String modelName;
  final String modelVersion;
  final int sequenceLength;
  final double sampleFps;
  final int predictionStrideFrames;
  final List<String> featureNames;
  final List<double> mean;
  final List<double> scale;
  final Map<int, String> labels;
  final double confidenceThreshold;
  final double deadliftProbabilityThreshold;
  final String deadliftLabel;
  final double minimumLandmarkLikelihood;
  final double sessionDeadliftProbabilityThreshold;
  final double sessionDeadliftVoteRatioThreshold;

  int get featureCount => featureNames.length;

  Duration get sampleInterval => Duration(
    microseconds: (Duration.microsecondsPerSecond / sampleFps).round(),
  );

  int? get deadliftClassIndex {
    for (final entry in labels.entries) {
      if (entry.value.trim().toLowerCase() == deadliftLabel.toLowerCase()) {
        return entry.key;
      }
    }
    return null;
  }

  void validateMetadata() {
    if (sequenceLength <= 0 || sampleFps <= 0 || predictionStrideFrames <= 0) {
      throw const FormatException(
        'sequence_length, sample_fps e prediction_stride_frames devem ser positivos.',
      );
    }
    if (featureNames.length != formUpFeatureNames.length ||
        !_sameList(featureNames, formUpFeatureNames)) {
      throw FormatException(
        'A ordem das features do modelo não corresponde ao app. '
        'Esperado: ${formUpFeatureNames.join(', ')}.',
      );
    }
    if (mean.length != featureCount || scale.length != featureCount) {
      throw FormatException(
        'mean e scale devem ter exatamente $featureCount valores.',
      );
    }
    if (scale.any((value) => !value.isFinite || value.abs() <= 1e-12) ||
        mean.any((value) => !value.isFinite)) {
      throw const FormatException(
        'Os parâmetros de normalização contêm valores inválidos.',
      );
    }
    if (labels.isEmpty) {
      throw const FormatException('O modelo não possui labels configurados.');
    }
    for (var index = 0; index < labels.length; index++) {
      if (!labels.containsKey(index)) {
        throw FormatException('Os índices de labels devem ser contínuos desde 0.');
      }
    }
    if (confidenceThreshold <= 0 || confidenceThreshold > 1 ||
        deadliftProbabilityThreshold <= 0 ||
        deadliftProbabilityThreshold > 1) {
      throw const FormatException(
        'Os limiares de confiança devem estar entre 0 e 1.',
      );
    }
    if (sessionDeadliftProbabilityThreshold < 0 ||
        sessionDeadliftProbabilityThreshold > 1 ||
        sessionDeadliftVoteRatioThreshold < 0 ||
        sessionDeadliftVoteRatioThreshold > 1) {
      throw const FormatException(
        'Os limiares de agregação da sessão devem estar entre 0 e 1.',
      );
    }
    if (deadliftClassIndex == null) {
      throw FormatException(
        'O label de deadlift "$deadliftLabel" não existe nos metadados.',
      );
    }
  }

  void validateInterpreter(Interpreter interpreter) {
    final inputShape = interpreter.getInputTensor(0).shape;
    final outputShape = interpreter.getOutputTensor(0).shape;
    final expectedInput = [1, sequenceLength, featureCount];
    if (!_sameList(inputShape, expectedInput)) {
      throw StateError(
        'Modelo incompatível: input $inputShape; esperado $expectedInput.',
      );
    }
    if (outputShape.isEmpty || outputShape.last != labels.length) {
      throw StateError(
        'Modelo incompatível: output $outputShape; '
        'esperado ${labels.length} classes.',
      );
    }
  }

  static bool _sameList(List<Object?> first, List<Object?> second) {
    if (first.length != second.length) return false;
    for (var index = 0; index < first.length; index++) {
      if (first[index] != second[index]) return false;
    }
    return true;
  }
}

class FormUpResult {
  const FormUpResult({
    required this.label,
    required this.confidence,
    required this.variant,
    required this.repetitions,
    required this.feedback,
    required this.predictionCount,
    required this.deadliftEvidence,
    required this.averageInferenceMs,
  });

  final String label;
  final double confidence;
  final DeadliftVariant variant;
  final int repetitions;
  final String feedback;
  final int predictionCount;
  final double deadliftEvidence;
  final double averageInferenceMs;

  bool get isDeadlift => label.trim().toLowerCase() == 'deadlift';
  bool get isUncertain => label == 'uncertain';
}

class FormUpFrameAnalysis {
  const FormUpFrameAnalysis({required this.snapshot, this.sessionResult});

  final PoseFrameSnapshot snapshot;
  final FormUpResult? sessionResult;
}

class FormUpAnalyzer {
  FormUpAnalyzer._(this._interpreter, this.contract)
    : _featureExtractor = PoseFeatureExtractor(
        minimumLandmarkLikelihood: contract.minimumLandmarkLikelihood,
      ),
      _classProbabilitySums = List<double>.filled(contract.labels.length, 0),
      _topClassVotes = List<int>.filled(contract.labels.length, 0),
      _topClassConfidenceSums = List<double>.filled(
        contract.labels.length,
        0,
      );

  final Interpreter _interpreter;
  final FormUpModelContract contract;
  final PoseFeatureExtractor _featureExtractor;
  final DeadliftMotionTracker _motionTracker = DeadliftMotionTracker();
  final Queue<List<double>> _frames = Queue<List<double>>();
  final List<double> _classProbabilitySums;
  final List<int> _topClassVotes;
  final List<double> _topClassConfidenceSums;

  Duration? _lastFrameTimestamp;
  int _samplesSincePrediction = 0;
  int _predictionCount = 0;
  int _deadliftWindowVotes = 0;
  int _consecutivePoseGaps = 0;
  double _inferenceTimeTotalMs = 0;
  DeadliftMotionResult? _lastMotionResult;

  static Future<FormUpAnalyzer> load() async {
    final metadata =
        jsonDecode(
              await rootBundle.loadString(
                'assets/models/classifier_metadata.json',
              ),
            )
            as Map<String, dynamic>;
    final contract = FormUpModelContract.fromJson(metadata);
    final interpreter = await Interpreter.fromAsset(
      'assets/models/deadlift_classifier.tflite',
    );
    try {
      contract.validateInterpreter(interpreter);
      return FormUpAnalyzer._(interpreter, contract);
    } catch (_) {
      interpreter.close();
      rethrow;
    }
  }

  Duration get sampleInterval => contract.sampleInterval;

  FormUpFrameAnalysis? addPose(
    Pose pose,
    double imageWidth,
    double imageHeight, {
    required Duration timestamp,
  }) {
    final previousTimestamp = _lastFrameTimestamp;
    if (previousTimestamp != null) {
      if (timestamp < previousTimestamp) {
        _resetTemporalWindow(resetTimestamp: true);
      } else if (timestamp - previousTimestamp < sampleInterval) {
        return null;
      }
    }
    _lastFrameTimestamp = timestamp;

    final featureFrame = _featureExtractor.extract(
      pose,
      imageWidth,
      imageHeight,
      timestamp: timestamp,
    );
    if (featureFrame == null) {
      registerPoseGap(timestamp);
      return null;
    }
    _consecutivePoseGaps = 0;

    _lastMotionResult = _motionTracker.update(
      DeadliftMotionSample.fromMetrics(
        featureFrame.ruleMetrics,
        poseQuality: featureFrame.snapshot.quality,
      ),
    );

    final rawFrame = contract.featureNames
        .map((name) => featureFrame.features[name]!)
        .toList(growable: false);
    _frames.addLast(rawFrame);
    if (_frames.length > contract.sequenceLength) {
      _frames.removeFirst();
    }
    _samplesSincePrediction++;

    FormUpResult? currentResult;
    if (_frames.length == contract.sequenceLength &&
        (_predictionCount == 0 ||
            _samplesSincePrediction >= contract.predictionStrideFrames)) {
      _predictCurrentWindow();
      _samplesSincePrediction = 0;
      currentResult = finishSession();
    }

    return FormUpFrameAnalysis(
      snapshot: featureFrame.snapshot,
      sessionResult: currentResult,
    );
  }

  void registerPoseGap(Duration timestamp) {
    _lastFrameTimestamp = timestamp;
    _consecutivePoseGaps++;
    if (_consecutivePoseGaps >= 3) {
      _resetTemporalWindow(resetTimestamp: false);
      _motionTracker.resetMotion();
      _consecutivePoseGaps = 0;
    }
  }

  FormUpResult? finishSession() {
    if (_predictionCount == 0) return null;

    var bestClassIndex = 0;
    for (var index = 1; index < _classProbabilitySums.length; index++) {
      if (_classProbabilitySums[index] >
          _classProbabilitySums[bestClassIndex]) {
        bestClassIndex = index;
      }
    }

    final deadliftIndex = contract.deadliftClassIndex!;
    final deadliftVotes = _deadliftWindowVotes;
    final deadliftEvidence =
        _classProbabilitySums[deadliftIndex] / _predictionCount;
    final deadliftVoteRatio = deadliftVotes / _predictionCount;
    final movementObserved =
        _motionTracker.repetitions > 0 || _motionTracker.minimumHipAngle < 155;
    final shortSessionEvidence =
        _predictionCount <= 2 && deadliftVotes >= 1 && deadliftEvidence >= 0.35;
    final deadliftDetected =
        movementObserved &&
        (shortSessionEvidence ||
            (deadliftEvidence >=
                    contract.sessionDeadliftProbabilityThreshold &&
                (bestClassIndex == deadliftIndex ||
                    deadliftVoteRatio >=
                        contract.sessionDeadliftVoteRatioThreshold)));

    final selectedClassIndex = deadliftDetected ? deadliftIndex : bestClassIndex;
    final averageProbability =
        _classProbabilitySums[selectedClassIndex] / _predictionCount;
    final positiveVoteCount = _topClassVotes[selectedClassIndex];
    final positiveVoteAverage =
        positiveVoteCount == 0
            ? averageProbability
            : _topClassConfidenceSums[selectedClassIndex] / positiveVoteCount;

    final label =
        !deadliftDetected &&
                positiveVoteAverage < contract.confidenceThreshold &&
                averageProbability < contract.confidenceThreshold * 0.65
            ? 'uncertain'
            : contract.labels[selectedClassIndex]!;
    final motion = _lastMotionResult;

    return FormUpResult(
      label: label,
      confidence: positiveVoteAverage.clamp(0, 1).toDouble(),
      variant: motion?.variant ?? _motionTracker.variant,
      repetitions: _motionTracker.repetitions,
      feedback:
          motion?.feedback ??
          'Movimento analisado. Ative o modo treinamento para revisar os detalhes.',
      predictionCount: _predictionCount,
      deadliftEvidence: deadliftEvidence.clamp(0, 1).toDouble(),
      averageInferenceMs:
          _predictionCount == 0
              ? 0
              : _inferenceTimeTotalMs / _predictionCount,
    );
  }

  void resetSequence() {
    _resetTemporalWindow(resetTimestamp: true);
    _motionTracker.resetMotion();
  }

  void resetSession() {
    _resetTemporalWindow(resetTimestamp: true);
    _motionTracker.resetMotion(preserveRepetitions: false);
    for (var index = 0; index < _classProbabilitySums.length; index++) {
      _classProbabilitySums[index] = 0;
      _topClassVotes[index] = 0;
      _topClassConfidenceSums[index] = 0;
    }
    _predictionCount = 0;
    _deadliftWindowVotes = 0;
    _consecutivePoseGaps = 0;
    _inferenceTimeTotalMs = 0;
    _lastMotionResult = null;
  }

  void close() => _interpreter.close();

  void _predictCurrentWindow() {
    final input = [
      _frames
          .map(
            (frame) => List<double>.generate(
              frame.length,
              (index) =>
                  (frame[index] - contract.mean[index]) /
                  contract.scale[index],
              growable: false,
            ),
          )
          .toList(growable: false),
    ];
    final output = [List<double>.filled(contract.labels.length, 0)];
    final stopwatch = Stopwatch()..start();
    _interpreter.run(input, output);
    stopwatch.stop();
    _inferenceTimeTotalMs +=
        stopwatch.elapsedMicroseconds / Duration.microsecondsPerMillisecond;

    final probabilities = output.first;
    if (probabilities.any((value) => !value.isFinite)) {
      throw StateError('O modelo retornou probabilidades inválidas.');
    }
    var classIndex = 0;
    for (var index = 0; index < probabilities.length; index++) {
      _classProbabilitySums[index] += probabilities[index];
      if (probabilities[index] > probabilities[classIndex]) {
        classIndex = index;
      }
    }
    final confidence = probabilities[classIndex];
    final deadliftIndex = contract.deadliftClassIndex!;
    if (probabilities[deadliftIndex] >=
        contract.deadliftProbabilityThreshold) {
      _deadliftWindowVotes++;
    }
    if (confidence >= contract.confidenceThreshold) {
      _topClassVotes[classIndex]++;
      _topClassConfidenceSums[classIndex] += confidence;
    }
    _predictionCount++;
  }

  void _resetTemporalWindow({required bool resetTimestamp}) {
    _frames.clear();
    _featureExtractor.reset();
    _samplesSincePrediction = 0;
    if (resetTimestamp) _lastFrameTimestamp = null;
  }

}
