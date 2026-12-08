/// Build-time switches for optional FormUp training visualizations.
///
/// Examples:
///   flutter run --dart-define=FORMUP_ENABLE_TRAINING_MODE=false
///   flutter build apk --release \
///     --dart-define=FORMUP_ENABLE_POSE_OVERLAY=false \
///     --dart-define=FORMUP_ENABLE_ANGLE_OVERLAY=false
abstract final class FormUpFeatureFlags {
  static const bool enableTrainingMode = bool.fromEnvironment(
    'FORMUP_ENABLE_TRAINING_MODE',
    defaultValue: true,
  );

  static const bool defaultTrainingMode = bool.fromEnvironment(
    'FORMUP_DEFAULT_TRAINING_MODE',
    defaultValue: false,
  );

  static const bool enablePoseOverlay = bool.fromEnvironment(
    'FORMUP_ENABLE_POSE_OVERLAY',
    defaultValue: true,
  );

  static const bool enableAngleOverlay = bool.fromEnvironment(
    'FORMUP_ENABLE_ANGLE_OVERLAY',
    defaultValue: true,
  );

  static const bool enableTechnicalMetrics = bool.fromEnvironment(
    'FORMUP_ENABLE_TECHNICAL_METRICS',
    defaultValue: true,
  );

  /// Protects the device from unbounded recordings and post-processing.
  /// Set to 0 to disable the automatic limit.
  static const int maximumRecordingSeconds = int.fromEnvironment(
    'FORMUP_MAX_RECORDING_SECONDS',
    defaultValue: 90,
  );
}
