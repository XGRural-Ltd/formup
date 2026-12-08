"""Canonical FormUp pose feature definitions shared by training and inference.

The 21-feature order is a public contract with the Flutter application and must
not be changed without incrementing FEATURE_SCHEMA_VERSION and retraining the
model. ``torso_angle`` is retained only for backward compatibility with the
current model: it is a hip-flexion angle, not a measure of spinal curvature.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np

FEATURE_SCHEMA_VERSION = "1.0.0"
SAMPLE_FPS = 6.0
SEQUENCE_LENGTH = 25

POSE_LANDMARKS = {
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}

ANGLE_DEFINITIONS = {
    "left_elbow_angle": ("left_shoulder", "left_elbow", "left_wrist"),
    "right_elbow_angle": ("right_shoulder", "right_elbow", "right_wrist"),
    "left_knee_angle": ("left_hip", "left_knee", "left_ankle"),
    "right_knee_angle": ("right_hip", "right_knee", "right_ankle"),
    "right_hip_angle": ("right_shoulder", "right_hip", "right_knee"),
    "shoulder_angle": ("left_elbow", "left_shoulder", "right_shoulder"),
    "hip_angle": ("left_knee", "left_hip", "right_hip"),
    # Compatibility feature. This is hip flexion and must never be described
    # to a user as spinal curvature or "neutral back".
    "torso_angle": ("left_shoulder", "left_hip", "left_knee"),
}

DISTANCE_DEFINITIONS = {
    "right_hand_to_right_hip_dist": ("right_wrist", "right_hip"),
    "left_hand_to_left_hip_dist": ("left_wrist", "left_hip"),
    "feet_distance": ("left_ankle", "right_ankle"),
}

EXTRA_FEATURES = [
    "elbow_symmetry",
    "knee_symmetry",
    "left_hand_to_shoulder_vertical",
    "right_hand_to_shoulder_vertical",
    "left_elbow_to_hip_vertical",
    "right_elbow_to_hip_vertical",
    "left_ankle_to_knee_horizontal",
    "right_ankle_to_knee_horizontal",
    "torso_lean",
    "stance_width_ratio",
]

FEATURE_NAMES = list(ANGLE_DEFINITIONS) + list(DISTANCE_DEFINITIONS) + EXTRA_FEATURES


def calculate_angle(
    point_a: Sequence[float],
    point_b: Sequence[float],
    point_c: Sequence[float],
) -> float:
    """Return the 2-D angle at ``point_b`` in degrees.

    The implementation intentionally mirrors the Dart runtime calculation.
    """

    a = np.asarray(point_a[:2], dtype=float)
    b = np.asarray(point_b[:2], dtype=float)
    c = np.asarray(point_c[:2], dtype=float)
    ba = a - b
    bc = c - b
    denominator = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if denominator <= 1e-9:
        return 0.0
    cosine_angle = float(np.dot(ba, bc) / denominator)
    return float(np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0))))


def calculate_distance(point_a: Sequence[float], point_b: Sequence[float]) -> float:
    return math.hypot(point_b[0] - point_a[0], point_b[1] - point_a[1])


def calculate_vertical_angle(
    point_a: Sequence[float], point_b: Sequence[float]
) -> float:
    """Return torso inclination relative to the image vertical axis."""

    dx = abs(point_b[0] - point_a[0])
    dy = abs(point_b[1] - point_a[1])
    if dy <= 1e-9:
        return 90.0
    return math.degrees(math.atan(dx / dy))


def calculate_symmetry(left_value: float, right_value: float) -> float:
    if left_value == 0 and right_value == 0:
        return 1.0
    return 1.0 - abs(left_value - right_value) / max(
        left_value, right_value, 1e-6
    )


def landmarks_from_row(
    row: Mapping[str, float],
) -> Dict[str, Tuple[float, float]]:
    """Read normalized x/y landmarks from a MediaPipe keypoint row."""

    return {
        name: (float(row[f"x{index}"]), float(row[f"y{index}"]))
        for name, index in POSE_LANDMARKS.items()
    }


def build_features(
    landmarks: Mapping[str, Sequence[float]],
) -> Dict[str, float]:
    """Build the exact ordered 21-feature vector used by FormUp."""

    missing = set(POSE_LANDMARKS).difference(landmarks)
    if missing:
        raise ValueError(f"Missing landmarks: {', '.join(sorted(missing))}")

    features: Dict[str, float] = {}
    for feature_name, (a, b, c) in ANGLE_DEFINITIONS.items():
        features[feature_name] = calculate_angle(
            landmarks[a], landmarks[b], landmarks[c]
        )

    for feature_name, (point_a, point_b) in DISTANCE_DEFINITIONS.items():
        features[feature_name] = calculate_distance(
            landmarks[point_a], landmarks[point_b]
        )

    features["elbow_symmetry"] = calculate_symmetry(
        features["left_elbow_angle"], features["right_elbow_angle"]
    )
    features["knee_symmetry"] = calculate_symmetry(
        features["left_knee_angle"], features["right_knee_angle"]
    )
    features["left_hand_to_shoulder_vertical"] = (
        landmarks["left_shoulder"][1] - landmarks["left_wrist"][1]
    )
    features["right_hand_to_shoulder_vertical"] = (
        landmarks["right_shoulder"][1] - landmarks["right_wrist"][1]
    )
    features["left_elbow_to_hip_vertical"] = (
        landmarks["left_hip"][1] - landmarks["left_elbow"][1]
    )
    features["right_elbow_to_hip_vertical"] = (
        landmarks["right_hip"][1] - landmarks["right_elbow"][1]
    )
    features["left_ankle_to_knee_horizontal"] = abs(
        landmarks["left_ankle"][0] - landmarks["left_knee"][0]
    )
    features["right_ankle_to_knee_horizontal"] = abs(
        landmarks["right_ankle"][0] - landmarks["right_knee"][0]
    )
    features["torso_lean"] = calculate_vertical_angle(
        landmarks["left_shoulder"], landmarks["left_hip"]
    )
    shoulder_width = calculate_distance(
        landmarks["left_shoulder"], landmarks["right_shoulder"]
    )
    features["stance_width_ratio"] = (
        features["feet_distance"] / shoulder_width if shoulder_width > 0 else 0.0
    )

    if list(features) != FEATURE_NAMES:
        raise AssertionError("Internal feature order no longer matches FEATURE_NAMES.")
    if not all(math.isfinite(value) for value in features.values()):
        raise ValueError("Feature extraction produced a non-finite value.")
    return features


def build_rule_metrics(
    landmarks: Mapping[str, Sequence[float]],
    features: Mapping[str, float],
) -> Dict[str, float]:
    """Build conservative motion metrics used for repetition tracking.

    These metrics describe 2-D joint geometry. They do not establish spinal
    neutrality and must not be presented as a clinical or safety diagnosis.
    """

    return {
        "left_hip_angle": calculate_angle(
            landmarks["left_shoulder"],
            landmarks["left_hip"],
            landmarks["left_knee"],
        ),
        "right_hip_angle": float(features["right_hip_angle"]),
        "left_knee_angle": float(features["left_knee_angle"]),
        "right_knee_angle": float(features["right_knee_angle"]),
        "torso_lean": float(features["torso_lean"]),
        "knee_symmetry": float(features["knee_symmetry"]),
        "stance_width_ratio": float(features["stance_width_ratio"]),
    }


# Backwards-compatible alias for older imports.
build_rule_angles = build_rule_metrics
