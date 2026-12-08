import math

import pytest

from checkRules import (
    DeadliftMotionTracker,
    DeadliftState,
    DeadliftVariant,
    analyze_deadlift,
    detect_deadlift_variant,
)
from pose_features import FEATURE_NAMES, build_features, build_rule_metrics


def _points():
    return {
        "left_shoulder": (0.4, 0.2),
        "right_shoulder": (0.6, 0.2),
        "left_elbow": (0.35, 0.35),
        "right_elbow": (0.65, 0.35),
        "left_wrist": (0.3, 0.5),
        "right_wrist": (0.7, 0.5),
        "left_hip": (0.43, 0.5),
        "right_hip": (0.57, 0.5),
        "left_knee": (0.43, 0.7),
        "right_knee": (0.57, 0.7),
        "left_ankle": (0.4, 0.9),
        "right_ankle": (0.6, 0.9),
    }


def _motion(hip, knee, *, torso_lean=10.0, stance=1.0, symmetry=1.0):
    return {
        "left_hip_angle": float(hip),
        "right_hip_angle": float(hip),
        "left_knee_angle": float(knee),
        "right_knee_angle": float(knee),
        "torso_lean": float(torso_lean),
        "stance_width_ratio": float(stance),
        "knee_symmetry": float(symmetry),
    }


def test_feature_builder_preserves_model_width_and_order():
    features = build_features(_points())
    assert len(FEATURE_NAMES) == 21
    assert list(features) == FEATURE_NAMES
    assert all(math.isfinite(value) for value in features.values())


def test_rule_metrics_do_not_call_hip_flexion_spinal_curvature():
    features = build_features(_points())
    metrics = build_rule_metrics(_points(), features)
    assert "torso_lean" in metrics
    assert "torso_angle" not in metrics


def test_stateful_deadlift_tracker_completes_one_rep():
    tracker = DeadliftMotionTracker()
    tracker.update(_motion(170, 175))
    descending = tracker.update(_motion(145, 150))
    bottom = tracker.update(_motion(110, 135))
    ascending = tracker.update(_motion(122, 142))
    lockout = tracker.update(_motion(162, 170, torso_lean=12))

    assert descending.state == DeadliftState.DESCENDING
    assert bottom.state == DeadliftState.DESCENDING
    assert ascending.state == DeadliftState.ASCENDING
    assert lockout.state == DeadliftState.LOCKOUT
    assert lockout.reps == 1


def test_hip_flexion_does_not_produce_false_neutral_back_warning():
    result = analyze_deadlift(
        {
            **_motion(100, 140, torso_lean=20),
            # Legacy model feature intentionally ignored by the rule engine.
            "torso_angle": 100.0,
        }
    )
    assert "back" not in result.feedback.casefold()
    assert "spine" not in result.feedback.casefold()


def test_low_pose_quality_is_reported_as_capture_problem():
    result = analyze_deadlift(_motion(130, 145), pose_quality=0.4)
    assert not result.posture_correct
    assert "visible" in result.feedback.casefold()


def test_deadlift_variations_are_detected_from_pose_geometry():
    assert detect_deadlift_variant(_motion(120, 140, stance=1.6)) == DeadliftVariant.SUMO
    assert detect_deadlift_variant(_motion(130, 155, stance=1.0)) == DeadliftVariant.ROMANIAN
    assert (
        detect_deadlift_variant(_motion(100, 135, stance=1.0))
        == DeadliftVariant.CONVENTIONAL
    )


def test_shared_feature_fixture_matches_flutter_contract():
    import json
    from pathlib import Path

    fixture = json.loads(
        (Path(__file__).parent / "test_data/feature_contract_fixture.json").read_text()
    )
    actual = build_features(fixture["points"])
    for name in FEATURE_NAMES:
        assert actual[name] == pytest.approx(
            fixture["expected_features"][name], abs=fixture["tolerance"]
        )
