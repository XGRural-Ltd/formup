"""Conservative 2-D deadlift motion tracking for the FormUp MVP.

The rules count motion phases and provide review prompts. They do not establish
spinal neutrality, injury risk, or clinical correctness from a single camera.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping


class DeadliftState(str, Enum):
    READY = "ready"
    DESCENDING = "descending"
    ASCENDING = "ascending"
    LOCKOUT = "lockout"


class DeadliftVariant(str, Enum):
    CONVENTIONAL = "Conventional"
    SUMO = "Sumo"
    ROMANIAN = "Romanian (RDL)"


@dataclass(frozen=True)
class DeadliftAnalysis:
    posture_correct: bool
    state: DeadliftState
    reps: int
    feedback: str
    variant: DeadliftVariant
    minimum_hip_angle: float = 180.0


def _average(features: Mapping[str, float], left: str, right: str) -> float:
    return (float(features.get(left, 180.0)) + float(features.get(right, 180.0))) / 2


def detect_deadlift_variant(features: Mapping[str, float]) -> DeadliftVariant:
    """Estimate the MVP variation using stance and knee-flexion heuristics."""

    stance_width_ratio = float(features.get("stance_width_ratio", 1.0))
    knee_angle = _average(features, "left_knee_angle", "right_knee_angle")
    hip_angle = _average(features, "left_hip_angle", "right_hip_angle")
    if stance_width_ratio >= 1.45:
        return DeadliftVariant.SUMO
    if knee_angle >= 145 and hip_angle < 155:
        return DeadliftVariant.ROMANIAN
    return DeadliftVariant.CONVENTIONAL


def _bottom_threshold(variant: DeadliftVariant) -> float:
    return {
        DeadliftVariant.CONVENTIONAL: 118.0,
        DeadliftVariant.SUMO: 123.0,
        DeadliftVariant.ROMANIAN: 130.0,
    }[variant]


def _feedback(
    features: Mapping[str, float],
    state: DeadliftState,
    pose_quality: float,
) -> tuple[bool, str]:
    knee_symmetry = float(features.get("knee_symmetry", 1.0))
    torso_lean = float(features.get("torso_lean", 0.0))
    hip_angle = _average(features, "left_hip_angle", "right_hip_angle")
    if pose_quality < 0.55:
        return False, "Keep all required joints visible in the frame."
    if knee_symmetry < 0.72:
        return False, "Possible knee asymmetry; review the side-view replay."
    if state == DeadliftState.ASCENDING and hip_angle > 150 and torso_lean > 28:
        return True, "Finish the hip extension until the torso is upright."
    if state == DeadliftState.LOCKOUT:
        return True, "Repetition completed."
    return True, "Movement tracked; review the replay for technical details."


def analyze_deadlift(
    features: Mapping[str, float],
    state: DeadliftState = DeadliftState.READY,
    reps: int = 0,
    variant: DeadliftVariant | None = None,
    *,
    pose_quality: float = 1.0,
    minimum_hip_angle: float = 180.0,
) -> DeadliftAnalysis:
    """Compatibility state transition for one valid sampled pose frame."""

    hip_angle = _average(features, "left_hip_angle", "right_hip_angle")
    knee_angle = _average(features, "left_knee_angle", "right_knee_angle")
    torso_lean = float(features.get("torso_lean", 0.0))
    variant = variant or detect_deadlift_variant(features)
    minimum_hip_angle = min(minimum_hip_angle, hip_angle)

    next_state = state
    next_reps = reps
    bottom_threshold = _bottom_threshold(variant)
    if state == DeadliftState.READY and hip_angle < 150:
        next_state = DeadliftState.DESCENDING
    elif state == DeadliftState.DESCENDING and hip_angle <= bottom_threshold:
        next_state = DeadliftState.ASCENDING
    elif (
        state == DeadliftState.ASCENDING
        and hip_angle >= 158
        and knee_angle >= 150
        and torso_lean <= 28
    ):
        next_state = DeadliftState.LOCKOUT
    elif state == DeadliftState.LOCKOUT:
        next_reps += 1
        next_state = DeadliftState.READY
        minimum_hip_angle = 180.0

    posture_correct, feedback = _feedback(features, next_state, pose_quality)
    return DeadliftAnalysis(
        posture_correct=posture_correct,
        state=next_state,
        reps=next_reps,
        feedback=feedback,
        variant=variant,
        minimum_hip_angle=minimum_hip_angle,
    )


class DeadliftMotionTracker:
    """Stateful tracker used by offline and live Python inference."""

    def __init__(self) -> None:
        self.reset(preserve_repetitions=False)

    def reset(self, *, preserve_repetitions: bool = True) -> None:
        repetitions = getattr(self, "repetitions", 0) if preserve_repetitions else 0
        self.state = DeadliftState.READY
        self.repetitions = repetitions
        self.minimum_hip_angle = 180.0
        self._previous_hip_angle: float | None = None
        self._bottom_reached = False
        if not preserve_repetitions or not hasattr(self, "_variant_votes"):
            self._variant_votes = {variant: 0 for variant in DeadliftVariant}

    @property
    def variant(self) -> DeadliftVariant:
        return max(self._variant_votes, key=self._variant_votes.get)

    def update(
        self, features: Mapping[str, float], *, pose_quality: float = 1.0
    ) -> DeadliftAnalysis:
        hip_angle = _average(features, "left_hip_angle", "right_hip_angle")
        knee_angle = _average(features, "left_knee_angle", "right_knee_angle")
        torso_lean = float(features.get("torso_lean", 0.0))
        self.minimum_hip_angle = min(self.minimum_hip_angle, hip_angle)

        if hip_angle < 155:
            candidate = detect_deadlift_variant(features)
            self._variant_votes[candidate] += 1
        bottom_threshold = _bottom_threshold(self.variant)

        if self.state == DeadliftState.READY:
            if hip_angle < 150:
                self.state = DeadliftState.DESCENDING
                self.minimum_hip_angle = hip_angle
                self._bottom_reached = hip_angle <= bottom_threshold
        elif self.state == DeadliftState.DESCENDING:
            self.minimum_hip_angle = min(self.minimum_hip_angle, hip_angle)
            self._bottom_reached = self._bottom_reached or hip_angle <= bottom_threshold
            moving_up = (
                self._previous_hip_angle is not None
                and hip_angle >= self._previous_hip_angle + 3
            )
            if moving_up and (
                self._bottom_reached or self.minimum_hip_angle <= bottom_threshold + 8
            ):
                self.state = DeadliftState.ASCENDING
        elif self.state == DeadliftState.ASCENDING:
            if hip_angle >= 158 and knee_angle >= 150 and torso_lean <= 28:
                self.repetitions += 1
                self.state = DeadliftState.LOCKOUT
                self._bottom_reached = False
            elif hip_angle < self.minimum_hip_angle - 3:
                self.state = DeadliftState.DESCENDING
                self.minimum_hip_angle = hip_angle
        elif self.state == DeadliftState.LOCKOUT and hip_angle < 150:
            self.state = DeadliftState.DESCENDING
            self.minimum_hip_angle = hip_angle
            self._bottom_reached = hip_angle <= bottom_threshold

        self._previous_hip_angle = hip_angle
        posture_correct, feedback = _feedback(features, self.state, pose_quality)
        return DeadliftAnalysis(
            posture_correct=posture_correct,
            state=self.state,
            reps=self.repetitions,
            feedback=feedback,
            variant=self.variant,
            minimum_hip_angle=self.minimum_hip_angle,
        )


EXERCISE_RULES = {"deadlift": analyze_deadlift}
