"""Desktop validation runner for FormUp Keras training artifacts.

This is a development/review utility. The Flutter application remains the
mobile deployment target.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model

from checkRules import DeadliftAnalysis, DeadliftMotionTracker
from pose_features import FEATURE_NAMES, POSE_LANDMARKS, build_features, build_rule_metrics

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = ROOT / "artifacts/formup_candidate"
NO_EXERCISE_CLASSES = {"sitting", "walking", "standing still", "other"}


def load_artifacts(model_directory: Path):
    model_path = model_directory / "selected_model.keras"
    metadata_path = model_directory / "export/classifier_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Export metadata not found at {metadata_path}. Run export_tflite_model.py first."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("feature_names") != FEATURE_NAMES:
        raise ValueError("Model feature order is incompatible with this runtime.")
    model = load_model(model_path)
    mean = np.asarray(metadata["mean"], dtype=np.float32)
    scale = np.asarray(metadata["scale"], dtype=np.float32)
    labels = {int(key): str(value) for key, value in metadata["labels"].items()}
    return model, metadata, mean, scale, labels


def stabilize_landmarks(previous: list[dict[str, float]] | None, current: Any):
    values = [
        {
            "x": float(landmark.x),
            "y": float(landmark.y),
            "z": float(landmark.z),
            "visibility": float(landmark.visibility),
        }
        for landmark in current
    ]
    if previous is None:
        return values
    for index, landmark in enumerate(values):
        for coordinate in ("x", "y", "z", "visibility"):
            landmark[coordinate] = (
                0.7 * previous[index][coordinate] + 0.3 * landmark[coordinate]
            )
    return values




def raw_landmarks_are_usable(current: Any, minimum_visibility: float) -> bool:
    return all(
        math.isfinite(float(current[index].visibility))
        and float(current[index].visibility) >= minimum_visibility
        for index in POSE_LANDMARKS.values()
    )

def features_from_landmarks(
    landmarks: list[dict[str, float]], minimum_visibility: float
):
    required = [landmarks[index] for index in POSE_LANDMARKS.values()]
    if any(item["visibility"] < minimum_visibility for item in required):
        return None
    points = {
        name: (landmarks[index]["x"], landmarks[index]["y"])
        for name, index in POSE_LANDMARKS.items()
    }
    features = build_features(points)
    quality = float(np.mean([item["visibility"] for item in required]))
    return features, build_rule_metrics(points, features), quality


def draw_status(
    image,
    prediction_label: str,
    confidence: float,
    analysis: DeadliftAnalysis | None,
    confidence_threshold: float,
):
    height, width, _ = image.shape
    del height
    cv2.rectangle(image, (0, 0), (width, 165), (30, 30, 30), -1)
    color = (0, 255, 0) if confidence >= confidence_threshold else (0, 180, 255)
    cv2.putText(
        image,
        f"Activity: {prediction_label}",
        (15, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        color,
        2,
    )
    cv2.putText(
        image,
        f"Confidence: {confidence:.2f}",
        (15, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 0),
        2,
    )
    if prediction_label == "Deadlift" and analysis is not None:
        cv2.putText(
            image,
            f"Variation: {analysis.variant.value}",
            (15, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            image,
            f"Reps: {analysis.reps} | {analysis.feedback}",
            (15, 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 255, 0) if analysis.posture_correct else (0, 180, 255),
            2,
        )


def run(source: int | str = 0, model_directory: Path = DEFAULT_MODEL_DIR):
    model, metadata, mean, scale, labels = load_artifacts(model_directory)
    sequence_length = int(metadata["sequence_length"])
    sample_fps = float(metadata["sample_fps"])
    sample_interval_seconds = 1.0 / sample_fps
    prediction_stride = int(metadata.get("prediction_stride_frames", 3))
    confidence_threshold = float(metadata["confidence_threshold"])
    deadlift_probability_threshold = float(
        metadata.get("deadlift_probability_threshold", confidence_threshold)
    )
    minimum_visibility = float(metadata.get("minimum_landmark_likelihood", 0.35))
    deadlift_label = str(metadata.get("deadlift_label", "deadlift")).casefold()
    deadlift_index = next(
        index for index, label in labels.items() if label.casefold() == deadlift_label
    )

    pose_module = mp.solutions.pose
    pose = pose_module.Pose(
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
        model_complexity=1,
        smooth_landmarks=True,
    )
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        pose.close()
        raise RuntimeError(f"Could not open video source: {source}")

    frame_sequence: deque[np.ndarray] = deque(maxlen=sequence_length)
    stable_landmarks = None
    prediction_label = "No person detected"
    confidence = 0.0
    samples_since_prediction = 0
    last_webcam_sample = 0.0
    next_video_sample_ms = 0.0
    decoded_frame_index = -1
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    motion_tracker = DeadliftMotionTracker()
    analysis: DeadliftAnalysis | None = None

    try:
        while capture.isOpened():
            received, frame = capture.read()
            if not received:
                break
            decoded_frame_index += 1
            if isinstance(source, int):
                now = time.monotonic()
                if now - last_webcam_sample < sample_interval_seconds:
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    continue
                last_webcam_sample = now
                frame = cv2.flip(frame, 1)
            else:
                timestamp_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                if not math.isfinite(timestamp_ms) or timestamp_ms <= 0:
                    timestamp_ms = (
                        decoded_frame_index * 1000.0 / source_fps
                        if math.isfinite(source_fps) and source_fps > 0
                        else decoded_frame_index * 1000.0 / sample_fps
                    )
                if timestamp_ms + 0.5 < next_video_sample_ms:
                    continue
                next_video_sample_ms += 1000.0 / sample_fps
                while next_video_sample_ms <= timestamp_ms:
                    next_video_sample_ms += 1000.0 / sample_fps

            results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if not results.pose_landmarks:
                prediction_label = "No person detected"
                confidence = 0.0
                frame_sequence.clear()
                stable_landmarks = None
                samples_since_prediction = 0
                motion_tracker.reset(preserve_repetitions=True)
            elif not raw_landmarks_are_usable(
                results.pose_landmarks.landmark, minimum_visibility
            ):
                prediction_label = "Low pose quality"
                confidence = 0.0
                frame_sequence.clear()
                stable_landmarks = None
                samples_since_prediction = 0
            else:
                stable_landmarks = stabilize_landmarks(
                    stable_landmarks, results.pose_landmarks.landmark
                )
                extracted = features_from_landmarks(
                    stable_landmarks, minimum_visibility
                )
                if extracted is None:
                    prediction_label = "Low pose quality"
                    frame_sequence.clear()
                    stable_landmarks = None
                    samples_since_prediction = 0
                else:
                    current_features, rule_metrics, pose_quality = extracted
                    analysis = motion_tracker.update(
                        rule_metrics, pose_quality=pose_quality
                    )
                    frame_sequence.append(
                        np.asarray(
                            [current_features[name] for name in FEATURE_NAMES],
                            dtype=np.float32,
                        )
                    )
                    samples_since_prediction += 1

                    if len(frame_sequence) == sequence_length and (
                        samples_since_prediction >= prediction_stride
                    ):
                        raw = np.asarray(frame_sequence, dtype=np.float32)
                        scaled = ((raw - mean) / scale).reshape(
                            1, sequence_length, len(FEATURE_NAMES)
                        )
                        probabilities = model.predict(scaled, verbose=0)[0]
                        class_index = int(np.argmax(probabilities))
                        confidence = float(probabilities[class_index])
                        predicted_label = labels[class_index]
                        samples_since_prediction = 0
                        if predicted_label.casefold() == deadlift_label:
                            prediction_label = (
                                "Deadlift"
                                if float(probabilities[deadlift_index])
                                >= deadlift_probability_threshold
                                else "Uncertain"
                            )
                        elif confidence < confidence_threshold:
                            prediction_label = "Uncertain"
                        elif predicted_label.casefold() in NO_EXERCISE_CLASSES:
                            prediction_label = "No exercise"
                        else:
                            prediction_label = predicted_label

                mp.solutions.drawing_utils.draw_landmarks(
                    frame, results.pose_landmarks, pose_module.POSE_CONNECTIONS
                )

            draw_status(
                frame,
                prediction_label,
                confidence,
                analysis,
                confidence_threshold,
            )
            cv2.imshow("FormUp - development validation", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        pose.close()
        cv2.destroyAllWindows()


def parse_source(value: str):
    return int(value) if value.isdigit() else value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0", help="Webcam index or video path.")
    parser.add_argument(
        "--model-dir", type=Path, default=DEFAULT_MODEL_DIR
    )
    args = parser.parse_args()
    run(parse_source(args.source), args.model_dir.resolve())


if __name__ == "__main__":
    main()
