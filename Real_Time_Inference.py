"""Real-time FormUp MVP for deadlift recognition and form feedback."""

import argparse
import json
import time
from pathlib import Path
from typing import Any, List

import cv2
import joblib
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model

from checkRules import (
    DeadliftAnalysis,
    DeadliftState,
    DeadliftVariant,
    analyze_deadlift,
    detect_deadlift_variant,
)
from pose_features import (
    FEATURE_NAMES,
    POSE_LANDMARKS,
    build_features,
    build_rule_angles,
)


MODEL_DIRECTORY = Path(__file__).parent / "files" / "GRU_model_7"
SEQUENCE_LENGTH = 25
PREDICTION_INTERVAL_SECONDS = 0.5
SAMPLE_INTERVAL_SECONDS = 1 / 6
CONFIDENCE_THRESHOLD = 0.7
NO_EXERCISE_CLASSES = {"Sitting", "Walking", "Standing Still"}


def load_artifacts(
    model_directory: Path = MODEL_DIRECTORY,
    model_name: str = "GRU_model_7.h5",
):
    try:
        model = load_model(model_directory / model_name)
        scaler = joblib.load(model_directory / "real_time_scaler.pkl")
        with (model_directory / "encoded_labels.json").open(
            "r", encoding="utf-8"
        ) as labels_file:
            labels = {int(key): value for key, value in json.load(labels_file).items()}
        threshold_path = model_directory / "confidence_threshold.json"
        confidence_threshold = (
            json.loads(threshold_path.read_text(encoding="utf-8"))[
                "confidence_threshold"
            ]
            if threshold_path.exists()
            else CONFIDENCE_THRESHOLD
        )
    except (FileNotFoundError, OSError, ValueError) as error:
        raise RuntimeError(
            f"Could not load FormUp model artifacts from {model_directory}"
        ) from error
    return model, scaler, labels, float(confidence_threshold)


def stabilize_landmarks(previous: Any, current: Any):
    if previous is None:
        return [
            {
                "x": landmark.x,
                "y": landmark.y,
                "z": landmark.z,
                "visibility": landmark.visibility,
            }
            for landmark in current
        ]

    for index, landmark in enumerate(current):
        previous[index]["x"] = 0.7 * previous[index]["x"] + 0.3 * landmark.x
        previous[index]["y"] = 0.7 * previous[index]["y"] + 0.3 * landmark.y
        previous[index]["z"] = 0.7 * previous[index]["z"] + 0.3 * landmark.z
        previous[index]["visibility"] = (
            0.7 * previous[index]["visibility"] + 0.3 * landmark.visibility
        )
    return previous


def features_from_landmarks(landmarks: List[dict]):
    points = {
        name: [landmarks[index]["x"], landmarks[index]["y"]]
        for name, index in POSE_LANDMARKS.items()
    }
    features = build_features(points)
    return features, build_rule_angles(points, features)


def draw_status(
    image,
    prediction_label: str,
    confidence: float,
    analysis: DeadliftAnalysis,
    confidence_threshold: float,
):
    height, width, _ = image.shape
    cv2.rectangle(image, (0, 0), (width, 160), (30, 30, 30), -1)
    color = (0, 255, 0) if confidence >= confidence_threshold else (0, 0, 255)
    cv2.putText(
        image,
        f"Activity: {prediction_label}",
        (15, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
    )
    cv2.putText(
        image,
        f"Confidence: {confidence:.2f}",
        (15, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2,
    )
    if prediction_label == "Deadlift":
        cv2.putText(
            image,
            f"Variation: {analysis.variant.value}",
            (15, 102),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            image,
            f"Reps: {analysis.reps} | {analysis.feedback}",
            (15, 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0) if analysis.posture_correct else (0, 0, 255),
            2,
        )


def run(
    source: int | str = 0,
    model_directory: Path = MODEL_DIRECTORY,
    model_name: str = "GRU_model_7.h5",
):
    model, scaler, labels, confidence_threshold = load_artifacts(
        model_directory, model_name
    )
    pose_module = mp.solutions.pose
    pose = pose_module.Pose(
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
        model_complexity=1,
    )
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        pose.close()
        raise RuntimeError(f"Could not open video source: {source}")

    source_fps = capture.get(cv2.CAP_PROP_FPS)
    frame_skip = (
        max(1, round(source_fps * SAMPLE_INTERVAL_SECONDS))
        if not isinstance(source, int) and source_fps > 0
        else 1
    )
    source_frame_index = 0
    last_sample_time = 0.0
    frame_sequence = []
    stable_landmarks = None
    last_prediction_time = 0.0
    prediction_label = "No Person Detected"
    confidence = 0.0
    analysis = DeadliftAnalysis(
        True,
        DeadliftState.READY,
        0,
        "Waiting",
        DeadliftVariant.CONVENTIONAL,
    )

    try:
        while capture.isOpened():
            received, frame = capture.read()
            if not received:
                break
            source_frame_index += 1
            if isinstance(source, int):
                now = time.monotonic()
                if now - last_sample_time < SAMPLE_INTERVAL_SECONDS:
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    continue
                last_sample_time = now
            elif source_frame_index % frame_skip != 0:
                continue

            frame = cv2.flip(frame, 1) if isinstance(source, int) else frame
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)

            if not results.pose_landmarks:
                prediction_label = "No Person Detected"
                confidence = 0.0
                frame_sequence.clear()
                stable_landmarks = None
                draw_status(
                    frame,
                    prediction_label,
                    confidence,
                    analysis,
                    confidence_threshold,
                )
                cv2.imshow("FormUp - Deadlift", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            stable_landmarks = stabilize_landmarks(
                stable_landmarks, results.pose_landmarks.landmark
            )
            try:
                current_features, rule_angles = features_from_landmarks(
                    stable_landmarks
                )
            except (KeyError, ValueError, ZeroDivisionError) as error:
                print(f"Skipping invalid pose frame: {error}")
                frame_sequence.clear()
                continue

            frame_sequence.append(
                np.asarray(
                    [current_features[name] for name in FEATURE_NAMES],
                    dtype=np.float32,
                )
            )
            del frame_sequence[:-SEQUENCE_LENGTH]

            now = time.monotonic()
            if (
                len(frame_sequence) == SEQUENCE_LENGTH
                and now - last_prediction_time >= PREDICTION_INTERVAL_SECONDS
            ):
                sequence = np.asarray(frame_sequence)
                scaled = scaler.transform(sequence).reshape(
                    1, SEQUENCE_LENGTH, len(FEATURE_NAMES)
                )
                probabilities = model.predict(scaled, verbose=0)[0]
                class_index = int(np.argmax(probabilities))
                confidence = float(probabilities[class_index])
                predicted_label = labels[class_index]
                last_prediction_time = now

                if confidence < confidence_threshold:
                    prediction_label = "Uncertain"
                elif predicted_label == "deadlift":
                    prediction_label = "Deadlift"
                    variant = detect_deadlift_variant(
                        {**current_features, **rule_angles}
                    )
                    analysis = analyze_deadlift(
                        rule_angles,
                        analysis.state,
                        analysis.reps,
                        variant,
                    )
                elif predicted_label in NO_EXERCISE_CLASSES:
                    prediction_label = "No Exercise"
                else:
                    prediction_label = "Not Deadlift"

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
            cv2.imshow("FormUp - Deadlift", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        pose.close()
        cv2.destroyAllWindows()


def parse_source(value: str):
    return int(value) if value.isdigit() else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the FormUp deadlift MVP.")
    parser.add_argument(
        "--source",
        default="0",
        help="Webcam index or path to a video file.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=MODEL_DIRECTORY,
        help="Directory containing the model, scaler, labels, and optional threshold.",
    )
    parser.add_argument(
        "--model-name",
        default="GRU_model_7.h5",
        help="Model filename within --model-dir.",
    )
    args = parser.parse_args()
    run(parse_source(args.source), args.model_dir, args.model_name)
