import pandas as pd
import pytest

from Feature_Engineering import process_csv_revised
from pose_features import FEATURE_NAMES, build_features, landmarks_from_row
from training_pipeline import (
    create_sequences,
    load_feature_split,
    normalize_model_label,
    validate_group_splits,
    validate_video_splits,
)


def _feature_frames(video_id, label, frame_indices, subject_id=None):
    rows = []
    for frame_index in frame_indices:
        row = {name: float(frame_index) for name in FEATURE_NAMES}
        row.update(
            frame_index=frame_index,
            video_id=video_id,
            label=label,
        )
        if subject_id is not None:
            row["subject_id"] = subject_id
        rows.append(row)
    return rows


def test_sequences_sort_frames_and_break_on_missing_sample():
    rows = _feature_frames(
        "deadlift/one.mp4", "deadlift", [7, 1, 6, 4, 5, 2, 8]
    )
    df = pd.DataFrame(rows)

    sequences, labels = create_sequences(df, sequence_length=3, sequence_stride=1)

    assert sequences.shape == (3, 3, len(FEATURE_NAMES))
    assert labels.tolist() == ["deadlift"] * 3
    assert sequences[:, 0, 0].tolist() == [4.0, 5.0, 6.0]
    assert sequences[:, -1, 0].tolist() == [6.0, 7.0, 8.0]


def test_video_cannot_be_shared_between_splits():
    train = pd.DataFrame(_feature_frames("deadlift/one.mp4", "deadlift", [5]))
    validation = pd.DataFrame(_feature_frames("deadlift/one.mp4", "deadlift", [10]))

    with pytest.raises(ValueError, match="Video leakage"):
        validate_video_splits({"train": train, "validation": validation})



def test_subject_cannot_be_shared_between_splits():
    train = pd.DataFrame(
        _feature_frames("deadlift/one.mp4", "deadlift", [0], "person-01")
    )
    validation = pd.DataFrame(
        _feature_frames("deadlift/two.mp4", "deadlift", [0], "person-01")
    )

    with pytest.raises(ValueError, match="Subject leakage"):
        validate_group_splits({"train": train, "validation": validation})

def test_feature_engineering_preserves_temporal_order(tmp_path):
    rows = []
    for frame_index in [3, 2, 4]:
        row = {
            "frame_index": frame_index,
            "label": "deadlift",
            "video_id": "deadlift/one.mp4",
        }
        for landmark_index in range(33):
            row[f"x{landmark_index}"] = landmark_index / 100
            row[f"y{landmark_index}"] = (
                landmark_index / 100 + frame_index * landmark_index / 100000
            )
            row[f"z{landmark_index}"] = 0.0
            row[f"v{landmark_index}"] = 0.9
        rows.append(row)

    input_csv = tmp_path / "keypoints.csv"
    output_csv = tmp_path / "features.csv"
    pd.DataFrame(rows).to_csv(input_csv, index=False)

    process_csv_revised(str(input_csv), str(output_csv))

    features = pd.read_csv(output_csv)
    assert features["frame_index"].tolist() == [2, 3, 4]
    assert list(features.columns) == [
        *FEATURE_NAMES,
        "frame_index",
        "video_id",
        "label",
    ]
    first_points = landmarks_from_row(rows[1])
    second_points = landmarks_from_row(rows[0])
    smoothed_points = {
        name: (
            0.7 * first_points[name][0] + 0.3 * point[0],
            0.7 * first_points[name][1] + 0.3 * point[1],
        )
        for name, point in second_points.items()
    }
    expected = build_features(smoothed_points)
    assert features.loc[1, "left_knee_angle"] == pytest.approx(
        expected["left_knee_angle"]
    )


def test_feature_split_rejects_duplicate_frame_indices(tmp_path):
    rows = _feature_frames("deadlift/one.mp4", "deadlift", [5, 5])
    csv_path = tmp_path / "duplicate.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="duplicate frame_index"):
        load_feature_split(csv_path)


def test_model_labels_group_non_deadlift_activities_as_other():
    assert normalize_model_label("deadlift") == "deadlift"
    assert normalize_model_label(" Deadlift ") == "deadlift"
    assert normalize_model_label("squat") == "other"
    assert normalize_model_label("bench press") == "other"


def test_feature_split_uses_binary_model_labels(tmp_path):
    rows = _feature_frames("squat/one.mp4", "squat", [0, 1])
    csv_path = tmp_path / "squat.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    split = load_feature_split(csv_path)

    assert split["label"].unique().tolist() == ["other"]


def test_empty_sequence_output_has_expected_feature_width():
    df = pd.DataFrame(_feature_frames("deadlift/one.mp4", "deadlift", [5, 10]))

    sequences, labels = create_sequences(
        df, sequence_length=3, sequence_stride=1
    )

    assert sequences.shape == (0, 3, len(FEATURE_NAMES))
    assert labels.size == 0
