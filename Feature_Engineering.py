import os

import pandas as pd

from pose_features import (
    FEATURE_NAMES,
    POSE_LANDMARKS,
    build_features,
    landmarks_from_row,
)


def process_csv_revised(input_csv, output_csv):
    print(f"Processing {input_csv} -> {output_csv}")
    df = pd.read_csv(input_csv)
    required_columns = {"frame_index", "video_id", "label"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"{input_csv} is missing required columns: "
            f"{', '.join(sorted(missing_columns))}. Regenerate keypoints with MediaPipe.py."
        )

    left_hip_visibility = f"v{POSE_LANDMARKS['left_hip']}"
    right_hip_visibility = f"v{POSE_LANDMARKS['right_hip']}"
    df = df[
        (df[left_hip_visibility] > 0.5)
        & (df[right_hip_visibility] > 0.5)
    ].copy()
    df = df.sort_values(
        ["label", "video_id", "frame_index"], kind="stable"
    )

    feature_rows = []
    for (_, video_id), video in df.groupby(
        ["label", "video_id"], sort=False
    ):
        previous_landmarks = None
        previous_frame_index = None
        for row in video.to_dict(orient="records"):
            frame_index = int(row["frame_index"])
            landmarks = landmarks_from_row(row)
            if (
                previous_landmarks is not None
                and previous_frame_index is not None
                and frame_index - previous_frame_index == 1
            ):
                landmarks = {
                    name: (
                        0.7 * previous_landmarks[name][0] + 0.3 * point[0],
                        0.7 * previous_landmarks[name][1] + 0.3 * point[1],
                    )
                    for name, point in landmarks.items()
                }

            feature_rows.append(
                {
                    **build_features(landmarks),
                    "frame_index": frame_index,
                    "video_id": video_id,
                    "label": row["label"],
                }
            )
            previous_landmarks = landmarks
            previous_frame_index = frame_index

    final_df = pd.DataFrame(
        feature_rows,
        columns=[*FEATURE_NAMES, "frame_index", "video_id", "label"],
    )
    output_directory = os.path.dirname(output_csv)
    if output_directory:
        os.makedirs(output_directory, exist_ok=True)
    final_df.to_csv(output_csv, index=False)
    print(f"Saved {output_csv}, shape={final_df.shape}")


if __name__ == "__main__":
    process_csv_revised(
        "dataset/keypoints/dataset_train.csv",
        "dataset/angles/angles_train.csv",
    )
    process_csv_revised(
        "dataset/keypoints/dataset_val.csv",
        "dataset/angles/angles_val.csv",
    )
    process_csv_revised(
        "dataset/keypoints/dataset_test.csv",
        "dataset/angles/angles_test.csv",
    )
