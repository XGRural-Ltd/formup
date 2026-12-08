"""Convert pose keypoints into the canonical FormUp 21-feature schema."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pose_features import FEATURE_NAMES, POSE_LANDMARKS, build_features, landmarks_from_row

DEFAULT_MIN_VISIBILITY = 0.35
OPTIONAL_METADATA_COLUMNS = [
    "timestamp_ms",
    "subject_id",
    "source_dataset",
    "camera_view",
    "form_label",
    "rep_id",
]


def _required_keypoint_columns() -> set[str]:
    columns: set[str] = set()
    for landmark_index in POSE_LANDMARKS.values():
        columns.update(
            {
                f"x{landmark_index}",
                f"y{landmark_index}",
                f"z{landmark_index}",
                f"v{landmark_index}",
            }
        )
    return columns


def process_csv_revised(
    input_csv: str | Path,
    output_csv: str | Path,
    *,
    minimum_visibility: float = DEFAULT_MIN_VISIBILITY,
    previous_frame_weight: float = 0.7,
) -> pd.DataFrame:
    """Create ordered model features and drop poses with unreliable joints.

    Frame indices are not renumbered after filtering. Consequently, a low-quality
    pose creates a temporal gap that ``training_pipeline.create_sequences`` will
    not bridge.
    """

    if not 0 <= minimum_visibility <= 1:
        raise ValueError("minimum_visibility must be between 0 and 1.")
    if not 0 <= previous_frame_weight < 1:
        raise ValueError("previous_frame_weight must be in [0, 1).")

    input_csv = Path(input_csv)
    output_csv = Path(output_csv)
    print(f"Processing {input_csv} -> {output_csv}")
    df = pd.read_csv(input_csv)
    required_columns = {
        "frame_index",
        "video_id",
        "label",
        *_required_keypoint_columns(),
    }
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"{input_csv} is missing required columns: "
            f"{', '.join(sorted(missing_columns))}. "
            "Regenerate keypoints with MediaPipe.py."
        )
    if df.empty:
        raise ValueError(f"{input_csv} contains no rows.")

    df = df.copy()
    df["frame_index"] = pd.to_numeric(df["frame_index"], errors="raise")
    if not np.equal(df["frame_index"], np.floor(df["frame_index"])).all():
        raise ValueError("frame_index values must be integers.")
    df["frame_index"] = df["frame_index"].astype(np.int64)

    visibility_columns = [
        f"v{landmark_index}" for landmark_index in POSE_LANDMARKS.values()
    ]
    visibility = df[visibility_columns].apply(pd.to_numeric, errors="coerce")
    coordinates = df[
        [
            coordinate
            for index in POSE_LANDMARKS.values()
            for coordinate in (f"x{index}", f"y{index}", f"z{index}")
        ]
    ].apply(pd.to_numeric, errors="coerce")
    valid_pose = (
        np.isfinite(visibility.to_numpy(dtype=float)).all(axis=1)
        & np.isfinite(coordinates.to_numpy(dtype=float)).all(axis=1)
        & visibility.ge(minimum_visibility).all(axis=1)
    )
    rejected_count = int((~valid_pose).sum())
    df = df.loc[valid_pose].copy()
    if df.empty:
        raise ValueError(
            f"Every pose in {input_csv} was rejected at visibility "
            f">= {minimum_visibility}."
        )

    sort_columns = [
        column
        for column in ("label", "subject_id", "video_id", "frame_index")
        if column in df.columns
    ]
    df = df.sort_values(sort_columns, kind="stable")

    metadata_columns = [
        "frame_index",
        *[
            column
            for column in OPTIONAL_METADATA_COLUMNS
            if column in df.columns
        ],
        "video_id",
        "label",
    ]
    feature_rows: list[dict[str, object]] = []
    grouping_columns = [
        column for column in ("label", "subject_id", "video_id") if column in df
    ]
    for _, video in df.groupby(grouping_columns, sort=False, dropna=False):
        previous_landmarks = None
        previous_frame_index: int | None = None
        for row in video.to_dict(orient="records"):
            frame_index = int(row["frame_index"])
            landmarks = landmarks_from_row(row)
            if (
                previous_landmarks is not None
                and previous_frame_index is not None
                and frame_index - previous_frame_index == 1
            ):
                current_weight = 1.0 - previous_frame_weight
                landmarks = {
                    name: (
                        previous_frame_weight * previous_landmarks[name][0]
                        + current_weight * point[0],
                        previous_frame_weight * previous_landmarks[name][1]
                        + current_weight * point[1],
                    )
                    for name, point in landmarks.items()
                }

            feature_rows.append(
                {
                    **build_features(landmarks),
                    **{column: row[column] for column in metadata_columns},
                }
            )
            previous_landmarks = landmarks
            previous_frame_index = frame_index

    final_df = pd.DataFrame(
        feature_rows,
        columns=[*FEATURE_NAMES, *metadata_columns],
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(output_csv, index=False)
    print(
        f"Saved {output_csv}, shape={final_df.shape}, "
        f"rejected_low_quality_frames={rejected_count}"
    )
    return final_df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument(
        "--minimum-visibility", type=float, default=DEFAULT_MIN_VISIBILITY
    )
    parser.add_argument("--previous-frame-weight", type=float, default=0.7)
    args = parser.parse_args()
    process_csv_revised(
        args.input_csv,
        args.output_csv,
        minimum_visibility=args.minimum_visibility,
        previous_frame_weight=args.previous_frame_weight,
    )


if __name__ == "__main__":
    main()
