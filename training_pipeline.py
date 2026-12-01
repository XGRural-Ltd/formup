"""Deterministic, video-aware preparation of pose-feature sequences."""

from pathlib import Path
from typing import Mapping, Tuple

import numpy as np
import pandas as pd

from pose_features import FEATURE_NAMES


FRAME_SKIP = 1


def normalize_model_label(label: str) -> str:
    """Keep deadlift distinct and group every other activity as a negative."""
    return "deadlift" if label.strip().casefold() == "deadlift" else "other"


def load_feature_split(csv_path: str | Path) -> pd.DataFrame:
    """Load a feature split and reject rows that cannot form valid sequences."""
    df = pd.read_csv(csv_path)
    required = {*FEATURE_NAMES, "frame_index", "video_id", "label"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"{csv_path} is missing required columns: {', '.join(sorted(missing))}"
        )
    if df.empty:
        raise ValueError(f"{csv_path} contains no feature rows.")

    df = df.loc[:, [*FEATURE_NAMES, "frame_index", "video_id", "label"]].copy()
    df["frame_index"] = pd.to_numeric(df["frame_index"], errors="raise")
    if not np.isfinite(df["frame_index"]).all():
        raise ValueError(f"{csv_path} contains invalid frame_index values.")
    if not np.equal(df["frame_index"], np.floor(df["frame_index"])).all():
        raise ValueError(f"{csv_path} frame_index values must be integers.")
    df["frame_index"] = df["frame_index"].astype(np.int64)
    if df[["video_id", "label"]].isna().any().any():
        raise ValueError(f"{csv_path} contains rows without video_id or label.")
    df["video_id"] = df["video_id"].astype(str)
    df["label"] = df["label"].astype(str)
    if df["video_id"].str.strip().eq("").any() or df["label"].str.strip().eq("").any():
        raise ValueError(f"{csv_path} contains empty video_id or label values.")
    df["label"] = df["label"].map(normalize_model_label)

    feature_values = df[FEATURE_NAMES].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(feature_values.to_numpy(dtype=float)).all():
        raise ValueError(f"{csv_path} contains non-finite feature values.")
    df.loc[:, FEATURE_NAMES] = feature_values

    duplicate_frames = df.duplicated(["video_id", "frame_index"])
    if duplicate_frames.any():
        raise ValueError(
            f"{csv_path} contains duplicate frame_index values within a video."
        )
    return df.sort_values(
        ["video_id", "frame_index"], kind="stable"
    ).reset_index(drop=True)


def validate_video_splits(splits: Mapping[str, pd.DataFrame]) -> None:
    """Reject source videos appearing in more than one data split."""
    split_names = list(splits)
    for index, first_name in enumerate(split_names):
        first_videos = set(splits[first_name]["video_id"])
        for second_name in split_names[index + 1 :]:
            overlap = first_videos.intersection(splits[second_name]["video_id"])
            if overlap:
                examples = ", ".join(sorted(overlap)[:5])
                raise ValueError(
                    f"Video leakage between {first_name} and {second_name}: "
                    f"{examples}"
                )


def create_sequences(
    df: pd.DataFrame,
    sequence_length: int = 25,
    sequence_stride: int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create windows only within a video and across consecutive sampled frames."""
    if sequence_length <= 0 or sequence_stride <= 0:
        raise ValueError("sequence_length and sequence_stride must be positive.")
    if sequence_stride > sequence_length:
        raise ValueError("sequence_stride cannot exceed sequence_length.")

    sequences = []
    labels = []
    for video_id, video in df.groupby("video_id", sort=True):
        video = video.sort_values("frame_index", kind="stable")
        video_labels = video["label"].unique()
        if len(video_labels) != 1:
            raise ValueError(
                f"Video {video_id!r} has multiple labels: {video_labels.tolist()}."
            )

        values = video[FEATURE_NAMES].to_numpy(dtype=np.float32)
        frame_indices = video["frame_index"].to_numpy(dtype=np.int64)
        segment_start = 0
        boundaries = np.flatnonzero(np.diff(frame_indices) != FRAME_SKIP) + 1
        segment_ends = [*boundaries, len(video)]

        for segment_end in segment_ends:
            segment = values[segment_start:segment_end]
            for start in range(
                0, len(segment) - sequence_length + 1, sequence_stride
            ):
                sequences.append(segment[start : start + sequence_length])
                labels.append(video_labels[0])
            segment_start = segment_end

    if not sequences:
        return (
            np.empty((0, sequence_length, len(FEATURE_NAMES)), dtype=np.float32),
            np.empty((0,), dtype=str),
        )
    return np.stack(sequences), np.asarray(labels, dtype=str)
