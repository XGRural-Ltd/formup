"""Deterministic, group-safe preparation of FormUp pose-feature sequences."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from pose_features import FEATURE_NAMES

FRAME_SKIP = 1
SUPPORTED_CLASS_MODES = {"binary", "multiclass"}


@dataclass(frozen=True)
class SequenceBatch:
    values: np.ndarray
    labels: np.ndarray
    video_ids: np.ndarray
    subject_ids: np.ndarray


def normalize_model_label(label: str, class_mode: str = "binary") -> str:
    """Normalize a source label for the requested classifier task."""

    if class_mode not in SUPPORTED_CLASS_MODES:
        raise ValueError(f"Unsupported class_mode: {class_mode}")
    normalized = label.strip()
    if not normalized:
        raise ValueError("Labels cannot be empty.")
    if class_mode == "binary":
        return "deadlift" if normalized.casefold() == "deadlift" else "other"
    return normalized.casefold()


def load_feature_split(
    csv_path: str | Path,
    *,
    class_mode: str = "binary",
    require_subject_id: bool = False,
) -> pd.DataFrame:
    """Load one feature split and validate values needed by the sequence model."""

    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)
    required = {*FEATURE_NAMES, "frame_index", "video_id", "label"}
    if require_subject_id:
        required.add("subject_id")
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"{csv_path} is missing required columns: {', '.join(sorted(missing))}"
        )
    if df.empty:
        raise ValueError(f"{csv_path} contains no feature rows.")

    metadata_columns = [
        column
        for column in (
            "frame_index",
            "timestamp_ms",
            "video_id",
            "subject_id",
            "source_dataset",
            "camera_view",
            "form_label",
            "rep_id",
            "label",
        )
        if column in df.columns
    ]
    df = df.loc[:, [*FEATURE_NAMES, *metadata_columns]].copy()
    df["frame_index"] = pd.to_numeric(df["frame_index"], errors="raise")
    if not np.isfinite(df["frame_index"]).all():
        raise ValueError(f"{csv_path} contains invalid frame_index values.")
    if not np.equal(df["frame_index"], np.floor(df["frame_index"])).all():
        raise ValueError(f"{csv_path} frame_index values must be integers.")
    df["frame_index"] = df["frame_index"].astype(np.int64)

    identifier_columns = ["video_id", "label"]
    if "subject_id" in df:
        identifier_columns.append("subject_id")
    if df[identifier_columns].isna().any().any():
        raise ValueError(f"{csv_path} contains missing identifiers or labels.")
    for column in identifier_columns:
        df[column] = df[column].astype(str).str.strip()
        if df[column].eq("").any():
            raise ValueError(f"{csv_path} contains empty {column} values.")
    df["label"] = df["label"].map(
        lambda value: normalize_model_label(value, class_mode)
    )

    feature_values = df[FEATURE_NAMES].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(feature_values.to_numpy(dtype=float)).all():
        raise ValueError(f"{csv_path} contains non-finite feature values.")
    df.loc[:, FEATURE_NAMES] = feature_values

    duplicate_frames = df.duplicated(["video_id", "frame_index"])
    if duplicate_frames.any():
        raise ValueError(
            f"{csv_path} contains duplicate frame_index values within a video."
        )

    sort_columns = [
        column for column in ("subject_id", "video_id", "frame_index") if column in df
    ]
    return df.sort_values(sort_columns, kind="stable").reset_index(drop=True)


def validate_video_splits(splits: Mapping[str, pd.DataFrame]) -> None:
    """Reject source videos appearing in more than one data split."""

    _validate_unique_group(splits, "video_id", "Video")


def validate_group_splits(
    splits: Mapping[str, pd.DataFrame], *, require_subject_id: bool = True
) -> None:
    """Reject video and participant leakage across train/validation/test."""

    validate_video_splits(splits)
    has_subject = all("subject_id" in split.columns for split in splits.values())
    if require_subject_id and not has_subject:
        raise ValueError(
            "subject_id is required to prevent participant leakage. Add it to "
            "the dataset manifest, or explicitly use the non-production override."
        )
    if has_subject:
        _validate_unique_group(splits, "subject_id", "Subject")


def _validate_unique_group(
    splits: Mapping[str, pd.DataFrame], column: str, group_name: str
) -> None:
    split_names = list(splits)
    for index, first_name in enumerate(split_names):
        first_groups = set(splits[first_name][column].astype(str))
        for second_name in split_names[index + 1 :]:
            overlap = first_groups.intersection(
                splits[second_name][column].astype(str)
            )
            if overlap:
                examples = ", ".join(sorted(overlap)[:5])
                raise ValueError(
                    f"{group_name} leakage between {first_name} and "
                    f"{second_name}: {examples}"
                )


def create_sequence_batch(
    df: pd.DataFrame,
    sequence_length: int = 25,
    sequence_stride: int = 12,
) -> SequenceBatch:
    """Create windows only within one video and consecutive sampled frames."""

    if sequence_length <= 0 or sequence_stride <= 0:
        raise ValueError("sequence_length and sequence_stride must be positive.")
    if sequence_stride > sequence_length:
        raise ValueError("sequence_stride cannot exceed sequence_length.")

    sequences: list[np.ndarray] = []
    labels: list[str] = []
    video_ids: list[str] = []
    subject_ids: list[str] = []
    for video_id, video in df.groupby("video_id", sort=True):
        video = video.sort_values("frame_index", kind="stable")
        video_labels = video["label"].unique()
        if len(video_labels) != 1:
            raise ValueError(
                f"Video {video_id!r} has multiple labels: {video_labels.tolist()}."
            )
        if "subject_id" in video:
            subjects = video["subject_id"].unique()
            if len(subjects) != 1:
                raise ValueError(
                    f"Video {video_id!r} has multiple subject_id values: "
                    f"{subjects.tolist()}."
                )
            subject_id = str(subjects[0])
        else:
            subject_id = "unknown"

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
                labels.append(str(video_labels[0]))
                video_ids.append(str(video_id))
                subject_ids.append(subject_id)
            segment_start = segment_end

    if not sequences:
        return SequenceBatch(
            values=np.empty(
                (0, sequence_length, len(FEATURE_NAMES)), dtype=np.float32
            ),
            labels=np.empty((0,), dtype=str),
            video_ids=np.empty((0,), dtype=str),
            subject_ids=np.empty((0,), dtype=str),
        )
    return SequenceBatch(
        values=np.stack(sequences),
        labels=np.asarray(labels, dtype=str),
        video_ids=np.asarray(video_ids, dtype=str),
        subject_ids=np.asarray(subject_ids, dtype=str),
    )


def create_sequences(
    df: pd.DataFrame,
    sequence_length: int = 25,
    sequence_stride: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Backward-compatible sequence API returning values and labels."""

    batch = create_sequence_batch(df, sequence_length, sequence_stride)
    return batch.values, batch.labels
