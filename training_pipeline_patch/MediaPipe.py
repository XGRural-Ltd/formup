"""Extract MediaPipe pose keypoints from a subject-aware dataset manifest.

Recommended usage:
    python MediaPipe.py --manifest dataset/dataset_manifest.csv \
        --output-dir dataset/keypoints --sample-fps 6

The extractor samples by video timestamp rather than wall-clock processing time.
"""

from __future__ import annotations

import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import mediapipe as mp
import pandas as pd
from tqdm import tqdm

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
REQUIRED_MANIFEST_COLUMNS = {"video_path", "video_id", "subject_id", "label", "split"}
OUTPUT_SPLIT_NAMES = {"train": "train", "validation": "val", "val": "val", "test": "test"}
PASSTHROUGH_COLUMNS = ["source_dataset", "camera_view", "form_label", "rep_id"]


def _resize_preserving_aspect(frame, max_width: int = 640):
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    scale = max_width / width
    return cv2.resize(
        frame,
        (max_width, max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def extract_keypoints_from_video(
    video_path: str | Path,
    *,
    sample_fps: float = 6.0,
    min_detection_confidence: float = 0.7,
    min_tracking_confidence: float = 0.7,
) -> list[tuple[int, float, list[float]]]:
    """Extract 33 pose landmarks at monotonically increasing video timestamps."""

    if sample_fps <= 0:
        raise ValueError("sample_fps must be greater than zero.")
    video_path = str(video_path)
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open video: {video_path}")

    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    sample_interval_ms = 1000.0 / sample_fps
    next_sample_ms = 0.0
    decoded_frame_index = -1
    sample_index = 0
    keypoints_data: list[tuple[int, float, list[float]]] = []
    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )

    try:
        while capture.isOpened():
            success, frame = capture.read()
            if not success:
                break
            decoded_frame_index += 1
            timestamp_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
            if not math.isfinite(timestamp_ms) or timestamp_ms <= 0:
                timestamp_ms = (
                    decoded_frame_index * 1000.0 / source_fps
                    if math.isfinite(source_fps) and source_fps > 0
                    else decoded_frame_index * sample_interval_ms
                )
            if timestamp_ms + 0.5 < next_sample_ms:
                continue

            frame = _resize_preserving_aspect(frame)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(frame_rgb)
            if results.pose_landmarks:
                flattened: list[float] = []
                for landmark in results.pose_landmarks.landmark:
                    flattened.extend(
                        [
                            float(landmark.x),
                            float(landmark.y),
                            float(landmark.z),
                            float(landmark.visibility),
                        ]
                    )
            else:
                flattened = [0.0] * (33 * 4)

            keypoints_data.append((sample_index, timestamp_ms, flattened))
            sample_index += 1
            next_sample_ms += sample_interval_ms
            while next_sample_ms <= timestamp_ms:
                next_sample_ms += sample_interval_ms
    finally:
        capture.release()
        pose.close()

    if not keypoints_data:
        raise RuntimeError(f"No decodable frames were found in {video_path}")
    return keypoints_data


def _resolve_video_path(manifest_path: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (manifest_path.parent / path).resolve()
    return path


def _process_manifest_row(task: dict[str, Any]) -> list[dict[str, Any]]:
    keypoints_data = extract_keypoints_from_video(
        task["resolved_video_path"],
        sample_fps=float(task["sample_fps"]),
        min_detection_confidence=float(task["min_detection_confidence"]),
        min_tracking_confidence=float(task["min_tracking_confidence"]),
    )
    rows: list[dict[str, Any]] = []
    for frame_index, timestamp_ms, flattened in keypoints_data:
        row: dict[str, Any] = {
            "frame_index": frame_index,
            "timestamp_ms": round(timestamp_ms, 3),
        }
        for landmark_index in range(33):
            start = landmark_index * 4
            row[f"x{landmark_index}"] = flattened[start]
            row[f"y{landmark_index}"] = flattened[start + 1]
            row[f"z{landmark_index}"] = flattened[start + 2]
            row[f"v{landmark_index}"] = flattened[start + 3]
        for column in [
            "video_id",
            "subject_id",
            "label",
            "source_dataset",
            "camera_view",
            "form_label",
            "rep_id",
        ]:
            if column in task and pd.notna(task[column]):
                row[column] = task[column]
        rows.append(row)
    return rows


def load_manifest(manifest_path: str | Path) -> pd.DataFrame:
    manifest_path = Path(manifest_path)
    manifest = pd.read_csv(manifest_path)
    missing = REQUIRED_MANIFEST_COLUMNS.difference(manifest.columns)
    if missing:
        raise ValueError(
            f"Manifest is missing columns: {', '.join(sorted(missing))}."
        )
    if manifest.empty:
        raise ValueError("Dataset manifest is empty.")

    manifest = manifest.copy()
    for column in REQUIRED_MANIFEST_COLUMNS:
        if manifest[column].isna().any() or manifest[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Manifest contains empty values in {column}.")
        manifest[column] = manifest[column].astype(str).str.strip()
    manifest["split"] = manifest["split"].str.casefold()
    invalid_splits = sorted(set(manifest["split"]) - set(OUTPUT_SPLIT_NAMES))
    if invalid_splits:
        raise ValueError(
            "Unsupported split values: " + ", ".join(invalid_splits)
        )
    if manifest["video_id"].duplicated().any():
        duplicates = manifest.loc[manifest["video_id"].duplicated(), "video_id"].tolist()
        raise ValueError(f"Duplicate video_id values: {duplicates[:5]}")

    subject_split_counts = manifest.groupby("subject_id")["split"].nunique()
    leaked_subjects = subject_split_counts[subject_split_counts > 1].index.tolist()
    if leaked_subjects:
        raise ValueError(
            "Subject leakage across splits: " + ", ".join(leaked_subjects[:5])
        )

    manifest["resolved_video_path"] = manifest["video_path"].map(
        lambda value: str(_resolve_video_path(manifest_path, value))
    )
    missing_files = [
        path for path in manifest["resolved_video_path"] if not Path(path).is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            "Manifest references missing videos: " + ", ".join(missing_files[:5])
        )
    invalid_extensions = [
        path
        for path in manifest["resolved_video_path"]
        if Path(path).suffix.casefold() not in VIDEO_EXTENSIONS
    ]
    if invalid_extensions:
        raise ValueError(
            "Unsupported video extensions: " + ", ".join(invalid_extensions[:5])
        )
    return manifest.sort_values(["split", "label", "subject_id", "video_id"])


def process_manifest(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    sample_fps: float = 6.0,
    workers: int | None = None,
    min_detection_confidence: float = 0.7,
    min_tracking_confidence: float = 0.7,
) -> dict[str, Path]:
    manifest = load_manifest(manifest_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    workers = workers or max(1, min(4, (os.cpu_count() or 2) - 1))
    outputs: dict[str, Path] = {}

    for split, split_manifest in manifest.groupby("split", sort=True):
        output_name = OUTPUT_SPLIT_NAMES[split]
        tasks: list[dict[str, Any]] = []
        for record in split_manifest.to_dict(orient="records"):
            record.update(
                sample_fps=sample_fps,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            tasks.append(record)

        data_rows: list[dict[str, Any]] = []
        print(f"Extracting {len(tasks)} {split} videos with {workers} workers...")
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_process_manifest_row, task) for task in tasks]
            for future in tqdm(as_completed(futures), total=len(futures)):
                data_rows.extend(future.result())

        data = pd.DataFrame(data_rows)
        data = data.sort_values(["label", "subject_id", "video_id", "frame_index"])
        output_path = output_dir / f"dataset_{output_name}.csv"
        data.to_csv(output_path, index=False)
        outputs[split] = output_path
        print(f"Saved {output_path}, shape={data.shape}")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("dataset/keypoints"))
    parser.add_argument("--sample-fps", type=float, default=6.0)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--min-detection-confidence", type=float, default=0.7)
    parser.add_argument("--min-tracking-confidence", type=float, default=0.7)
    args = parser.parse_args()
    process_manifest(
        args.manifest,
        args.output_dir,
        sample_fps=args.sample_fps,
        workers=args.workers,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )


if __name__ == "__main__":
    main()
