"""Run keypoint extraction, feature engineering, training, and TFLite export."""

from __future__ import annotations

import argparse
from pathlib import Path

from Feature_Engineering import process_csv_revised
from MediaPipe import process_manifest
from export_tflite_model import export_model
from train_model import load_config, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).parent / "training_config.json"
    )
    parser.add_argument("--workers", type=int)
    parser.add_argument("--skip-keypoints", action="store_true")
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument(
        "--optimization", choices=("none", "dynamic"), default="dynamic"
    )
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    keypoint_dir = config_path.parent / "dataset/keypoints"

    if not args.skip_keypoints:
        outputs = process_manifest(
            args.manifest.resolve(),
            keypoint_dir,
            sample_fps=float(config["sample_fps"]),
            workers=args.workers,
        )
        mapping = {
            "train": (outputs["train"], Path(config["train_csv"])),
            "validation": (
                outputs.get("validation", outputs.get("val")),
                Path(config["validation_csv"]),
            ),
            "test": (outputs["test"], Path(config["test_csv"])),
        }
        for split_name, (input_csv, output_csv) in mapping.items():
            if input_csv is None:
                raise ValueError(f"Manifest contains no {split_name} split.")
            process_csv_revised(
                input_csv,
                output_csv,
                minimum_visibility=float(config["minimum_landmark_likelihood"]),
            )

    if not args.skip_training:
        train(config)

    if not args.skip_export:
        model_dir = Path(config["output_dir"])
        export_model(
            model_dir,
            model_dir / "export",
            optimization=args.optimization,
        )


if __name__ == "__main__":
    main()
