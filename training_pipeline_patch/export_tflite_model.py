"""Export the selected FormUp Keras model to verified built-in-op TFLite."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from pose_features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION

ROOT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing training artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _run_tflite(interpreter: tf.lite.Interpreter, inputs: np.ndarray) -> np.ndarray:
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    expected_shape = tuple(int(value) for value in input_details["shape"])
    outputs = []
    for sample in inputs:
        batch = np.asarray(sample[None, ...], dtype=input_details["dtype"])
        if tuple(batch.shape) != expected_shape:
            raise ValueError(
                f"Verification input shape {batch.shape} does not match {expected_shape}."
            )
        interpreter.set_tensor(input_details["index"], batch)
        interpreter.invoke()
        outputs.append(interpreter.get_tensor(output_details["index"])[0])
    return np.asarray(outputs, dtype=np.float32)


def export_model(
    model_dir: Path,
    output_dir: Path,
    *,
    optimization: str = "dynamic",
    max_absolute_error: float = 0.05,
    minimum_class_agreement: float = 0.98,
) -> tuple[Path, Path]:
    model_path = model_dir / "selected_model.keras"
    model = tf.keras.models.load_model(model_path)
    results = _read_json(model_dir / "training_results.json")
    scaler = _read_json(model_dir / "scaler.json")
    labels = _read_json(model_dir / "encoded_labels.json")
    threshold_config = _read_json(model_dir / "confidence_threshold.json")
    confidence_threshold = float(
        threshold_config.get("confidence_threshold", 0.7)
    )
    deadlift_probability_threshold = float(
        threshold_config.get(
            "deadlift_probability_threshold", confidence_threshold
        )
    )
    verification_path = model_dir / "conversion_verification.npz"
    if not verification_path.is_file():
        raise FileNotFoundError(
            "conversion_verification.npz is required to compare Keras and TFLite."
        )

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    if optimization == "dynamic":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    elif optimization != "none":
        raise ValueError("optimization must be 'none' or 'dynamic'.")
    try:
        tflite_bytes = converter.convert()
    except Exception as error:
        raise RuntimeError(
            "Built-in-op TFLite conversion failed. Do not enable SELECT_TF_OPS "
            "for the mobile baseline. Review the selected architecture or retrain "
            "with cnn1d/tcn enabled."
        ) from error

    output_dir.mkdir(parents=True, exist_ok=True)
    tflite_path = output_dir / "deadlift_classifier.tflite"
    tflite_path.write_bytes(tflite_bytes)

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    expected_input_shape = [
        1,
        int(results["sequence_length"]),
        len(FEATURE_NAMES),
    ]
    if input_details["shape"].tolist() != expected_input_shape:
        raise RuntimeError(
            f"Unexpected TFLite input shape {input_details['shape'].tolist()}; "
            f"expected {expected_input_shape}."
        )
    if int(output_details["shape"][-1]) != len(labels):
        raise RuntimeError(
            f"Unexpected TFLite output width {output_details['shape'].tolist()}; "
            f"expected {len(labels)} classes."
        )

    verification = np.load(verification_path)
    inputs = verification["inputs"].astype(np.float32)
    keras_outputs = verification["keras_outputs"].astype(np.float32)
    tflite_outputs = _run_tflite(interpreter, inputs)
    absolute_error = float(np.max(np.abs(keras_outputs - tflite_outputs)))
    agreement = float(
        np.mean(keras_outputs.argmax(axis=1) == tflite_outputs.argmax(axis=1))
    )
    if absolute_error > max_absolute_error or agreement < minimum_class_agreement:
        tflite_path.unlink(missing_ok=True)
        raise RuntimeError(
            "TFLite verification failed: "
            f"max_abs_error={absolute_error:.6f}, class_agreement={agreement:.3f}."
        )

    metadata = {
        "schema_version": 2,
        "model_name": "formup_exercise_classifier",
        "model_version": f"{results['selected_model']}-candidate",
        "task": "exercise_classification",
        "class_mode": results["class_mode"],
        "input_shape": expected_input_shape,
        "sequence_length": int(results["sequence_length"]),
        "feature_count": len(FEATURE_NAMES),
        "sample_fps": float(results["sample_fps"]),
        "prediction_stride_frames": int(
            _read_json(model_dir / "resolved_training_config.json").get(
                "prediction_stride_frames", 3
            )
        ),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": FEATURE_NAMES,
        "mean": [float(value) for value in scaler["mean"]],
        "scale": [float(value) for value in scaler["scale"]],
        "labels": labels,
        "deadlift_label": "deadlift",
        "confidence_threshold": confidence_threshold,
        "deadlift_probability_threshold": deadlift_probability_threshold,
        "minimum_landmark_likelihood": float(
            _read_json(model_dir / "resolved_training_config.json").get(
                "minimum_landmark_likelihood", 0.35
            )
        ),
        "session_deadlift_probability_threshold": 0.25,
        "session_deadlift_vote_ratio_threshold": 0.30,
        "training_pose_backend": "mediapipe_pose_legacy",
        "runtime_pose_backend": "google_mlkit_pose_detection",
        "detector_parity_validated": False,
        "tflite_optimization": optimization,
        "conversion_verification": {
            "sample_count": int(len(inputs)),
            "max_absolute_error": absolute_error,
            "class_agreement": agreement,
        },
        "model_sha256": sha256(tflite_path),
    }
    metadata_path = output_dir / "classifier_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Exported {tflite_path}")
    print(f"Exported {metadata_path}")
    print(
        f"Keras/TFLite verification: max_abs_error={absolute_error:.6f}, "
        f"class_agreement={agreement:.3f}"
    )
    return tflite_path, metadata_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir", type=Path, default=ROOT / "artifacts/formup_candidate"
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--optimization", choices=("none", "dynamic"), default="dynamic"
    )
    parser.add_argument("--max-absolute-error", type=float, default=0.05)
    parser.add_argument("--minimum-class-agreement", type=float, default=0.98)
    args = parser.parse_args()
    output_dir = args.output_dir or args.model_dir / "export"
    export_model(
        args.model_dir.resolve(),
        output_dir.resolve(),
        optimization=args.optimization,
        max_absolute_error=args.max_absolute_error,
        minimum_class_agreement=args.minimum_class_agreement,
    )


if __name__ == "__main__":
    main()
