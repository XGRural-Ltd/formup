"""Train and compare mobile-friendly FormUp temporal classifiers.

The test split is evaluated only once, after model selection on validation data.
Use ``python train_model.py --config training_config.json``.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import Model, Sequential
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    GRU,
    Add,
    BatchNormalization,
    Conv1D,
    Dense,
    Dropout,
    GlobalAveragePooling1D,
    Input,
    MaxPooling1D,
    ReLU,
)

from pose_features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION
from training_pipeline import (
    create_sequence_batch,
    load_feature_split,
    validate_group_splits,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = ROOT / "training_config.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_path(config_path: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (config_path.parent / path).resolve()
    return path


def load_config(config_path: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    required = {"train_csv", "validation_csv", "test_csv", "output_dir"}
    missing = required.difference(config)
    if missing:
        raise ValueError(
            "Training config is missing: " + ", ".join(sorted(missing))
        )
    for key in required:
        config[key] = _resolve_path(config_path, str(config[key]))
    config.setdefault("class_mode", "binary")
    config.setdefault("models", ["gru", "cnn1d", "tcn"])
    config.setdefault("sequence_length", 25)
    config.setdefault("sequence_stride", 12)
    config.setdefault("sample_fps", 6.0)
    config.setdefault("epochs", 100)
    config.setdefault("batch_size", 32)
    config.setdefault("seed", 42)
    config.setdefault("allow_missing_subject_id", False)
    config.setdefault("minimum_landmark_likelihood", 0.35)
    config.setdefault("prediction_stride_frames", 3)
    config.setdefault("generic_confidence_threshold", 0.7)
    config.setdefault("require_tflite_builtin_conversion", True)
    config.setdefault("early_stopping_patience", 10)
    config.setdefault("reduce_lr_patience", 4)
    return config


def build_gru(input_shape: tuple[int, int], num_classes: int) -> Model:
    """Compact unrolled GRU intended for built-in TFLite conversion."""

    return Sequential(
        [
            Input(shape=input_shape),
            GRU(48, return_sequences=True, unroll=True),
            Dropout(0.25),
            GRU(24, unroll=True),
            Dense(32, activation="relu"),
            Dropout(0.20),
            Dense(num_classes, activation="softmax"),
        ],
        name="formup_gru",
    )


def build_cnn1d(input_shape: tuple[int, int], num_classes: int) -> Model:
    return Sequential(
        [
            Input(shape=input_shape),
            Conv1D(64, 5, padding="same", use_bias=False),
            BatchNormalization(),
            ReLU(),
            MaxPooling1D(2),
            Conv1D(64, 3, padding="same", use_bias=False),
            BatchNormalization(),
            ReLU(),
            GlobalAveragePooling1D(),
            Dense(48, activation="relu"),
            Dropout(0.25),
            Dense(num_classes, activation="softmax"),
        ],
        name="formup_cnn1d",
    )


def build_tcn(input_shape: tuple[int, int], num_classes: int) -> Model:
    inputs = Input(shape=input_shape)
    x = Conv1D(48, 1, padding="same")(inputs)
    for dilation in (1, 2, 4):
        residual = x
        y = Conv1D(
            48,
            3,
            padding="same",
            dilation_rate=dilation,
            activation="relu",
        )(x)
        y = Dropout(0.15)(y)
        y = Conv1D(48, 3, padding="same", dilation_rate=dilation)(y)
        x = ReLU()(Add()([residual, y]))
    x = GlobalAveragePooling1D()(x)
    x = Dense(48, activation="relu")(x)
    x = Dropout(0.25)(x)
    outputs = Dense(num_classes, activation="softmax")(x)
    return Model(inputs, outputs, name="formup_tcn")


MODEL_BUILDERS: dict[str, Callable[[tuple[int, int], int], Model]] = {
    "gru": build_gru,
    "cnn1d": build_cnn1d,
    "tcn": build_tcn,
}


def compile_model(model: Model) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def check_builtin_tflite_conversion(model: Model) -> tuple[bool, str | None, int | None]:
    """Verify that the candidate converts without SELECT_TF_OPS."""

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    try:
        payload = converter.convert()
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        return False, message[:1000], None
    return True, None, len(payload)


def scale_sequences(sequences: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    flat = sequences.reshape(-1, sequences.shape[-1])
    return scaler.transform(flat).reshape(sequences.shape).astype(np.float32)


def calibrate_deadlift_threshold(
    probabilities: np.ndarray,
    labels: np.ndarray,
    deadlift_index: int,
) -> tuple[float, list[dict[str, float]]]:
    truth = labels == deadlift_index
    results: list[dict[str, float]] = []
    for threshold in np.arange(0.10, 0.951, 0.025):
        predicted = probabilities[:, deadlift_index] >= threshold
        results.append(
            {
                "threshold": round(float(threshold), 3),
                "precision": float(precision_score(truth, predicted, zero_division=0)),
                "recall": float(recall_score(truth, predicted, zero_division=0)),
                "f1": float(f1_score(truth, predicted, zero_division=0)),
            }
        )
    selected = max(
        results,
        key=lambda item: (item["f1"], item["precision"], item["threshold"]),
    )
    return float(selected["threshold"]), results


def evaluate_probabilities(
    probabilities: np.ndarray,
    labels: np.ndarray,
    encoder: LabelEncoder,
    deadlift_index: int,
    threshold: float,
) -> dict[str, Any]:
    predictions = probabilities.argmax(axis=1)
    deadlift_truth = labels == deadlift_index
    deadlift_predictions = probabilities[:, deadlift_index] >= threshold
    class_ids = np.arange(len(encoder.classes_))
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "deadlift": {
            "threshold": float(threshold),
            "precision": float(
                precision_score(deadlift_truth, deadlift_predictions, zero_division=0)
            ),
            "recall": float(
                recall_score(deadlift_truth, deadlift_predictions, zero_division=0)
            ),
            "f1": float(
                f1_score(deadlift_truth, deadlift_predictions, zero_division=0)
            ),
        },
        "classification_report": classification_report(
            labels,
            predictions,
            labels=class_ids,
            target_names=encoder.classes_.tolist(),
            zero_division=0,
            output_dict=True,
        ),
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=class_ids
        ).tolist(),
    }


def _selection_score(metrics: dict[str, Any], class_mode: str) -> float:
    if class_mode == "binary":
        return float(metrics["deadlift"]["f1"])
    return 0.7 * float(metrics["deadlift"]["f1"]) + 0.3 * float(
        metrics["macro_f1"]
    )


def train(config: dict[str, Any]) -> dict[str, Any]:
    seed = int(config["seed"])
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        # Older GPU/driver combinations may not expose deterministic kernels.
        pass

    class_mode = str(config["class_mode"])
    allow_missing_subject = bool(config["allow_missing_subject_id"])
    splits = {
        "train": load_feature_split(
            config["train_csv"],
            class_mode=class_mode,
            require_subject_id=not allow_missing_subject,
        ),
        "validation": load_feature_split(
            config["validation_csv"],
            class_mode=class_mode,
            require_subject_id=not allow_missing_subject,
        ),
        "test": load_feature_split(
            config["test_csv"],
            class_mode=class_mode,
            require_subject_id=not allow_missing_subject,
        ),
    }
    validate_group_splits(
        splits, require_subject_id=not allow_missing_subject
    )

    encoder = LabelEncoder()
    encoder.fit(splits["train"]["label"])
    if len(encoder.classes_) < 2:
        raise ValueError("Training requires at least two classes.")
    try:
        for name in ("validation", "test"):
            encoder.transform(splits[name]["label"])
    except ValueError as error:
        raise ValueError(
            "Every validation/test label must occur in the training split."
        ) from error
    deadlift_matches = np.flatnonzero(encoder.classes_ == "deadlift")
    if len(deadlift_matches) != 1:
        raise ValueError("The training labels must include exactly one deadlift class.")
    deadlift_index = int(deadlift_matches[0])

    sequence_length = int(config["sequence_length"])
    sequence_stride = int(config["sequence_stride"])
    raw_batches = {
        name: create_sequence_batch(data, sequence_length, sequence_stride)
        for name, data in splits.items()
    }
    for name, batch in raw_batches.items():
        if len(batch.values) == 0:
            raise ValueError(
                f"No complete {sequence_length}-frame sequences in {name}."
            )

    scaler = StandardScaler()
    scaler.fit(splits["train"][FEATURE_NAMES].to_numpy(dtype=float))
    sequences = {
        name: scale_sequences(batch.values, scaler)
        for name, batch in raw_batches.items()
    }
    labels = {
        name: encoder.transform(batch.labels) for name, batch in raw_batches.items()
    }
    for name in ("validation", "test"):
        if not np.any(labels[name] == deadlift_index) or not np.any(
            labels[name] != deadlift_index
        ):
            raise ValueError(
                f"{name} must contain deadlift and non-deadlift sequences."
            )

    class_ids = np.unique(labels["train"])
    class_weights_values = compute_class_weight(
        class_weight="balanced", classes=class_ids, y=labels["train"]
    )
    class_weights = dict(
        zip(class_ids.tolist(), class_weights_values.tolist(), strict=True)
    )

    output_dir = Path(config["output_dir"])
    candidates_dir = output_dir / "candidates"
    if output_dir.exists():
        shutil.rmtree(output_dir)
    candidates_dir.mkdir(parents=True, exist_ok=True)

    model_names = [str(name).casefold() for name in config["models"]]
    unknown_models = sorted(set(model_names) - set(MODEL_BUILDERS))
    if unknown_models:
        raise ValueError("Unsupported models: " + ", ".join(unknown_models))

    candidate_summaries: dict[str, Any] = {}
    best_name: str | None = None
    best_score = -1.0
    best_parameter_count = 2**63 - 1
    best_threshold = 0.7

    for model_name in model_names:
        tf.keras.backend.clear_session()
        gc.collect()
        model = MODEL_BUILDERS[model_name](
            (sequence_length, len(FEATURE_NAMES)), len(encoder.classes_)
        )
        compile_model(model)
        callbacks = [
            EarlyStopping(
                monitor="val_loss",
                patience=int(config["early_stopping_patience"]),
                restore_best_weights=True,
                min_delta=0.001,
                mode="min",
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=int(config["reduce_lr_patience"]),
                min_lr=1e-5,
                verbose=1,
            ),
        ]
        history = model.fit(
            sequences["train"],
            labels["train"],
            validation_data=(sequences["validation"], labels["validation"]),
            epochs=int(config["epochs"]),
            batch_size=int(config["batch_size"]),
            callbacks=callbacks,
            class_weight=class_weights,
            shuffle=True,
            verbose=2,
        )
        probabilities = model.predict(sequences["validation"], verbose=0)
        threshold, threshold_grid = calibrate_deadlift_threshold(
            probabilities, labels["validation"], deadlift_index
        )
        validation_metrics = evaluate_probabilities(
            probabilities,
            labels["validation"],
            encoder,
            deadlift_index,
            threshold,
        )
        score = _selection_score(validation_metrics, class_mode)
        parameter_count = int(model.count_params())
        candidate_path = candidates_dir / f"{model_name}.keras"
        model.save(candidate_path)
        (
            tflite_builtin_convertible,
            tflite_conversion_error,
            tflite_unoptimized_bytes,
        ) = check_builtin_tflite_conversion(model)
        (candidates_dir / f"{model_name}_history.json").write_text(
            json.dumps(history.history, indent=2), encoding="utf-8"
        )
        candidate_summaries[model_name] = {
            "validation": validation_metrics,
            "threshold_grid": threshold_grid,
            "selection_score": score,
            "parameter_count": parameter_count,
            "epochs_completed": len(history.history.get("loss", [])),
            "artifact": str(candidate_path.name),
            "tflite_builtin_convertible": tflite_builtin_convertible,
            "tflite_unoptimized_bytes": tflite_unoptimized_bytes,
            "tflite_conversion_error": tflite_conversion_error,
        }
        eligible_for_selection = (
            tflite_builtin_convertible
            or not bool(config["require_tflite_builtin_conversion"])
        )
        if eligible_for_selection and (
            score > best_score
            or (
                np.isclose(score, best_score)
                and parameter_count < best_parameter_count
            )
        ):
            best_name = model_name
            best_score = score
            best_parameter_count = parameter_count
            best_threshold = threshold

    if best_name is None:
        raise RuntimeError(
            "No candidate satisfied the built-in TFLite conversion requirement. "
            "Review candidate conversion errors in the training output or set "
            "require_tflite_builtin_conversion=false only for investigation."
        )
    selected_candidate = candidates_dir / f"{best_name}.keras"
    selected_model_path = output_dir / "selected_model.keras"
    shutil.copy2(selected_candidate, selected_model_path)
    selected_model = tf.keras.models.load_model(selected_model_path)

    test_probabilities = selected_model.predict(sequences["test"], verbose=0)
    test_metrics = evaluate_probabilities(
        test_probabilities,
        labels["test"],
        encoder,
        deadlift_index,
        best_threshold,
    )
    matrix = np.asarray(test_metrics["confusion_matrix"], dtype=int)
    pd.DataFrame(
        matrix, index=encoder.classes_, columns=encoder.classes_
    ).to_csv(output_dir / "test_confusion_matrix.csv")

    joblib.dump(scaler, output_dir / "scaler.pkl")
    scaler_json = {
        "mean": scaler.mean_.astype(float).tolist(),
        "scale": scaler.scale_.astype(float).tolist(),
        "feature_names": FEATURE_NAMES,
    }
    (output_dir / "scaler.json").write_text(
        json.dumps(scaler_json, indent=2), encoding="utf-8"
    )
    labels_json = {
        str(index): label for index, label in enumerate(encoder.classes_.tolist())
    }
    (output_dir / "encoded_labels.json").write_text(
        json.dumps(labels_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "confidence_threshold.json").write_text(
        json.dumps(
            {
                "confidence_threshold": float(
                    config["generic_confidence_threshold"]
                ),
                "deadlift_probability_threshold": best_threshold,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    verification_count = min(64, len(sequences["validation"]))
    verification_inputs = sequences["validation"][:verification_count]
    verification_outputs = selected_model.predict(verification_inputs, verbose=0)
    np.savez_compressed(
        output_dir / "conversion_verification.npz",
        inputs=verification_inputs,
        keras_outputs=verification_outputs,
    )

    result = {
        "selected_model": best_name,
        "selection_score": best_score,
        "selected_parameter_count": best_parameter_count,
        "deadlift_threshold_selected_on_validation": best_threshold,
        "generic_confidence_threshold": float(
            config["generic_confidence_threshold"]
        ),
        "class_mode": class_mode,
        "classes": encoder.classes_.tolist(),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": FEATURE_NAMES,
        "sequence_length": sequence_length,
        "sequence_stride": sequence_stride,
        "sample_fps": float(config["sample_fps"]),
        "candidates": candidate_summaries,
        "test": test_metrics,
        "split_sequence_counts": {
            name: int(len(batch.values)) for name, batch in raw_batches.items()
        },
        "split_video_counts": {
            name: int(data["video_id"].nunique()) for name, data in splits.items()
        },
        "split_subject_counts": {
            name: int(data["subject_id"].nunique()) if "subject_id" in data else None
            for name, data in splits.items()
        },
        "input_files": {
            name: {
                "path": str(Path(config[f"{name}_csv"])),
                "sha256": _sha256(Path(config[f"{name}_csv"])),
            }
            for name in ("train", "validation", "test")
        },
    }
    (output_dir / "training_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "resolved_training_config.json").write_text(
        json.dumps(
            {
                key: str(value) if isinstance(value, Path) else value
                for key, value in config.items()
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"selected_model": best_name, "test": test_metrics}, indent=2))
    print(f"Training artifacts saved to {output_dir}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    config_path = args.config.resolve()
    train(load_config(config_path))


if __name__ == "__main__":
    main()
