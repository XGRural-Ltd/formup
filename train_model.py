"""Train the existing FormUp GRU architecture from ordered feature CSVs."""

import argparse
import json
from pathlib import Path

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
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import BatchNormalization, Bidirectional, Dense, Dropout, GRU
from tensorflow.keras.models import Sequential

from pose_features import FEATURE_NAMES
from training_pipeline import create_sequences, load_feature_split, validate_video_splits


ROOT = Path(__file__).parent
SEQUENCE_LENGTH = 25
SEQUENCE_STRIDE = 12


def build_existing_gru(num_classes: int) -> Sequential:
    """Build the same layer architecture used by the saved GRU training notebook."""
    model = Sequential(
        [
            tf.keras.Input(shape=(SEQUENCE_LENGTH, len(FEATURE_NAMES))),
            Bidirectional(GRU(64, return_sequences=True)),
            Dropout(0.3),
            GRU(32),
            BatchNormalization(),
            Dropout(0.3),
            Dense(64, activation="relu"),
            Dropout(0.3),
            Dense(32, activation="relu"),
            Dropout(0.3),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def scale_sequences(
    sequences: np.ndarray, scaler: StandardScaler
) -> np.ndarray:
    flat = sequences.reshape(-1, sequences.shape[-1])
    return scaler.transform(flat).reshape(sequences.shape).astype(np.float32)


def train(
    train_csv: Path,
    validation_csv: Path,
    test_csv: Path,
    output_dir: Path,
    epochs: int = 120,
    batch_size: int = 32,
) -> None:
    tf.keras.utils.set_random_seed(42)
    splits = {
        "train": load_feature_split(train_csv),
        "validation": load_feature_split(validation_csv),
        "test": load_feature_split(test_csv),
    }
    validate_video_splits(splits)

    encoder = LabelEncoder()
    encoder.fit(splits["train"]["label"])
    try:
        encoder.transform(splits["validation"]["label"])
        encoder.transform(splits["test"]["label"])
    except ValueError as error:
        raise ValueError(
            "Validation and test labels must all occur in the training split."
        ) from error
    deadlift_index = np.flatnonzero(encoder.classes_ == "deadlift")
    if not len(deadlift_index):
        raise ValueError("The training labels must include the 'deadlift' class.")
    deadlift_index = int(deadlift_index[0])

    scaler = StandardScaler()
    scaler.fit(splits["train"][FEATURE_NAMES].to_numpy(dtype=float))

    sequences = {}
    labels = {}
    for split_name, frame_data in splits.items():
        split_sequences, split_labels = create_sequences(
            frame_data, SEQUENCE_LENGTH, SEQUENCE_STRIDE
        )
        if not len(split_sequences):
            raise ValueError(
                f"No complete {SEQUENCE_LENGTH}-frame sequences in {split_name}; "
                "check video lengths and frame_index continuity."
            )
        sequences[split_name] = scale_sequences(split_sequences, scaler)
        labels[split_name] = encoder.transform(split_labels)

    for split_name in ("validation", "test"):
        has_deadlift = np.any(labels[split_name] == deadlift_index)
        has_negative = np.any(labels[split_name] != deadlift_index)
        if not has_deadlift or not has_negative:
            raise ValueError(
                f"The {split_name} split must contain deadlift and non-deadlift "
                "sequences to evaluate the detection threshold."
            )

    class_ids = np.unique(labels["train"])
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=class_ids,
        y=labels["train"],
    )
    model = build_existing_gru(len(encoder.classes_))
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            min_delta=0.001,
            mode="min",
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=0.00001,
            verbose=1,
        ),
    ]
    model.fit(
        sequences["train"],
        labels["train"],
        validation_data=(sequences["validation"], labels["validation"]),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        class_weight=dict(zip(class_ids.tolist(), class_weights.tolist())),
        shuffle=True,
        verbose=1,
    )

    validation_probabilities = model.predict(sequences["validation"], verbose=0)
    validation_top_class = validation_probabilities.argmax(axis=1)
    validation_is_deadlift = labels["validation"] == deadlift_index
    threshold_results = []
    for threshold in np.arange(0.1, 1.0, 0.05):
        predicted_deadlift = (
            (validation_top_class == deadlift_index)
            & (validation_probabilities.max(axis=1) >= threshold)
        )
        threshold_results.append(
            {
                "threshold": float(round(threshold, 2)),
                "precision": float(
                    precision_score(
                        validation_is_deadlift,
                        predicted_deadlift,
                        zero_division=0,
                    )
                ),
                "recall": float(
                    recall_score(
                        validation_is_deadlift,
                        predicted_deadlift,
                        zero_division=0,
                    )
                ),
                "f1": float(
                    f1_score(
                        validation_is_deadlift,
                        predicted_deadlift,
                        zero_division=0,
                    )
                ),
            }
        )
    calibrated_threshold = max(
        threshold_results,
        key=lambda result: (
            result["f1"],
            result["precision"],
            result["threshold"],
        ),
    )["threshold"]

    test_probabilities = model.predict(sequences["test"], verbose=0)
    test_predictions = test_probabilities.argmax(axis=1)
    test_is_deadlift = labels["test"] == deadlift_index
    test_predicted_deadlift = (
        (test_predictions == deadlift_index)
        & (test_probabilities.max(axis=1) >= calibrated_threshold)
    )
    class_ids = np.arange(len(encoder.classes_))
    report = classification_report(
        labels["test"],
        test_predictions,
        labels=class_ids,
        target_names=encoder.classes_.tolist(),
        zero_division=0,
        output_dict=True,
    )
    matrix = confusion_matrix(labels["test"], test_predictions, labels=class_ids)

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save(output_dir / "GRU_model_candidate.h5")
    joblib.dump(scaler, output_dir / "real_time_scaler.pkl")
    (output_dir / "encoded_labels.json").write_text(
        json.dumps(
            {str(index): label for index, label in enumerate(encoder.classes_)},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "confidence_threshold.json").write_text(
        json.dumps(
            {"confidence_threshold": calibrated_threshold},
            indent=2,
        ),
        encoding="utf-8",
    )
    pd.DataFrame(matrix, index=encoder.classes_, columns=encoder.classes_).to_csv(
        output_dir / "test_confusion_matrix.csv"
    )
    metrics = {
        "test_accuracy": float(
            accuracy_score(labels["test"], test_predictions)
        ),
        "sequence_length": SEQUENCE_LENGTH,
        "sequence_stride": SEQUENCE_STRIDE,
        "gru_architecture_changed": False,
        "deadlift_threshold_selected_on_validation": calibrated_threshold,
        "validation_deadlift_threshold_metrics": threshold_results,
        "test_deadlift_at_selected_threshold": {
            "precision": float(
                precision_score(test_is_deadlift, test_predicted_deadlift, zero_division=0)
            ),
            "recall": float(
                recall_score(test_is_deadlift, test_predicted_deadlift, zero_division=0)
            ),
            "f1": float(
                f1_score(test_is_deadlift, test_predicted_deadlift, zero_division=0)
            ),
        },
        "class_report": report,
        "split_sequence_counts": {
            name: int(len(split_sequences))
            for name, split_sequences in sequences.items()
        },
        "split_video_counts": {
            name: int(frame_data["video_id"].nunique())
            for name, frame_data in splits.items()
        },
    }
    (output_dir / "test_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        classification_report(
            labels["test"],
            test_predictions,
            labels=class_ids,
            target_names=encoder.classes_.tolist(),
            zero_division=0,
        )
    )
    print(f"Test accuracy: {metrics['test_accuracy']:.4f}")
    print(f"Candidate artifacts saved to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-csv", type=Path, default=ROOT / "dataset/angles/angles_train.csv"
    )
    parser.add_argument(
        "--validation-csv",
        type=Path,
        default=ROOT / "dataset/angles/angles_val.csv",
    )
    parser.add_argument(
        "--test-csv", type=Path, default=ROOT / "dataset/angles/angles_test.csv"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "files/GRU_model_candidate",
    )
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    train(
        args.train_csv,
        args.validation_csv,
        args.test_csv,
        args.output_dir,
        args.epochs,
        args.batch_size,
    )


if __name__ == "__main__":
    main()
