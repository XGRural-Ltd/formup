"""Export the trained FormUp GRU model and scaler for the Flutter app."""

import json
import argparse
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import (
    convert_variables_to_constants_v2,
)
from tensorflow.keras.models import load_model


ROOT = Path(__file__).parent
ASSET_DIRECTORY = ROOT / "flutter_app" / "assets" / "models"
SEQUENCE_LENGTH = 25
FEATURE_COUNT = 21


class UnrolledGru(tf.Module):
    """Unroll the fixed-length GRU sequence for builtin TFLite operators."""

    def __init__(self, model):
        super().__init__()
        self.bidirectional = model.get_layer("bidirectional")
        self.gru = model.get_layer("gru_1")
        self.batch_normalization = model.get_layer("batch_normalization")
        self.dense_layers = [
            model.get_layer("dense"),
            model.get_layer("dense_1"),
            model.get_layer("dense_2"),
        ]

    @tf.function(
        input_signature=[
            tf.TensorSpec([1, SEQUENCE_LENGTH, FEATURE_COUNT], tf.float32)
        ]
    )
    def __call__(self, sequence):
        forward_cell = self.bidirectional.forward_layer.cell
        backward_cell = self.bidirectional.backward_layer.cell
        forward_state = tf.zeros([1, forward_cell.units], dtype=sequence.dtype)
        backward_state = tf.zeros([1, backward_cell.units], dtype=sequence.dtype)
        forward_outputs = []
        backward_outputs = []

        for index in range(SEQUENCE_LENGTH):
            output, [forward_state] = forward_cell(
                sequence[:, index, :], [forward_state], training=False
            )
            forward_outputs.append(output)

            reverse_index = SEQUENCE_LENGTH - index - 1
            output, [backward_state] = backward_cell(
                sequence[:, reverse_index, :], [backward_state], training=False
            )
            backward_outputs.append(output)

        backward_outputs.reverse()
        recurrent_sequence = tf.concat(
            [
                tf.stack(forward_outputs, axis=1),
                tf.stack(backward_outputs, axis=1),
            ],
            axis=-1,
        )

        state = tf.zeros([1, self.gru.units], dtype=sequence.dtype)
        for index in range(SEQUENCE_LENGTH):
            output, [state] = self.gru.cell(
                recurrent_sequence[:, index, :], [state], training=False
            )

        output = self.batch_normalization(output, training=False)
        for dense_layer in self.dense_layers:
            output = dense_layer(output)
        return output


def main(model_directory: Path, model_name: str):
    ASSET_DIRECTORY.mkdir(parents=True, exist_ok=True)
    model = load_model(model_directory / model_name, compile=False)
    exporter = UnrolledGru(model)
    concrete_function = exporter.__call__.get_concrete_function()

    sample = np.random.default_rng(42).normal(
        size=(1, SEQUENCE_LENGTH, FEATURE_COUNT)
    ).astype(np.float32)
    expected = model(sample, training=False).numpy()
    actual = exporter(sample).numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)

    frozen_function = convert_variables_to_constants_v2(concrete_function)
    converter = tf.lite.TFLiteConverter.from_concrete_functions([frozen_function])
    tflite_model = converter.convert()
    model_path = ASSET_DIRECTORY / "deadlift_classifier.tflite"
    model_path.write_bytes(tflite_model)

    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    interpreter.set_tensor(input_details["index"], sample)
    interpreter.invoke()
    tflite_output = interpreter.get_tensor(output_details["index"])
    np.testing.assert_allclose(tflite_output, expected, rtol=1e-4, atol=1e-5)

    scaler = joblib.load(model_directory / "real_time_scaler.pkl")
    labels = json.loads(
        (model_directory / "encoded_labels.json").read_text(encoding="utf-8")
    )
    threshold_path = model_directory / "confidence_threshold.json"
    confidence_threshold = (
        json.loads(threshold_path.read_text(encoding="utf-8"))[
            "confidence_threshold"
        ]
        if threshold_path.exists()
        else 0.7
    )
    metadata = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "labels": labels,
        "confidence_threshold": float(confidence_threshold),
    }
    (ASSET_DIRECTORY / "classifier_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Exported and verified {model_path} "
        f"({len(tflite_model)} bytes; input {input_details['shape'].tolist()})."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=ROOT / "files" / "GRU_model_7",
    )
    parser.add_argument("--model-name", default="GRU_model_7.h5")
    arguments = parser.parse_args()
    main(arguments.model_dir, arguments.model_name)
