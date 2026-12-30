"""Convert trained Keras models (ANN, CNN, SimpleRNN) to TensorFlow Lite (.tflite)
and compare inference outputs against the original Keras models.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

if sys.platform == "win32":
    import ctypes
    for _dll in ("msvcp140.dll", "msvcp140_1.dll"):
        _p = Path(sys.prefix) / _dll
        if _p.exists():
            ctypes.WinDLL(str(_p))

import numpy as np
import tensorflow as tf

ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"


def _convert_model(keras_path: Path, tflite_path: Path, input_shape: tuple[int, ...]) -> tf.keras.Model:
    import tempfile

    model = tf.keras.models.load_model(keras_path)

    # For Keras 3 + TF 2.17, exporting via SavedModel with a fixed batch_size=1
    # unrolls SimpleRNN cleanly and avoids ReadVariableOp MLIR errors.
    with tempfile.TemporaryDirectory() as tmpdir:
        export_archive = tf.keras.export.ExportArchive()
        export_archive.track(model)
        export_archive.add_endpoint(
            name="serve",
            fn=lambda x: model(x, training=False),
            input_signature=[tf.TensorSpec(shape=input_shape, dtype=tf.float32)],
        )
        export_archive.write_out(tmpdir)

        converter = tf.lite.TFLiteConverter.from_saved_model(tmpdir)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        tflite_bytes = converter.convert()

    tflite_path.parent.mkdir(parents=True, exist_ok=True)
    tflite_path.write_bytes(tflite_bytes)
    return model


def _run_tflite(tflite_path: Path, x: np.ndarray) -> np.ndarray:
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    in_details = interpreter.get_input_details()
    out_details = interpreter.get_output_details()
    interpreter.set_tensor(in_details[0]["index"], x.astype(np.float32))
    interpreter.invoke()
    return interpreter.get_tensor(out_details[0]["index"])


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. ANN (batch=1, features=16)
    ann_keras = ARTIFACTS_DIR / "tabular" / "ann_diabetes.keras"
    ann_tflite = ARTIFACTS_DIR / "tabular" / "ann_diabetes.tflite"
    ann_model = _convert_model(ann_keras, ann_tflite, (1, 16))
    x_ann = rng.normal(size=(1, 16)).astype(np.float32)
    y_ann_k = ann_model.predict(x_ann, verbose=0)
    y_ann_t = _run_tflite(ann_tflite, x_ann)
    ann_diff = float(np.max(np.abs(y_ann_k - y_ann_t)))
    print(
        f"[ANN] keras={y_ann_k.ravel().tolist()} tflite={y_ann_t.ravel().tolist()} "
        f"max_abs_diff={ann_diff:.2e} size={ann_tflite.stat().st_size / 1024:.1f} KB"
    )

    # 2. CNN (batch=1, 128, 128, 3)
    cnn_keras = ARTIFACTS_DIR / "cnn" / "cnn_pneumonia.keras"
    cnn_tflite = ARTIFACTS_DIR / "cnn" / "cnn_pneumonia.tflite"
    cnn_model = _convert_model(cnn_keras, cnn_tflite, (1, 128, 128, 3))
    x_cnn = rng.uniform(0.0, 1.0, size=(1, 128, 128, 3)).astype(np.float32)
    y_cnn_k = cnn_model.predict(x_cnn, verbose=0)
    y_cnn_t = _run_tflite(cnn_tflite, x_cnn)
    cnn_diff = float(np.max(np.abs(y_cnn_k - y_cnn_t)))
    print(
        f"[CNN] keras={y_cnn_k.ravel().tolist()} tflite={y_cnn_t.ravel().tolist()} "
        f"max_abs_diff={cnn_diff:.2e} size={cnn_tflite.stat().st_size / 1024:.1f} KB"
    )

    # 3. SimpleRNN (batch=1, 180, 1) using real ECG sample
    rnn_keras = ARTIFACTS_DIR / "rnn" / "rnn_ecg.keras"
    rnn_tflite = ARTIFACTS_DIR / "rnn" / "rnn_ecg.tflite"
    rnn_model = _convert_model(rnn_keras, rnn_tflite, (1, 180, 1))
    sample_path = ARTIFACTS_DIR / "rnn" / "sample_ecg_sequences.json"
    samples = json.loads(sample_path.read_text(encoding="utf-8"))
    seq = next(iter(samples.values()))
    x_rnn = np.asarray(seq, dtype=np.float32)[np.newaxis, :, np.newaxis]
    y_rnn_k = rnn_model.predict(x_rnn, verbose=0)
    y_rnn_t = _run_tflite(rnn_tflite, x_rnn)
    rnn_diff = float(np.max(np.abs(y_rnn_k - y_rnn_t)))
    print(
        f"[RNN] keras={y_rnn_k.ravel().tolist()} tflite={y_rnn_t.ravel().tolist()} "
        f"max_abs_diff={rnn_diff:.2e} size={rnn_tflite.stat().st_size / 1024:.1f} KB"
    )

    assert ann_diff < 1e-4 and cnn_diff < 1e-4 and rnn_diff < 1e-4


if __name__ == "__main__":
    main()
