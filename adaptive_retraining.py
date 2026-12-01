"""Retrain from reviewed drift images and report fresh held-out metrics.

Required files in LEUKEMIA_MODEL_DIR: mlp_classifier.h5, encoder_model.h5,
scaler.pkl, train_features.npy, train_labels.npy, val_features.npy, val_labels.npy.
A buffered sample is used only after its ground-truth Label_Verified is true.
"""
import csv
import datetime as dt
import json
import os
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam

MODEL_DIR = Path(os.environ.get("LEUKEMIA_MODEL_DIR", Path(__file__).resolve().parent))
BUFFER_PATH = Path(os.environ.get("DRIFT_BUFFER_PATH", MODEL_DIR / "drift_buffer.csv"))
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def fail(message):
    raise SystemExit(message)


def main():
    required = ["train_features.npy", "train_labels.npy", "val_features.npy", "val_labels.npy",
                "mlp_classifier.h5", "encoder_model.h5", "scaler.pkl"]
    missing = [name for name in required if not (MODEL_DIR / name).is_file()]
    if missing:
        fail("Missing training artifacts in %s: %s" % (MODEL_DIR, ", ".join(missing)))
    train_x = np.load(MODEL_DIR / "train_features.npy")
    train_y = np.load(MODEL_DIR / "train_labels.npy")
    val_x = np.load(MODEL_DIR / "val_features.npy")
    val_y = np.load(MODEL_DIR / "val_labels.npy")
    if train_y.ndim != 2 or train_y.shape[1] != 2 or val_y.ndim != 2 or val_y.shape[1] != 2:
        fail("Expected two-column one-hot labels in train_labels.npy and val_labels.npy.")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    train_x, val_x = scaler.transform(train_x), scaler.transform(val_x)
    buffered_x, buffered_y = [], []
    rows = []
    if BUFFER_PATH.exists():
        with BUFFER_PATH.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        encoder = load_model(str(MODEL_DIR / "encoder_model.h5"), compile=False)
        seen = set()
        for row in rows:
            image_hash = row.get("Image_MD5", "")
            if row.get("Label_Verified", "").lower() != "true" or image_hash in seen:
                continue
            seen.add(image_hash)
            path = Path(row.get("Image_Path", ""))
            if not path.is_absolute():
                path = MODEL_DIR / path
            if not path.is_file() or row.get("Label") not in ("Normal", "Leukemia (HEM)"):
                continue
            pixels = np.load(path).astype(np.float32)
            encoded = encoder.predict(np.expand_dims(pixels, 0), verbose=0).reshape(1, -1)
            buffered_x.append(scaler.transform(encoded)[0])
            # Class convention established by the app: HEM=0, Normal=1.
            buffered_y.append([1.0, 0.0] if row["Label"] == "Leukemia (HEM)" else [0.0, 1.0])
    if not buffered_x:
        fail("No human-verified buffered images are available. Review/label flagged images before retraining.")
    fit_x = np.concatenate([train_x, np.asarray(buffered_x, dtype=np.float32)])
    fit_y = np.concatenate([train_y, np.asarray(buffered_y, dtype=np.float32)])
    y_ids = np.argmax(fit_y, axis=1)
    classes = np.unique(y_ids)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_ids)
    class_weights = {int(cls): float(weight) for cls, weight in zip(classes, weights)}

    old_model = load_model(str(MODEL_DIR / "mlp_classifier.h5"), compile=False)
    model = load_model(str(MODEL_DIR / "mlp_classifier.h5"), compile=False)
    model.compile(optimizer=Adam(learning_rate=1e-5), loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(fit_x, fit_y, validation_data=(val_x, val_y), epochs=int(os.environ.get("RETRAINING_EPOCHS", "30")),
              batch_size=32, class_weight=class_weights,
              callbacks=[EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)],
              verbose=0)
    y_true = np.argmax(val_y, axis=1)
    old_pred = np.argmax(old_model.predict(val_x, verbose=0), axis=1)
    new_pred = np.argmax(model.predict(val_x, verbose=0), axis=1)
    matrix = confusion_matrix(y_true, new_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    model_version = "adaptive-" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = MODEL_DIR / "mlp_classifier_adaptive.h5"
    temporary = MODEL_DIR / "mlp_classifier_adaptive.tmp.h5"
    model.save(temporary)
    os.replace(temporary, destination)
    metrics = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_version": model_version,
        "evaluation_set": "held-out validation set",
        "num_new_samples": len(buffered_x),
        "num_replay_samples": len(train_x),
        "old_accuracy": float(accuracy_score(y_true, old_pred)),
        "new_accuracy": float(accuracy_score(y_true, new_pred)),
        "new_precision": float(precision_score(y_true, new_pred, pos_label=0, zero_division=0)),
        "new_recall": float(recall_score(y_true, new_pred, pos_label=0, zero_division=0)),
        "new_f1": float(f1_score(y_true, new_pred, pos_label=0, zero_division=0)),
        "new_specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "confusion_matrix": {"true_leukemia": int(tp), "false_normal": int(fn),
                             "false_leukemia": int(fp), "true_normal": int(tn)},
        "verified_buffer_samples": len(buffered_x),
        "unverified_buffer_samples_excluded": sum(r.get("Label_Verified", "").lower() != "true" for r in rows),
    }
    metrics_tmp = MODEL_DIR / "metrics.json.tmp"
    metrics_tmp.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    os.replace(metrics_tmp, MODEL_DIR / "metrics.json")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
