import csv
import datetime as dt
import hashlib
import io
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

app = Flask(__name__)
ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("LEUKEMIA_MODEL_DIR", ROOT_DIR))
ENCODER_PATH = MODEL_DIR / "encoder_model.h5"
AUTOENCODER_PATH = MODEL_DIR / "autoencoder_model.h5"
CLASSIFIER_PATH = MODEL_DIR / "mlp_classifier.h5"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
RECON_THRESH_PATH = MODEL_DIR / "recon_threshold.npy"
VAL_UNCERTAINTY_PATH = MODEL_DIR / "val_uncertainty.npy"
DRIFT_BUFFER_PATH = Path(os.environ.get("DRIFT_BUFFER_PATH", MODEL_DIR / "drift_buffer.csv"))
IMAGE_BUFFER_DIR = DRIFT_BUFFER_PATH.parent / "drift_buffer_images"
METRICS_PATH = MODEL_DIR / "metrics.json"
MAX_DRIFT_BUFFER_SIZE = max(1, int(os.environ.get("MAX_DRIFT_BUFFER_SIZE", "1000")))
BUFFER_FIELDS = ["Sample_ID", "Image_MD5", "Image_Path", "Drift_Score", "Uncertainty",
                 "Reconstruction_Error", "Label", "Label_Verified", "Added_At"]
buffer_lock = threading.Lock()
retraining_lock = threading.Lock()

print("Loading models... this might take a moment.")
encoder = load_model(str(ENCODER_PATH), compile=False)
autoencoder = load_model(str(AUTOENCODER_PATH), compile=False)
classifier = load_model(str(CLASSIFIER_PATH), compile=False)
scaler = joblib.load(SCALER_PATH)


def load_or_calculate_reconstruction_threshold():
    """Load threshold or calibrate on baseline images using Notebook 06's MSE rule."""
    configured = os.environ.get("LEUKEMIA_RECON_THRESHOLD")
    if configured:
        try:
            threshold = float(configured)
        except ValueError as exc:
            raise RuntimeError("LEUKEMIA_RECON_THRESHOLD must be a numeric MSE threshold.") from exc
        if not np.isfinite(threshold) or threshold <= 0:
            raise RuntimeError("LEUKEMIA_RECON_THRESHOLD must be a finite positive value.")
        return threshold

    if RECON_THRESH_PATH.is_file():
        return float(np.asarray(np.load(RECON_THRESH_PATH)).squeeze())

    # The notebooks historically stored the dataset outside this repository.
    # Allow an explicit location, then check the old project location used by
    # this project's notebooks, followed by repo-relative defaults.
    candidates = []
    configured_data_dir = os.environ.get("LEUKEMIA_DATA_DIR")
    if configured_data_dir:
        data_dir = Path(configured_data_dir)
        candidates.extend([data_dir, data_dir / "fold_1", data_dir / "data" / "raw" / "fold_1"])
    candidates.extend([
        Path(r"D:\Leukemia_Project\data\raw\fold_1"),
        MODEL_DIR / "data" / "raw" / "fold_1",
        ROOT_DIR / "data" / "raw" / "fold_1",
    ])
    validation_dir = next((path for path in dict.fromkeys(candidates) if path.is_dir()), None)
    if validation_dir is None:
        attempted = ", ".join(str(path) for path in dict.fromkeys(candidates))
        raise FileNotFoundError(
            f"Missing reconstruction threshold: {RECON_THRESH_PATH}. No baseline images found. "
            f"Checked: {attempted}. Set LEUKEMIA_DATA_DIR to the validation image folder, "
            "run Notebook 06 and place recon_threshold.npy in LEUKEMIA_MODEL_DIR, "
            "or set LEUKEMIA_RECON_THRESHOLD to the calibrated value printed by Notebook 06."
        )

    supported = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    image_paths = [path for path in validation_dir.rglob("*") if path.suffix.lower() in supported]
    if not image_paths:
        raise FileNotFoundError(
            f"No supported validation images found under {validation_dir}; "
            "run Notebook 06 or set LEUKEMIA_RECON_THRESHOLD."
        )

    errors = []
    batch = []
    for path in image_paths:
        try:
            with Image.open(path) as source:
                image = source.convert("RGB").resize((128, 128), resample=Image.NEAREST)
                batch.append(img_to_array(image) / 255.0)
        except (OSError, ValueError) as exc:
            print(f"Skipping unreadable calibration image {path}: {exc}")
            continue
        if len(batch) == 32:
            pixels = np.asarray(batch, dtype=np.float32)
            reconstructed = autoencoder.predict(pixels, verbose=0)
            errors.extend(np.mean(np.square(pixels - reconstructed), axis=(1, 2, 3)).tolist())
            batch.clear()
    if batch:
        pixels = np.asarray(batch, dtype=np.float32)
        reconstructed = autoencoder.predict(pixels, verbose=0)
        errors.extend(np.mean(np.square(pixels - reconstructed), axis=(1, 2, 3)).tolist())
    if not errors:
        raise RuntimeError(f"Could not calculate reconstruction threshold from images in {validation_dir}.")

    threshold = float(np.mean(errors) + 2.0 * np.std(errors))
    if not np.isfinite(threshold) or threshold <= 0:
        raise RuntimeError("Calculated reconstruction threshold is invalid; check the autoencoder and validation images.")
    RECON_THRESH_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(RECON_THRESH_PATH, np.asarray(threshold, dtype=np.float32))
    print(f"Calculated reconstruction threshold from {len(errors)} baseline images and saved to {RECON_THRESH_PATH}.")
    return threshold


recon_threshold = load_or_calculate_reconstruction_threshold()
val_uncertainty = np.asarray(np.load(VAL_UNCERTAINTY_PATH), dtype=np.float64)
# Training artifacts store MC-dropout predictive variance. Keep inference on the
# same scale; entropy (used previously) has a different range and flagged nearly all inputs.
uncertainty_threshold = float(np.mean(val_uncertainty) + np.std(val_uncertainty))
print(f"Thresholds Loaded. Recon: {recon_threshold:.4f}, Uncertainty: {uncertainty_threshold:.6f}")


def md5_pixel_hash(img_array):
    """Stable hash of the normalized, resized RGB model input."""
    return hashlib.md5(np.ascontiguousarray(img_array, dtype=np.float32).tobytes()).hexdigest()


def migrate_buffer():
    DRIFT_BUFFER_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not DRIFT_BUFFER_PATH.exists():
        with DRIFT_BUFFER_PATH.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=BUFFER_FIELDS).writeheader()
        return
    with DRIFT_BUFFER_PATH.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    unique = {}
    for row in rows:
        image_hash = row.get("Image_MD5", "")
        if image_hash:
            unique[image_hash] = row
    rows = list(unique.values())[-MAX_DRIFT_BUFFER_SIZE:]
    with DRIFT_BUFFER_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BUFFER_FIELDS)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in BUFFER_FIELDS} for row in rows)


def add_to_drift_buffer(img_array, uncertainty, recon_error, label):
    image_hash = md5_pixel_hash(img_array)
    with buffer_lock:
        migrate_buffer()
        with DRIFT_BUFFER_PATH.open("r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if any(row.get("Image_MD5") == image_hash for row in rows):
            return {"added": False, "duplicate": True, "image_md5": image_hash}
        IMAGE_BUFFER_DIR.mkdir(parents=True, exist_ok=True)
        image_path = IMAGE_BUFFER_DIR / f"{image_hash}.npy"
        np.save(image_path, np.asarray(img_array, dtype=np.float32))
        sample_id = max([int(r["Sample_ID"]) for r in rows if r.get("Sample_ID", "").isdigit()] or [0]) + 1
        drift_score = (float(uncertainty) / (uncertainty_threshold + 1e-8)
                       + float(recon_error) / (recon_threshold + 1e-8)) / 2.0
        rows.append({"Sample_ID": sample_id, "Image_MD5": image_hash,
                     "Image_Path": str(image_path), "Drift_Score": drift_score,
                     "Uncertainty": float(uncertainty), "Reconstruction_Error": float(recon_error),
                     "Label": label, "Label_Verified": "false",
                     "Added_At": dt.datetime.now(dt.timezone.utc).isoformat()})
        rows = rows[-MAX_DRIFT_BUFFER_SIZE:]
        with DRIFT_BUFFER_PATH.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=BUFFER_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    return {"added": True, "duplicate": False, "image_md5": image_hash}


def mc_dropout_predict(model, features, runs=30):
    predictions = np.asarray([model(features, training=True).numpy() for _ in range(runs)])
    mean_prediction = predictions.mean(axis=0)
    uncertainty = np.mean(np.var(predictions, axis=0), axis=1)
    return mean_prediction, uncertainty


migrate_buffer()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/buffer/status")
def buffer_status():
    with buffer_lock:
        migrate_buffer()
        with DRIFT_BUFFER_PATH.open("r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    return jsonify({"count": len(rows), "max_size": MAX_DRIFT_BUFFER_SIZE,
                    "verified_count": sum(r.get("Label_Verified", "").lower() == "true" for r in rows)})


@app.route("/api/buffer/<image_hash>/label", methods=["POST"])
def verify_buffer_label(image_hash):
    data = request.get_json(silent=True) or {}
    label = data.get("label")
    if label not in ("Normal", "Leukemia (HEM)"):
        return jsonify({"error": "label must be 'Normal' or 'Leukemia (HEM)'"}), 400
    with buffer_lock:
        migrate_buffer()
        with DRIFT_BUFFER_PATH.open("r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        matches = [row for row in rows if row.get("Image_MD5") == image_hash]
        if not matches:
            return jsonify({"error": "buffered image not found"}), 404
        for row in matches:
            row["Label"] = label
            row["Label_Verified"] = "true"
        with DRIFT_BUFFER_PATH.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=BUFFER_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    return jsonify({"verified": True, "image_md5": image_hash, "label": label})


@app.route("/api/retraining/metrics")
def retraining_metrics():
    if not METRICS_PATH.exists():
        return jsonify({"error": "No evaluated retraining metrics are available yet."}), 404
    try:
        with METRICS_PATH.open(encoding="utf-8") as f:
            return jsonify(json.load(f))
    except (OSError, json.JSONDecodeError) as exc:
        return jsonify({"error": f"Unable to read metrics: {exc}"}), 500


@app.route("/api/retraining/run", methods=["POST"])
def run_retraining():
    global classifier
    if not retraining_lock.acquire(blocking=False):
        return jsonify({"error": "Retraining is already running."}), 409
    try:
        env = os.environ.copy()
        env["LEUKEMIA_MODEL_DIR"] = str(MODEL_DIR)
        env["DRIFT_BUFFER_PATH"] = str(DRIFT_BUFFER_PATH)
        result = subprocess.run([sys.executable, str(ROOT_DIR / "adaptive_retraining.py")],
                                cwd=str(ROOT_DIR), env=env, capture_output=True,
                                text=True, timeout=int(env.get("RETRAINING_TIMEOUT", "3600")))
        if result.returncode:
            return jsonify({"error": result.stderr[-4000:] or result.stdout[-4000:]}), 400
        classifier = load_model(str(MODEL_DIR / "mlp_classifier_adaptive.h5"), compile=False)
        with METRICS_PATH.open(encoding="utf-8") as f:
            metrics = json.load(f)
        return jsonify({"message": "Retraining and held-out evaluation completed.",
                        "logs": result.stdout[-4000:], "metrics": metrics})
    except subprocess.TimeoutExpired:
        return jsonify({"error": "Retraining timed out; no model was activated."}), 504
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
    finally:
        retraining_lock.release()


@app.route("/api/predict", methods=["POST"])
def predict():
    if "file" not in request.files or not request.files["file"].filename:
        return jsonify({"error": "No image file selected."}), 400
    try:
        image = Image.open(io.BytesIO(request.files["file"].read())).convert("RGB")
        image = image.resize((128, 128), resample=Image.NEAREST)
        image_array = img_to_array(image) / 255.0
        batch = np.expand_dims(image_array, axis=0)
        features = encoder.predict(batch, verbose=0).reshape(1, -1)
        features_scaled = scaler.transform(features)
        mean_pred, uncertainty_values = mc_dropout_predict(classifier, features_scaled)
        class_idx = int(np.argmax(mean_pred[0]))
        confidence = float(np.max(mean_pred[0]))
        uncertainty = float(uncertainty_values[0])
        diagnosis = "Normal" if class_idx == 1 else "Leukemia (HEM)"
        reconstructed = autoencoder.predict(batch, verbose=0)
        recon_error = float(np.mean(np.square(batch - reconstructed)))
        is_anomaly = bool(recon_error > recon_threshold or uncertainty > uncertainty_threshold)
        buffer_result = add_to_drift_buffer(image_array, uncertainty, recon_error, diagnosis) if is_anomaly else {"added": False, "duplicate": False}
        return jsonify({"diagnosis": diagnosis, "confidence": confidence,
                        "uncertainty": uncertainty, "uncertainty_threshold": uncertainty_threshold,
                        "recon_error": recon_error, "recon_threshold": recon_threshold,
                        "is_anomaly": is_anomaly, "buffer": buffer_result})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")))
