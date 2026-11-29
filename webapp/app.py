import os
import io
import csv
import hashlib
import threading
import datetime
import numpy as np
import joblib
from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image

app = Flask(__name__)

# Paths
BASE_DIR = r"D:\Leukemia_Project"
ENCODER_PATH = os.path.join(BASE_DIR, "encoder_model.h5")
AUTOENCODER_PATH = os.path.join(BASE_DIR, "autoencoder_model.h5")
CLASSIFIER_PATH = os.path.join(BASE_DIR, "mlp_classifier.h5")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")
RECON_THRESH_PATH = os.path.join(BASE_DIR, "recon_threshold.npy")
VAL_UNCERTAINTY_PATH = os.path.join(BASE_DIR, "val_uncertainty.npy")
DRIFT_BUFFER_PATH = os.path.join(BASE_DIR, "drift_buffer.csv")
# Keep the demo buffer intentionally small. Set MAX_DRIFT_BUFFER_SIZE in the
# environment to change the capacity without editing code.
MAX_DRIFT_BUFFER_SIZE = max(1, int(os.environ.get("MAX_DRIFT_BUFFER_SIZE", "10")))

print("Loading models... this might take a moment.")
encoder = load_model(ENCODER_PATH)
autoencoder = load_model(AUTOENCODER_PATH)
classifier = load_model(CLASSIFIER_PATH)
scaler = joblib.load(SCALER_PATH)

recon_threshold = np.load(RECON_THRESH_PATH)
val_uncertainty = np.load(VAL_UNCERTAINTY_PATH)
uncertainty_threshold = np.mean(val_uncertainty) + np.std(val_uncertainty)
buffer_lock = threading.Lock()
print(f"Thresholds Loaded. Recon: {recon_threshold:.4f}, Uncertainty: {uncertainty_threshold:.4f}")


def md5_pixel_hash(img_array):
    """Hash canonical 128x128 RGB pixels after preprocessing/resizing."""
    pixel_bytes = np.ascontiguousarray(img_array, dtype=np.float32).tobytes()
    return hashlib.md5(pixel_bytes).hexdigest()


def ensure_buffer_file():
    if os.path.exists(DRIFT_BUFFER_PATH):
        return
    os.makedirs(os.path.dirname(DRIFT_BUFFER_PATH), exist_ok=True)
    with open(DRIFT_BUFFER_PATH, "w", newline="", encoding="utf-8") as buffer:
        writer = csv.DictWriter(buffer, fieldnames=[
            "Sample_ID", "Image_MD5", "Drift_Score", "Uncertainty",
            "Reconstruction_Error", "Label", "Added_At"
        ])
        writer.writeheader()


def migrate_buffer():
    """Add tracking columns to older CSVs and enforce the configured capacity."""
    ensure_buffer_file()
    with open(DRIFT_BUFFER_PATH, "r", newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        rows = list(reader)
        old_fields = reader.fieldnames or []

    fields = ["Sample_ID", "Image_MD5", "Drift_Score", "Uncertainty",
              "Reconstruction_Error", "Label", "Added_At"]
    for row in rows:
        for field in fields:
            row.setdefault(field, "")

    # Keep the latest records so the demo remains bounded from startup onward.
    rows = rows[-MAX_DRIFT_BUFFER_SIZE:]
    if old_fields != fields or len(rows) != sum(1 for _ in rows):
        # The length check is intentionally avoided below; rewrite unconditionally
        # so legacy CSV columns and over-capacity files are normalized.
        pass
    with open(DRIFT_BUFFER_PATH, "w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)


def buffer_contains(md5_hash):
    if not md5_hash:
        return False
    with open(DRIFT_BUFFER_PATH, "r", newline="", encoding="utf-8") as buffer:
        return any(row.get("Image_MD5") == md5_hash for row in csv.DictReader(buffer))


def add_to_drift_buffer(img_array, uncertainty, recon_error, label):
    """Add an anomaly once. Hashes canonical model pixels, not uploaded file bytes."""
    image_md5 = md5_pixel_hash(img_array)

    with buffer_lock:
        migrate_buffer()
        if buffer_contains(image_md5):
            return {"added": False, "duplicate": True, "image_md5": image_md5}

        with open(DRIFT_BUFFER_PATH, "r", newline="", encoding="utf-8") as source:
            rows = list(csv.DictReader(source))

        sample_id = max(
            [int(row["Sample_ID"]) for row in rows
             if row.get("Sample_ID", "").isdigit()] or [0]
        ) + 1
        drift_score = (
            float(uncertainty) / (float(uncertainty_threshold) + 1e-8)
            + float(recon_error) / (float(recon_threshold) + 1e-8)
        ) / 2.0

        rows.append({
            "Sample_ID": sample_id,
            "Image_MD5": image_md5,
            "Drift_Score": drift_score,
            "Uncertainty": uncertainty,
            "Reconstruction_Error": recon_error,
            "Label": label,
            "Added_At": datetime.datetime.now(datetime.timezone.utc).isoformat()
        })
        rows = rows[-MAX_DRIFT_BUFFER_SIZE:]

        fields = ["Sample_ID", "Image_MD5", "Drift_Score", "Uncertainty",
                  "Reconstruction_Error", "Label", "Added_At"]
        with open(DRIFT_BUFFER_PATH, "w", newline="", encoding="utf-8") as destination:
            writer = csv.DictWriter(destination, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    return {"added": True, "duplicate": False, "image_md5": image_md5}


def mc_dropout_predict(model, X, T=20):
    preds = []
    for _ in range(T):
        preds.append(model(X, training=True))
    preds = np.array(preds)
    mean_prediction = preds.mean(axis=0)
    entropy = -np.sum(mean_prediction * np.log(mean_prediction + 1e-10), axis=1)
    return mean_prediction, entropy


ensure_buffer_file()
migrate_buffer()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/buffer/status')
def buffer_status():
    with buffer_lock:
        migrate_buffer()
        with open(DRIFT_BUFFER_PATH, "r", newline="", encoding="utf-8") as buffer:
            row_count = sum(1 for _ in csv.DictReader(buffer))
    return jsonify({"count": row_count, "max_size": MAX_DRIFT_BUFFER_SIZE})


@app.route('/api/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    try:
        image = Image.open(io.BytesIO(file.read())).convert('RGB')
        image = image.resize((128, 128), resample=Image.NEAREST)
        img_array = img_to_array(image) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        features = encoder.predict(img_array)
        features = features.reshape(features.shape[0], -1)
        features_scaled = scaler.transform(features)

        mean_pred, entropy_pred = mc_dropout_predict(classifier, features_scaled, T=20)
        class_idx = int(np.argmax(mean_pred[0]))
        confidence = float(np.max(mean_pred[0]))
        uncertainty = float(entropy_pred[0])
        diagnosis = "Normal" if class_idx == 1 else "Leukemia (HEM)"

        reconstructed = autoencoder.predict(img_array)
        recon_error = float(np.mean(np.square(img_array - reconstructed)))
        is_anomaly = bool(recon_error > recon_threshold or uncertainty > uncertainty_threshold)

        buffer_result = {"added": False, "duplicate": False}
        if is_anomaly:
            buffer_result = add_to_drift_buffer(
                img_array[0], uncertainty, recon_error, diagnosis
            )

        return jsonify({
            'diagnosis': diagnosis,
            'confidence': confidence,
            'uncertainty': uncertainty,
            'uncertainty_threshold': float(uncertainty_threshold),
            'recon_error': recon_error,
            'recon_threshold': float(recon_threshold),
            'is_anomaly': is_anomaly,
            'buffer': buffer_result
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
