import hashlib
import os

import numpy as np
import pandas as pd


DRIFT_BUFFER_PATH = "drift_buffer.csv"
MAX_REPLAY_SIZE = 500


def md5_pixel_hash(image):
    """Hash the canonical pixel values of a 128x128 RGB float image."""
    return hashlib.md5(
        np.ascontiguousarray(image, dtype=np.float32).tobytes()
    ).hexdigest()


def load_unique_drift_samples(val_images, selected_indices, drift_labels=None,
                             existing_csv=None, max_size=MAX_REPLAY_SIZE):
    """
    Remove repeated validation images before replay/retraining.

    Uses the same canonical 128x128 RGB float representation as the web app.
    Existing hashes are loaded from drift_buffer.csv and remain excluded.
    """
    csv_path = existing_csv or DRIFT_BUFFER_PATH
    known_hashes = set()

    if os.path.exists(csv_path):
        existing = pd.read_csv(csv_path)
        if "Image_MD5" in existing.columns:
            known_hashes.update(existing["Image_MD5"].dropna().astype(str).tolist())

    unique_indices = []
    unique_hashes = []

    for index in selected_indices:
        image_hash = md5_pixel_hash(val_images[index])
        if image_hash in known_hashes:
            continue
        known_hashes.add(image_hash)
        unique_indices.append(int(index))
        unique_hashes.append(image_hash)

    unique_indices = np.asarray(unique_indices, dtype=np.int32)
    unique_indices = unique_indices[:max_size]

    print("Unique buffered samples:", len(unique_indices))
    print("Duplicate/previously-buffered samples removed:",
          len(selected_indices) - len(unique_indices))

    return unique_indices, unique_hashes[:len(unique_indices)]
