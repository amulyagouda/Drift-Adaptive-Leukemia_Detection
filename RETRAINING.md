# Adaptive retraining and drift-buffer fixes

The web app measures Monte Carlo-dropout predictive variance using the same statistic used to generate `val_uncertainty.npy`; entropy and variance are not interchangeable, and comparing those different scales can cause ordinary images to be flagged as uncertain.

If `recon_threshold.npy` is missing, startup now attempts to calculate the threshold from baseline images under `data/raw/fold_1` (model-directory first, then repository root). It uses the Notebook 06 rule: mean per-image reconstruction MSE plus two standard deviations, then saves the result to `LEUKEMIA_MODEL_DIR/recon_threshold.npy`. If your dataset is stored elsewhere, either run Notebook 06 and place its `recon_threshold.npy` in the model directory, or set a calibrated value in PowerShell before starting the app:

```powershell
$env:LEUKEMIA_RECON_THRESHOLD = "0.01176333"
python webapp/app.py
```

Replace that example with the threshold printed by Notebook 06 for your model. Do not copy the example blindly if your model/dataset has changed.

Flagged inputs are stored as canonical normalized image arrays as well as in `drift_buffer.csv`. Canonical pixel hashes prevent duplicate entries, including during legacy-buffer migration. A buffered prediction is **not** treated as ground truth: retraining only consumes a sample after a reviewer sets its verified label. Use `POST /api/buffer/<image_md5>/label` with JSON `{"label":"Normal"}` or `{"label":"Leukemia (HEM)"}` after review.

Run the Flask app with model assets and training arrays in `LEUKEMIA_MODEL_DIR` (default: repository root). Required retraining assets: `encoder_model.h5`, `mlp_classifier.h5`, `scaler.pkl`, `train_features.npy`, `train_labels.npy`, `val_features.npy`, and `val_labels.npy`; inference also needs the autoencoder and uncertainty threshold files. Trigger retraining from the admin UI or `POST /api/retraining/run`. Retraining fine-tunes the baseline classifier with class-balanced training data plus only verified buffered images, evaluates on held-out validation arrays, and saves `mlp_classifier_adaptive.h5` and fresh `metrics.json`. The active web process loads the resulting model only after successful evaluation.

The downloadable PDF is rendered from the latest metrics file, including its timestamp, validation accuracy, precision, recall, F1, specificity, and confusion counts. If required artifacts or verified images are absent, retraining returns an error instead of fabricating metrics. This is a research/demo workflow and is not a substitute for clinical validation or hematologist review.
