# An Adaptive Framework for Leukemia Detection Using Hybrid Deep Models

This repository contains the source code, models, and web application for our final year project on automated, drift-adaptive leukemia detection from microscopic peripheral blood smear images.

---

## 📌 Project Overview
Deep learning models deployed in clinical settings often suffer from performance degradation due to **data distribution drift** (e.g., variations in staining, slide preparation, or imaging equipment across hospitals). Additionally, traditional networks lack mechanisms to output prediction confidence, leading to risky, overconfident misclassifications.

Our proposed system introduces a **drift-adaptive hybrid deep learning framework** that solves these challenges:
1. **Feature Extraction:** A Convolutional Autoencoder (CAE) compresses raw blood smear images into latent space features.
2. **Classification:** A Multilayer Perceptron (MLP) classifies the features as **Leukemia (HEM)** or **Normal**.
3. **Uncertainty Estimation:** Monte Carlo (MC) Dropout runs multiple stochastic forward passes to compute the prediction entropy (uncertainty).
4. **Drift Detection (Failsafe):** Autoencoder reconstruction error (MSE) and MC predictive uncertainty are used in tandem as anomaly indicators to flag drifted/unfamiliar images for human review.
5. **Adaptive Retraining:** A continuous learning loop automatically retrains the MLP on flagged drifted samples to improve performance dynamically over time.

---

## 📊 Performance & Results
Evaluated on the benchmark **C-NMC leukemia dataset**:
* **Initial Accuracy:** 82.13%
* **Final Accuracy (After Retraining):** 84.05%
* **Leukemia Recall (Before Retraining):** 88.46%
* **Leukemia Recall (After Retraining):** 91.81% (reduces crucial false-negative clinical diagnoses)

---

## 📁 Repository Structure
* `/webapp` - Flask web application files (frontend UI and server).
* `01_data_generator.ipynb` - Data loading and scaling setups.
* `02_autoencoder.ipynb` - Convolutional Autoencoder training graph and model.
* `03_feature_extraction.ipynb` - Extracting latent features using the CAE encoder.
* `04_classifier.ipynb` - Building and training the base MLP classifier.
* `05_uncertainty_mc_dropout.ipynb` - MC Dropout uncertainty implementation.
* `06_reconstruction_error.ipynb` - Anomaly detection threshold calculations.
* `07_drift_detection.ipynb` - Drift detection analysis.
* `10_adaptive_retraining.ipynb` - Adaptive retraining pipeline and catastrophic forgetting mitigation.
* `autoencoder_model.h5` - Saved trained CAE model.
* `encoder_model.h5` - Saved CAE encoder model (feature extractor).
* `mlp_classifier.h5` - Saved MLP classifier model.
* `scaler.pkl` - Trained StandardScaler instance.

---

## 💻 Web App Setup & Execution

### Prerequisites
Make sure Python 3.10+ is installed along with the required libraries:
```bash
pip install tensorflow flask numpy pillow scikit-learn gdown
```

### Running the App
1. Clone this repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
   cd YOUR_REPOSITORY
   ```
2. Start the Flask server:
   ```bash
   python webapp/app.py
   ```
3. Open your browser and navigate to `http://127.0.0.1:5000` to interact with the medical AI interface.

---

## 👥 Project Members
* **Amulya G Gouda** (1mj23cs013@mvjce.edu.in)
* **Anagha Shree G K** (1mj23cs014@mvjce.edu.in)
* **D Neha** (1mj23cs041@mvjce.edu.in)
* **Anushree D S** (1mj23cs018@mvjce.edu.in)

### Under the Guidance of:
* **Prof. Arfa Bhandari** (Asst. Professor, Dept. of CSE, MVJ College of Engineering)
