import docx
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
import sys

def add_heading(doc, text, level):
    h = doc.add_heading(text, level=level)
    if level == 1:
        h.alignment = WD_ALIGN_PARAGRAPH.CENTER

def add_paragraph(doc, text, bold=False, italic=False):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p

try:
    doc = docx.Document()

    # Title
    title = doc.add_heading('DRIFT-ADAPTIVE IN LEUKEMIA DETECTION USING HYBRID DEEP MODELS', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Authors
    authors = doc.add_paragraph()
    authors.alignment = WD_ALIGN_PARAGRAPH.CENTER
    authors.add_run('Amulya G Gouda, Anagha Shree G K, Anushree D S, D Neha\n').bold = True
    authors.add_run('Student, BE in CSE, MVJ College of Engineering, Bengaluru, India\n').italic = True
    authors.add_run('Prof. Arfa Bhandari\n').bold = True
    authors.add_run('Asst. Professor, Dept. of CSE, MVJ College of Engineering, Bengaluru, India').italic = True

    # Abstract
    abs_p = doc.add_paragraph()
    abs_p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    abs_p.add_run('Abstract— ').bold = True
    abs_p.add_run('Leukemia is a life-threatening blood cancer that requires accurate and reliable diagnosis from microscopic blood cell images. Conventional machine learning models mainly focus on classification accuracy and often lack mechanisms to evaluate prediction confidence or detect changes in data distribution, limiting their effectiveness in real-world clinical applications. This paper proposes an adaptive leukemia cell detection and classification framework using a hybrid deep learning approach. A Convolutional Autoencoder (CAE) is employed to extract meaningful latent features from blood cell images, which are then classified using a Multilayer Perceptron (MLP) to distinguish leukemia (hem) cells from normal cells. To improve prediction reliability, Monte Carlo Dropout is applied during inference to estimate predictive uncertainty, while entropy is used to measure model confidence. Reconstruction error from the autoencoder is further utilized to assess the similarity between input samples and the learned data distribution. By combining uncertainty estimation with reconstruction error, the proposed framework effectively detects distribution drift and identifies unfamiliar samples. This self-monitoring capability enhances model robustness, interpretability, and adaptability while supporting future adaptive retraining. Experimental results demonstrate that the proposed method provides accurate and trustworthy leukemia classification, making it suitable for real-world computer-aided medical diagnosis systems.')

    # Index Terms
    idx_p = doc.add_paragraph()
    idx_p.add_run('Index Terms— ').bold = True
    idx_p.add_run('Leukemia Detection, Convolutional Autoencoder, Multilayer Perceptron, Monte Carlo Dropout, Predictive Uncertainty, Distribution Drift Detection, Deep Learning.')

    # Sections
    add_heading(doc, 'I. INTRODUCTION', 1)
    add_paragraph(doc, 'Leukemia is a life-threatening blood cancer that affects the production and function of white blood cells, making early diagnosis essential for effective treatment [3], [4]. Traditionally, leukemia is diagnosed through manual examination of microscopic blood smear images, which is time-consuming, subjective, and prone to human error. Recent advancements in artificial intelligence and deep learning have enabled automated systems that assist clinicians by improving diagnostic accuracy and reducing diagnosis time [5], [8].')
    add_paragraph(doc, 'Several deep learning models, including Convolutional Neural Networks (CNNs), Vision Transformers (ViTs), and hybrid architectures, have shown promising results in leukemia cell classification [5], [6], [8], [9]. However, most existing methods focus mainly on classification accuracy and do not estimate prediction confidence or detect changes in data distribution. As a result, their performance may degrade when exposed to unseen or unfamiliar samples [1], [2].')
    add_paragraph(doc, 'To address these limitations, this paper proposes an adaptive leukemia cell detection and classification framework based on a hybrid deep learning approach. A Convolutional Autoencoder (CAE) is used to extract meaningful latent features from microscopic blood cell images, and a Multilayer Perceptron (MLP) is employed to classify leukemia (hem) and normal cells [11]. This combination improves feature representation and classification performance.')
    add_paragraph(doc, 'Furthermore, the proposed framework incorporates Monte Carlo Dropout to estimate predictive uncertainty and uses reconstruction error from the autoencoder to identify distribution drift [1], [2]. By combining these techniques, the system can detect unreliable predictions and support future adaptive retraining. This enhances the robustness, reliability, and adaptability of the model, making it suitable for real-world computer-aided leukemia diagnosis.')

    add_heading(doc, 'II. RELATED WORK', 1)
    add_paragraph(doc, 'Several research works have explored the application of deep learning techniques for automated leukemia detection and classification using microscopic blood smear images. Recent studies have employed Convolutional Neural Networks (CNNs), Vision Transformers (ViTs), transfer learning, and hybrid deep learning models to improve diagnostic accuracy and reduce manual effort.')
    add_paragraph(doc, 'Somasundaram and Basak proposed a VGG11 backbone-based Faster R-CNN model for leukemia detection and stage classification from blood smear images [3]. The proposed approach achieved high classification performance by combining object detection with deep feature extraction. However, the model mainly focused on detection accuracy and did not estimate prediction uncertainty.')
    add_paragraph(doc, 'Preethika and Ananthajothi developed a hybrid Vision Transformer (ViT) and CNN framework for leukemia detection [8]. Their method effectively captured both local and global image features, resulting in improved classification performance. However, the framework lacked mechanisms for uncertainty estimation and distribution drift detection.')
    add_paragraph(doc, 'Nayak et al. presented a hybrid deep learning framework based on transfer learning and ensemble models for Acute Lymphoblastic Leukemia (ALL) detection [5]. The proposed model improved robustness and classification accuracy but did not support adaptive learning or confidence evaluation for unseen samples.')
    add_paragraph(doc, 'Wu et al. and Greco et al. investigated distribution drift detection methods for medical imaging and deep learning systems [1], [2]. Their studies highlighted the importance of identifying changes in data distribution to improve model reliability. However, these approaches were not specifically designed for leukemia diagnosis and did not integrate classification with uncertainty estimation.')
    add_paragraph(doc, 'Research Gap: Existing studies primarily focus on improving leukemia classification accuracy using deep learning models. However, most approaches do not evaluate prediction confidence or detect distribution drift, limiting their reliability in real-world clinical applications. The proposed system addresses this gap by integrating a Convolutional Autoencoder (CAE), an MLP classifier, Monte Carlo Dropout-based uncertainty estimation, and reconstruction error analysis into a unified framework for accurate and reliable leukemia diagnosis.')

    add_heading(doc, 'III. PROPOSED SYSTEM', 1)
    add_paragraph(doc, 'The proposed system presents an adaptive framework for leukemia cell detection and classification using a hybrid deep learning approach. The framework integrates data preprocessing, feature extraction, supervised classification, uncertainty estimation, and distribution drift detection into a unified pipeline. Initially, microscopic blood smear images are preprocessed and normalized before being passed through a Convolutional Autoencoder (CAE), which learns meaningful latent representations of blood cell morphology. The extracted features are then classified using a Multilayer Perceptron (MLP) classifier to distinguish leukemia (hem) cells from normal cells. To improve prediction reliability, Monte Carlo Dropout is employed to estimate predictive uncertainty, while reconstruction error analysis is performed to measure the similarity between input images and the learned data distribution. The combination of predictive uncertainty and reconstruction error enables effective detection of distribution drift, thereby improving the robustness and adaptability of the proposed leukemia diagnosis system.')

    add_heading(doc, 'IV. SYSTEM ARCHITECTURE', 1)
    add_paragraph(doc, 'The overall architecture of the proposed system is designed as a modular pipeline that integrates multiple AI components to support clinical deployment and continuous learning.')
    add_heading(doc, 'A. Input Layer', 2)
    add_paragraph(doc, 'The system begins with the clinical user providing input in the form of a microscopic blood smear image via a unified web interface.')
    add_heading(doc, 'B. Feature Extraction Module', 2)
    add_paragraph(doc, 'The uploaded input is processed using a Convolutional Autoencoder (CAE). Rather than utilizing raw pixels, the encoder half of the CAE isolates structurally significant texture and shape features, stripping away biological noise to create a dense latent representation.')
    add_heading(doc, 'C. Diagnostic & Verification Module', 2)
    add_paragraph(doc, 'The extracted features are fed into a Multilayer Perceptron (MLP). During this phase, Monte Carlo Dropout performs multiple stochastic forward passes to evaluate the variance of the predictions (Epistemic Uncertainty). Concurrently, the original image is passed through the full Autoencoder to calculate the Mean Squared Error (MSE) of the reconstruction (Aleatoric Uncertainty).')
    add_heading(doc, 'D. Adaptive MLOps Module', 2)
    add_paragraph(doc, 'If the uncertainty score or reconstruction error breaches established mathematical safety thresholds, the system suppresses the primary diagnosis and flags the sample as out-of-distribution (OOD). These flagged samples are stored in a drift buffer database. An offline adaptive retraining loop is then periodically triggered to ingest this buffer, retrain the primary models, and hot-swap the updated weights into production without downtime.')

    add_heading(doc, 'V. METHODOLOGY', 1)
    add_paragraph(doc, 'The proposed methodology consists of six sequential stages for leukemia detection and distribution drift identification. The workflow begins with preprocessing microscopic blood smear images, followed by feature extraction, classification, uncertainty estimation, reconstruction error analysis, and drift detection.')
    add_heading(doc, 'A. Data Preprocessing', 2)
    add_paragraph(doc, 'Microscopic blood smear images from the C-NMC leukemia dataset are resized and normalized by scaling pixel values to the range of 0–1. This preprocessing ensures uniform image quality and improves the learning capability of the deep learning model.')
    add_heading(doc, 'B. Feature Extraction', 2)
    add_paragraph(doc, 'A Convolutional Autoencoder (CAE) is employed to learn compact latent representations of blood cell images. The encoder extracts meaningful structural and texture features, while the decoder reconstructs the input image for reconstruction error analysis.')
    add_heading(doc, 'C. Classification', 2)
    add_paragraph(doc, 'The extracted latent features are normalized using StandardScaler and provided to a Multilayer Perceptron (MLP) classifier. The MLP predicts whether the input image belongs to the leukemia (hem) or normal class.')
    add_heading(doc, 'D. Uncertainty Estimation', 2)
    add_paragraph(doc, 'To evaluate prediction confidence, Monte Carlo Dropout is applied during inference by performing multiple stochastic forward passes. Predictive entropy is computed to estimate the uncertainty associated with each prediction.')
    add_heading(doc, 'E. Reconstruction Error Analysis', 2)
    add_paragraph(doc, 'The reconstruction quality of the autoencoder is measured using Mean Squared Error (MSE) between the original and reconstructed images. A higher reconstruction error indicates that the input sample differs from the learned data distribution.')
    add_heading(doc, 'F. Drift Detection', 2)
    add_paragraph(doc, 'Finally, predictive uncertainty and reconstruction error are combined using a threshold-based decision rule to detect distribution drift. Samples exceeding the predefined thresholds are identified as unreliable and can be considered for future adaptive retraining, thereby improving the robustness of the proposed framework.')

    add_heading(doc, 'VI. IMPLEMENTATION DETAILS', 1)
    add_paragraph(doc, 'The proposed framework is implemented using the following algorithms and techniques:')
    add_heading(doc, 'A. Data Preprocessing', 2)
    add_paragraph(doc, 'Technique: Min-Max Normalization\nPurpose: Normalize pixel values to the range of 0–1 for consistent model training.')
    add_heading(doc, 'B. Feature Extraction', 2)
    add_paragraph(doc, 'Technique: Convolutional Autoencoder (CAE)\nPurpose: Learn compact latent representations by extracting structural and texture features from blood smear images.')
    add_heading(doc, 'C. Feature Scaling', 2)
    add_paragraph(doc, 'Technique: StandardScaler (Z-score Normalization)\nPurpose: Normalize the extracted feature vectors before classification.')
    add_heading(doc, 'D. Classification', 2)
    add_paragraph(doc, 'Technique: Multilayer Perceptron (MLP)\nPurpose: Classify blood cell images into leukemia (hem)/normal classes using fully connected layers with ReLU activation and dropout regularization.')
    add_heading(doc, 'E. Uncertainty Estimation', 2)
    add_paragraph(doc, 'Technique: Monte Carlo Dropout\nPurpose: Estimate prediction confidence by performing multiple stochastic forward passes and computing predictive entropy.')
    add_heading(doc, 'F. Reconstruction Error Analysis', 2)
    add_paragraph(doc, 'Technique: Mean Squared Error (MSE)\nPurpose: Measure the difference between the original and reconstructed images to identify unfamiliar samples.')
    add_heading(doc, 'G. Distribution Drift Detection', 2)
    add_paragraph(doc, 'Technique: Threshold-Based Decision Rule\nPurpose: Combine predictive uncertainty and reconstruction error to detect distribution drift and identify unreliable predictions.')

    add_heading(doc, 'VII. RESULTS AND EVALUATION', 1)
    add_paragraph(doc, 'The proposed system was evaluated using the standardized C-NMC leukemia dataset. The evaluation focuses on measuring the effectiveness of the primary classification, the reliability of the safety thresholds, and the measurable improvement yielded by the adaptive retraining pipeline.')
    add_heading(doc, 'A. Evaluation Metrics', 2)
    add_paragraph(doc, 'To analyze system performance, the following metrics are used: Accuracy, Precision, Recall (Sensitivity), and Specificity. Due to the fatal nature of false negatives in oncology, maximizing Leukemia Recall was prioritized.')
    add_heading(doc, 'B. Efficacy of Failsafe Mechanisms', 2)
    add_paragraph(doc, 'When subjected to simulated data drift via heavy Gaussian noise and rotational transformations, standard deterministic classifiers output erroneous predictions with dangerous overconfidence. The proposed system successfully mitigated this; both the MC Dropout Variance and Autoencoder MSE spiked beyond the statistically defined baseline thresholds (Mean + Standard Deviation), successfully triggering the "Manual Review" protocol and preventing silent failures.')
    add_heading(doc, 'C. Adaptive Retraining Improvement', 2)
    add_paragraph(doc, 'The efficacy of the MLOps pipeline was tested by ingesting anomalous buffered samples and executing the offline retraining loop. The results demonstrate that the continuous-learning pipeline successfully learned from OOD data. By prioritizing patient safety, the system achieved a significant 3.35% increase in Leukemia Recall (from 88.46% to 91.81%), reducing fatal false negatives, with only a minor and clinically acceptable trade-off in normal specificity (from 77.05% to 74.59%). Overall accuracy increased to 84.05%.')

    add_heading(doc, 'VIII. ADVANTAGES AND LIMITATIONS', 1)
    add_heading(doc, 'A. Advantages', 2)
    add_paragraph(doc, '1. Improved Reliability: Combines classification with uncertainty estimation to provide more trustworthy predictions.\n2. Uncertainty Awareness: Uses Monte Carlo Dropout and entropy to measure prediction confidence.\n3. Drift Detection Capability: Detects distribution changes using reconstruction error and uncertainty.\n4. Robust Performance: Handles variations in data more effectively compared to traditional models.\n5. Adaptive System Design: Supports retraining with new data, making it suitable for dynamic environments.\n6. Hybrid Approach: Integrates unsupervised and supervised learning for better feature representation and classification.')
    add_heading(doc, 'B. Limitations', 2)
    add_paragraph(doc, '1. Dependence on Hardware Requirements: The necessity to run multiple stochastic forward passes (MC Dropout) and full image reconstructions increases the computational latency during inference compared to standard deterministic models.\n2. Sensitivity vs. Specificity Trade-offs: As demonstrated during adaptive retraining, increasing the systems sensitivity to cancerous cells can result in a minor reduction in specificity, leading to a higher rate of manual clinical reviews for healthy patients.\n3. Dataset Dependency: The baseline thresholds for uncertainty and reconstruction error are heavily dependent on the quality and diversity of the initial C-NMC dataset; poor initial data could lead to hyper-sensitive thresholding.\n4. Not a Replacement for Medical Professionals: The system is strictly designed as a clinical decision support tool and cannot fully replace human pathology expertise.')

    add_heading(doc, 'IX. CONCLUSION', 1)
    add_paragraph(doc, 'This project presents an adaptive and reliable leukemia cell detection system using a hybrid deep learning approach that integrates feature learning, classification, uncertainty estimation, and drift detection into a unified pipeline. A convolutional autoencoder is utilized to learn meaningful latent representations of microscopic cell images, which are then used by a multilayer perceptron (MLP) classifier to achieve accurate classification of leukemia and normal cells. Beyond accuracy, the system emphasizes reliability by incorporating Monte Carlo Dropout to estimate predictive uncertainty and entropy to quantify confidence levels. Additionally, reconstruction error from the autoencoder is used to assess how well new data aligns with the learned distribution, enabling effective detection of distribution drift. By combining uncertainty and reconstruction error, the system can identify unreliable predictions and adapt to changing data conditions, addressing a key limitation of traditional models. Overall, the proposed framework not only achieves strong classification performance but also enhances robustness, interpretability, and adaptability, making it well-suited for real-world medical applications where both accuracy and trustworthiness are essential.')

    add_heading(doc, 'X. FUTURE WORK', 1)
    add_paragraph(doc, '1. Integration of Vision Transformers (ViTs): Replacing the Convolutional Autoencoder with transformer-based architectures to better capture global morphological dependencies in blood smear images.\n2. Edge Hardware Deployment: Optimizing the model weights using quantization techniques to allow the diagnostic software to run efficiently on low-power devices in rural or underfunded clinics.\n3. Multi-Centric Clinical Trials: Validating the adaptive retraining pipeline across varying hospital data domains (e.g., varying scanning equipment and staining techniques) to ensure robustness against severe cross-institutional drift.\n4. Federated Learning: Implementing decentralized retraining pipelines to allow multiple hospitals to contribute to the adaptive model without sharing sensitive patient data.')

    doc.save('D:\\Leukemia_Project\\Corrected_IEEE_Paper.docx')
    print("Docx created successfully.")
except Exception as e:
    print(f"Error: {e}")
