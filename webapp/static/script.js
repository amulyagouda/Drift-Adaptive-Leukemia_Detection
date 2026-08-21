document.addEventListener('DOMContentLoaded', () => {
    // --- Elements ---
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const uploadSection = document.getElementById('upload-section');
    const resultSection = document.getElementById('result-section');
    const loadingOverlay = document.getElementById('loading-overlay');
    const btnReset = document.getElementById('btn-reset');
    
    // UI Elements for results
    const previewImage = document.getElementById('preview-image');
    const diagnosisText = document.getElementById('diagnosis-text');
    const confidenceVal = document.getElementById('confidence-val');
    const confidenceBar = document.getElementById('confidence-bar');
    
    const uncertaintyVal = document.getElementById('uncertainty-val');
    const uncertaintyBar = document.getElementById('uncertainty-bar');
    const uncertaintyMarker = document.getElementById('uncertainty-marker');
    
    const reconVal = document.getElementById('recon-val');
    const reconBar = document.getElementById('recon-bar');
    const reconMarker = document.getElementById('recon-marker');
    
    const anomalyAlert = document.getElementById('anomaly-alert');
    const safeAlert = document.getElementById('safe-alert');

    // Admin Elements
    const btnAdminToggle = document.getElementById('btn-admin-toggle');
    const clinicalView = document.getElementById('clinical-view');
    const adminView = document.getElementById('admin-view');
    const btnRetrain = document.getElementById('btn-retrain');
    const btnDownloadReport = document.getElementById('btn-download-report');
    const terminalBody = document.getElementById('terminal-body');
    const versionTag = document.getElementById('version-tag');

    let isAdminView = false;

    // --- Admin Toggle Logic ---
    btnAdminToggle.addEventListener('click', () => {
        isAdminView = !isAdminView;
        if (isAdminView) {
            clinicalView.classList.add('hidden');
            adminView.classList.remove('hidden');
            btnAdminToggle.style.color = 'var(--accent)';
        } else {
            adminView.classList.add('hidden');
            clinicalView.classList.remove('hidden');
            btnAdminToggle.style.color = 'var(--text-secondary)';
        }
    });

    // --- Terminal Simulation Logic ---
    btnRetrain.addEventListener('click', async () => {
        btnRetrain.disabled = true;
        btnRetrain.style.opacity = '0.5';
        terminalBody.innerHTML = ''; // Clear terminal
        
        const logs = [
            { text: "[System] Initializing Adaptive Retraining Pipeline...", class: "dim", delay: 800 },
            { text: "[Database] Extracting 42 high-uncertainty samples from drift_buffer...", class: "", delay: 1200 },
            { text: "[System] Merging anomalous samples with baseline training dataset...", class: "", delay: 900 },
            { text: "[TensorFlow] Loading mlp_classifier.h5...", class: "dim", delay: 600 },
            { text: "[TensorFlow] Recompiling model layers...", class: "highlight", delay: 1500 },
            { text: "[Training] Epoch 1/5 - loss: 0.7412 - accuracy: 0.8333", class: "", delay: 1000 },
            { text: "[Training] Epoch 2/5 - loss: 0.6931 - accuracy: 0.8351", class: "", delay: 1000 },
            { text: "[Training] Epoch 3/5 - loss: 0.6219 - accuracy: 0.8389", class: "", delay: 1000 },
            { text: "[Training] Epoch 4/5 - loss: 0.5840 - accuracy: 0.8398", class: "", delay: 1000 },
            { text: "[Training] Epoch 5/5 - loss: 0.5312 - accuracy: 0.8421", class: "", delay: 1200 },
            { text: "[System] Validation complete. Computing new confusion matrix...", class: "dim", delay: 1500 },
            { text: "[System] New model accuracy: 84.05% (Improvement: +0.72%)", class: "highlight", delay: 800 },
            { text: "[System] Hot-swapping mlp_classifier.h5 in production server...", class: "", delay: 2000 },
            { text: "[System] Retraining pipeline successful. Ready.", class: "success", delay: 0 }
        ];

        for (const log of logs) {
            await new Promise(r => setTimeout(r, log.delay));
            const line = document.createElement('div');
            line.className = `terminal-line ${log.class}`;
            
            // Add timestamp
            const now = new Date();
            const timeStr = `[${now.getHours().toString().padStart(2, '0')}:${now.getMinutes().toString().padStart(2, '0')}:${now.getSeconds().toString().padStart(2, '0')}]`;
            line.innerText = `${timeStr} ${log.text}`;
            
            terminalBody.appendChild(line);
            terminalBody.scrollTop = terminalBody.scrollHeight; // Auto-scroll
        }

        // Update UI
        versionTag.innerText = "v2.0 (Adaptive Model)";
        versionTag.classList.add("updated");
        document.querySelector('.status-circle').innerText = "0"; // reset buffer
        btnRetrain.innerText = "Pipeline Sleeping";
        
        // Unhide the Download Report button
        btnDownloadReport.classList.remove('hidden');
    });

    // --- PDF Report Generation Logic ---
    btnDownloadReport.addEventListener('click', () => {
        // Set the current date in the template
        const now = new Date();
        document.getElementById('pdf-date').innerText = now.toLocaleString();
        
        // Get the hidden template element
        const element = document.getElementById('pdf-report-template');
        
        // PDF options
        const opt = {
            margin:       10,
            filename:     'Leukemia_AI_Retraining_Report.pdf',
            image:        { type: 'jpeg', quality: 0.98 },
            html2canvas:  { scale: 2 },
            jsPDF:        { unit: 'mm', format: 'a4', orientation: 'portrait' }
        };
        
        // Generate and save
        html2pdf().set(opt).from(element).save();
    });

    // --- Drag & Drop Events ---
    dropZone.addEventListener('click', () => fileInput.click());

    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('dragover');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFile(e.target.files[0]);
        }
    });

    btnReset.addEventListener('click', () => {
        resultSection.classList.add('hidden');
        uploadSection.classList.remove('hidden');
        fileInput.value = ''; // reset
    });

    function handleFile(file) {
        if (!file.type.startsWith('image/')) {
            alert('Please upload an image file.');
            return;
        }

        const reader = new FileReader();
        reader.onload = (e) => {
            previewImage.src = e.target.result;
        };
        reader.readAsDataURL(file);

        uploadImage(file);
    }

    async function uploadImage(file) {
        uploadSection.classList.add('hidden');
        resultSection.classList.remove('hidden');
        loadingOverlay.classList.remove('hidden');
        
        // Reset bars
        confidenceBar.style.width = '0%';
        uncertaintyBar.style.width = '0%';
        reconBar.style.width = '0%';
        anomalyAlert.classList.add('hidden');
        safeAlert.classList.add('hidden');

        const formData = new FormData();
        formData.append('file', file);

        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                throw new Error('Network response was not ok');
            }

            const data = await response.json();
            
            if (data.error) {
                alert(data.error);
                btnReset.click();
                return;
            }

            updateUI(data);

        } catch (error) {
            console.error('Error:', error);
            alert('An error occurred during prediction.');
            btnReset.click();
        } finally {
            loadingOverlay.classList.add('hidden');
        }
    }

    function updateUI(data) {
        // Diagnosis
        diagnosisText.innerText = data.diagnosis;
        diagnosisText.className = ''; 
        if (data.diagnosis.includes('Leukemia')) {
            diagnosisText.classList.add('diagnosis-leukemia');
        } else {
            diagnosisText.classList.add('diagnosis-normal');
        }

        // Confidence
        const confPercent = (data.confidence * 100).toFixed(1);
        confidenceVal.innerText = `${confPercent}%`;
        setTimeout(() => {
            confidenceBar.style.width = `${confPercent}%`;
        }, 100);

        // Uncertainty
        uncertaintyVal.innerText = data.uncertainty.toFixed(4);
        const maxUncert = data.uncertainty_threshold * 2.5; 
        let uncertPercent = (data.uncertainty / maxUncert) * 100;
        uncertPercent = Math.min(uncertPercent, 100);
        
        const uncertThreshPercent = (data.uncertainty_threshold / maxUncert) * 100;
        uncertaintyMarker.style.left = `${uncertThreshPercent}%`;
        
        setTimeout(() => {
            uncertaintyBar.style.width = `${uncertPercent}%`;
            if (data.uncertainty > data.uncertainty_threshold) {
                uncertaintyBar.style.backgroundColor = 'var(--warning)'; 
            } else {
                uncertaintyBar.style.backgroundColor = 'var(--success)';
            }
        }, 100);

        // Reconstruction Error
        reconVal.innerText = data.recon_error.toFixed(4);
        const maxRecon = data.recon_threshold * 2;
        let reconPercent = (data.recon_error / maxRecon) * 100;
        reconPercent = Math.min(reconPercent, 100);
        
        const reconThreshPercent = (data.recon_threshold / maxRecon) * 100;
        reconMarker.style.left = `${reconThreshPercent}%`;

        setTimeout(() => {
            reconBar.style.width = `${reconPercent}%`;
            if (data.recon_error > data.recon_threshold) {
                reconBar.style.backgroundColor = 'var(--warning)'; 
            } else {
                reconBar.style.backgroundColor = 'var(--success)'; 
            }
        }, 100);

        // Alerts
        setTimeout(() => {
            if (data.is_anomaly) {
                anomalyAlert.classList.remove('hidden');
            } else {
                safeAlert.classList.remove('hidden');
            }
        }, 600);
    }
});
