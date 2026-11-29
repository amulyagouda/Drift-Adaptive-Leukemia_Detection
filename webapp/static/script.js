document.addEventListener('DOMContentLoaded', () => {
    // --- Elements ---
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const uploadSection = document.getElementById('upload-section');
    const resultSection = document.getElementById('result-section');
    const loadingOverlay = document.getElementById('loading-overlay');
    const btnReset = document.getElementById('btn-reset');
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
    const bufferCount = document.querySelector('.status-circle');

    // Show the live buffer count on the main screen as well as in the admin view.
    let clinicalBufferCount = document.getElementById('clinical-buffer-count');
    if (!clinicalBufferCount && clinicalView) {
        const statusLine = document.createElement('p');
        statusLine.className = 'metric-help';
        statusLine.innerHTML = 'Drift buffer: <span id="clinical-buffer-count">Loading…</span>';
        clinicalView.prepend(statusLine);
        clinicalBufferCount = statusLine.querySelector('#clinical-buffer-count');
    }

    let isAdminView = false;
    let latestMetrics = null;

    btnAdminToggle.addEventListener('click', () => {
        isAdminView = !isAdminView;
        if (isAdminView) {
            clinicalView.classList.add('hidden');
            adminView.classList.remove('hidden');
            btnAdminToggle.style.color = 'var(--accent)';
            refreshBufferStatus();
        } else {
            adminView.classList.add('hidden');
            clinicalView.classList.remove('hidden');
            btnAdminToggle.style.color = 'var(--text-secondary)';
        }
    });

    async function refreshBufferStatus() {
        try {
            const response = await fetch('/api/buffer/status');
            if (!response.ok) return;
            const status = await response.json();
            const countText = `${status.count}/${status.max_size}`;
            if (bufferCount) bufferCount.textContent = countText;
            if (clinicalBufferCount) clinicalBufferCount.textContent = countText;
        } catch (error) {
            console.error('Unable to load drift buffer status:', error);
            if (clinicalBufferCount) clinicalBufferCount.textContent = 'Unavailable';
        }
    }

    // Demo retraining remains a UI simulation; report metrics are loaded from
    // the latest metrics.json produced by running Notebook 10, never mock values.
    btnRetrain.addEventListener('click', async () => {
        btnRetrain.disabled = true;
        btnRetrain.style.opacity = '0.5';
        btnDownloadReport.classList.add('hidden');
        terminalBody.innerHTML = '';
        const logs = [
            { text: '[System] Demo pipeline simulation started.', class: 'dim', delay: 500 },
            { text: '[System] Run Notebook 10 to train/evaluate and write fresh metrics.json.', class: '', delay: 700 }
        ];
        try {
            for (const log of logs) {
                await new Promise(resolve => setTimeout(resolve, log.delay));
                const line = document.createElement('div');
                line.className = `terminal-line ${log.class}`;
                line.innerText = `${new Date().toLocaleTimeString()} ${log.text}`;
                terminalBody.appendChild(line);
            }
            const response = await fetch('/api/retraining/metrics');
            if (!response.ok) throw new Error('No current metrics. Run Notebook 10 first.');
            latestMetrics = await response.json();
            const line = document.createElement('div');
            line.className = 'terminal-line success';
            line.innerText = `[Metrics] Latest evaluated accuracy: ${formatPercent(latestMetrics.new_accuracy)}.`;
            terminalBody.appendChild(line);
            btnDownloadReport.classList.remove('hidden');
            versionTag.textContent = latestMetrics.model_version || 'Latest evaluated model';
            versionTag.classList.add('updated');
        } catch (error) {
            latestMetrics = null;
            const line = document.createElement('div');
            line.className = 'terminal-line';
            line.innerText = `[Info] ${error.message}`;
            terminalBody.appendChild(line);
        } finally {
            btnRetrain.disabled = false;
            btnRetrain.style.opacity = '1';
            await refreshBufferStatus();
        }
    });

    function formatPercent(value) {
        const numeric = Number(value);
        return Number.isFinite(numeric) ? `${(numeric * 100).toFixed(2)}%` : 'N/A';
    }

    function formatMetric(value) {
        const numeric = Number(value);
        return Number.isFinite(numeric) ? numeric.toFixed(4) : 'N/A';
    }

    function setReportValue(id, value) {
        const element = document.getElementById(id);
        if (element) element.textContent = value;
    }

    async function downloadLatestReport() {
        const response = await fetch('/api/retraining/metrics');
        if (!response.ok) throw new Error('Latest metrics are unavailable. Run Notebook 10 first.');
        const metrics = await response.json();
        latestMetrics = metrics;

        setReportValue('pdf-date', metrics.generated_at ? new Date(metrics.generated_at).toLocaleString() : 'N/A');
        setReportValue('pdf-model-version', metrics.model_version || 'Not specified');
        setReportValue('pdf-new-samples', metrics.num_new_samples ?? 'N/A');
        setReportValue('pdf-replay-samples', metrics.num_replay_samples ?? 'N/A');
        setReportValue('pdf-old-accuracy', formatPercent(metrics.old_accuracy));
        setReportValue('pdf-new-accuracy', formatPercent(metrics.new_accuracy));
        setReportValue('pdf-accuracy-change', formatPercentDelta(metrics.old_accuracy, metrics.new_accuracy));
        setReportValue('pdf-precision', formatMetric(metrics.new_precision));
        setReportValue('pdf-recall', formatMetric(metrics.new_recall));
        setReportValue('pdf-f1', formatMetric(metrics.new_f1));
        setReportValue('pdf-specificity', formatMetric(metrics.new_specificity));
        setReportValue('pdf-mcnemar', formatMetric(metrics.mcnemar_pvalue));
        setReportValue('pdf-pipeline-status', 'Metrics loaded from latest evaluation');

        const element = document.getElementById('pdf-report-template');
        const options = {
            margin: 10,
            filename: 'Leukemia_AI_Retraining_Report.pdf',
            image: { type: 'jpeg', quality: 0.98 },
            html2canvas: { scale: 2 },
            jsPDF: { unit: 'mm', format: 'a4', orientation: 'portrait' }
        };
        await html2pdf().set(options).from(element).save();
    }

    function formatPercentDelta(before, after) {
        const delta = Number(after) - Number(before);
        return Number.isFinite(delta) ? `${delta >= 0 ? '+' : ''}${(delta * 100).toFixed(2)} pp` : 'N/A';
    }

    btnDownloadReport.addEventListener('click', async () => {
        btnDownloadReport.disabled = true;
        try {
            await downloadLatestReport();
        } catch (error) {
            alert(error.message);
        } finally {
            btnDownloadReport.disabled = false;
        }
    });

    dropZone.addEventListener('click', () => fileInput.click());
    dropZone.addEventListener('dragover', event => {
        event.preventDefault();
        dropZone.classList.add('dragover');
    });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
    dropZone.addEventListener('drop', event => {
        event.preventDefault();
        dropZone.classList.remove('dragover');
        if (event.dataTransfer.files.length > 0) handleFile(event.dataTransfer.files[0]);
    });
    fileInput.addEventListener('change', event => {
        if (event.target.files.length > 0) handleFile(event.target.files[0]);
    });
    btnReset.addEventListener('click', () => {
        resultSection.classList.add('hidden');
        uploadSection.classList.remove('hidden');
        fileInput.value = '';
    });

    function handleFile(file) {
        if (!file.type.startsWith('image/')) {
            alert('Please upload an image file.');
            return;
        }
        const reader = new FileReader();
        reader.onload = event => { previewImage.src = event.target.result; };
        reader.readAsDataURL(file);
        uploadImage(file);
    }

    async function uploadImage(file) {
        uploadSection.classList.add('hidden');
        resultSection.classList.remove('hidden');
        loadingOverlay.classList.remove('hidden');
        confidenceBar.style.width = '0%';
        uncertaintyBar.style.width = '0%';
        reconBar.style.width = '0%';
        anomalyAlert.classList.add('hidden');
        safeAlert.classList.add('hidden');
        const formData = new FormData();
        formData.append('file', file);
        try {
            const response = await fetch('/api/predict', { method: 'POST', body: formData });
            const data = await response.json();
            if (!response.ok || data.error) throw new Error(data.error || 'Prediction request failed.');
            updateUI(data);
            await refreshBufferStatus();
        } catch (error) {
            console.error('Prediction error:', error);
            alert(error.message || 'An error occurred during prediction.');
            btnReset.click();
        } finally {
            loadingOverlay.classList.add('hidden');
        }
    }

    function updateUI(data) {
        diagnosisText.innerText = data.diagnosis;
        diagnosisText.className = data.diagnosis.includes('Leukemia') ? 'diagnosis-leukemia' : 'diagnosis-normal';
        const confidencePercent = (data.confidence * 100).toFixed(1);
        confidenceVal.innerText = `${confidencePercent}%`;
        setTimeout(() => { confidenceBar.style.width = `${confidencePercent}%`; }, 100);

        uncertaintyVal.innerText = data.uncertainty.toFixed(6);
        const maxUncertainty = Math.max(data.uncertainty_threshold * 2.5, 1e-8);
        const uncertaintyPercent = Math.min((data.uncertainty / maxUncertainty) * 100, 100);
        uncertaintyMarker.style.left = `${Math.min((data.uncertainty_threshold / maxUncertainty) * 100, 100)}%`;
        setTimeout(() => {
            uncertaintyBar.style.width = `${uncertaintyPercent}%`;
            uncertaintyBar.style.backgroundColor = data.uncertainty > data.uncertainty_threshold ? 'var(--warning)' : 'var(--success)';
        }, 100);

        reconVal.innerText = data.recon_error.toFixed(6);
        const maxRecon = Math.max(data.recon_threshold * 2, 1e-8);
        const reconPercent = Math.min((data.recon_error / maxRecon) * 100, 100);
        reconMarker.style.left = `${Math.min((data.recon_threshold / maxRecon) * 100, 100)}%`;
        setTimeout(() => {
            reconBar.style.width = `${reconPercent}%`;
            reconBar.style.backgroundColor = data.recon_error > data.recon_threshold ? 'var(--warning)' : 'var(--success)';
        }, 100);

        setTimeout(() => {
            if (data.is_anomaly) anomalyAlert.classList.remove('hidden');
            else safeAlert.classList.remove('hidden');
        }, 600);
    }

    refreshBufferStatus();
});
