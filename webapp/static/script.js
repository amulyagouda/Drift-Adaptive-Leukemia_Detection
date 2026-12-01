document.addEventListener('DOMContentLoaded', () => {
    const $ = id => document.getElementById(id);
    const dropZone = $('drop-zone'), fileInput = $('file-input'), uploadSection = $('upload-section');
    const resultSection = $('result-section'), loadingOverlay = $('loading-overlay'), btnReset = $('btn-reset');
    const previewImage = $('preview-image'), diagnosisText = $('diagnosis-text');
    const confidenceVal = $('confidence-val'), confidenceBar = $('confidence-bar');
    const uncertaintyVal = $('uncertainty-val'), uncertaintyBar = $('uncertainty-bar'), uncertaintyMarker = $('uncertainty-marker');
    const reconVal = $('recon-val'), reconBar = $('recon-bar'), reconMarker = $('recon-marker');
    const anomalyAlert = $('anomaly-alert'), safeAlert = $('safe-alert');
    const btnAdminToggle = $('btn-admin-toggle'), clinicalView = $('clinical-view'), adminView = $('admin-view');
    const btnRetrain = $('btn-retrain'), btnDownloadReport = $('btn-download-report'), terminalBody = $('terminal-body');
    const versionTag = $('version-tag'), bufferCount = document.querySelector('.status-circle');
    let isAdminView = false;

    btnAdminToggle.addEventListener('click', () => {
        isAdminView = !isAdminView;
        clinicalView.classList.toggle('hidden', isAdminView);
        adminView.classList.toggle('hidden', !isAdminView);
        btnAdminToggle.style.color = isAdminView ? 'var(--accent)' : 'var(--text-secondary)';
        if (isAdminView) refreshBufferStatus();
    });

    async function refreshBufferStatus() {
        try {
            const response = await fetch('/api/buffer/status');
            if (!response.ok) return;
            const status = await response.json();
            if (bufferCount) bufferCount.textContent = `${status.count}/${status.max_size}`;
            const detail = document.querySelector('.status-text p');
            if (detail) detail.textContent = `${status.verified_count} human-reviewed; ${status.count} total buffered`;
        } catch (error) { console.error('Unable to load drift buffer status:', error); }
    }

    function appendLog(text, kind = '') {
        const line = document.createElement('div');
        line.className = `terminal-line ${kind}`;
        line.textContent = `${new Date().toLocaleTimeString()} ${text}`;
        terminalBody.appendChild(line);
    }

    btnRetrain.addEventListener('click', async () => {
        btnRetrain.disabled = true;
        btnDownloadReport.classList.add('hidden');
        terminalBody.replaceChildren();
        appendLog('[System] Starting adaptive retraining. Only human-verified labels are used.');
        try {
            const response = await fetch('/api/retraining/run', { method: 'POST' });
            const result = await response.json();
            if (!response.ok) throw new Error(result.error || 'Retraining failed.');
            const metrics = result.metrics;
            appendLog(`[Success] Held-out accuracy ${(Number(metrics.new_accuracy) * 100).toFixed(2)}%; recall ${(Number(metrics.new_recall) * 100).toFixed(2)}%.`, 'success');
            versionTag.textContent = metrics.model_version;
            versionTag.classList.add('updated');
            btnDownloadReport.classList.remove('hidden');
        } catch (error) { appendLog(`[Error] ${error.message}`); }
        finally { btnRetrain.disabled = false; await refreshBufferStatus(); }
    });

    const fmtPercent = value => Number.isFinite(Number(value)) ? `${(Number(value) * 100).toFixed(2)}%` : 'N/A';
    const fmtMetric = value => Number.isFinite(Number(value)) ? Number(value).toFixed(4) : 'N/A';
    const escapeHtml = value => String(value ?? 'N/A').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

    async function downloadLatestReport() {
        const response = await fetch('/api/retraining/metrics');
        const metrics = await response.json();
        if (!response.ok) throw new Error(metrics.error || 'Latest evaluated metrics are unavailable.');
        const report = document.createElement('div');
        report.style.cssText = 'position:fixed;left:-10000px;top:0;width:720px;padding:32px;background:#fff;color:#172033;font:14px Arial,sans-serif;';
        const rows = [
            ['Accuracy', fmtPercent(metrics.old_accuracy), fmtPercent(metrics.new_accuracy)],
            ['Leukemia precision', fmtMetric(metrics.new_precision), '—'],
            ['Leukemia recall / sensitivity', fmtMetric(metrics.new_recall), '—'],
            ['Leukemia F1 score', fmtMetric(metrics.new_f1), '—'],
            ['Normal specificity', '—', fmtMetric(metrics.new_specificity)],
            ['Verified drift images', '—', metrics.num_new_samples],
            ['Replay training samples', '—', metrics.num_replay_samples]
        ];
        report.innerHTML = `<h1>Leukemia Model Retraining Report</h1><p><b>Evaluated:</b> ${escapeHtml(metrics.generated_at ? new Date(metrics.generated_at).toLocaleString() : 'N/A')}</p><p><b>Model:</b> ${escapeHtml(metrics.model_version)} &nbsp; <b>Evaluation:</b> ${escapeHtml(metrics.evaluation_set || 'N/A')}</p><p>Metrics below are computed after the most recent training run on the held-out validation set; no illustrative/static performance values are used.</p><table style="width:100%;border-collapse:collapse"><thead><tr><th style="text-align:left">Metric</th><th>Before</th><th>After</th></tr></thead><tbody>${rows.map(row => `<tr>${row.map(cell => `<td style="border:1px solid #ccd3df;padding:9px">${escapeHtml(cell)}</td>`).join('')}</tr>`).join('')}</tbody></table><h3>Confusion matrix counts</h3><pre>${escapeHtml(JSON.stringify(metrics.confusion_matrix || {}, null, 2))}</pre><p>Human review is required for clinical interpretation. This report is not a diagnosis.</p>`;
        document.body.appendChild(report);
        try {
            await html2pdf().set({ margin: 10, filename: 'Leukemia_AI_Retraining_Report.pdf', image: {type:'jpeg',quality:0.98}, html2canvas:{scale:2}, jsPDF:{unit:'mm',format:'a4',orientation:'portrait'} }).from(report).save();
        } finally { report.remove(); }
    }
    btnDownloadReport.addEventListener('click', async () => {
        btnDownloadReport.disabled = true;
        try { await downloadLatestReport(); } catch (error) { alert(error.message); }
        finally { btnDownloadReport.disabled = false; }
    });

    dropZone.addEventListener('click', () => fileInput.click());
    dropZone.addEventListener('dragover', event => { event.preventDefault(); dropZone.classList.add('dragover'); });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
    dropZone.addEventListener('drop', event => { event.preventDefault(); dropZone.classList.remove('dragover'); if (event.dataTransfer.files.length) handleFile(event.dataTransfer.files[0]); });
    fileInput.addEventListener('change', event => { if (event.target.files.length) handleFile(event.target.files[0]); });
    btnReset.addEventListener('click', () => { resultSection.classList.add('hidden'); uploadSection.classList.remove('hidden'); fileInput.value = ''; });

    function handleFile(file) {
        if (!file.type.startsWith('image/')) return alert('Please upload an image file.');
        const reader = new FileReader();
        reader.onload = event => { previewImage.src = event.target.result; };
        reader.readAsDataURL(file);
        uploadImage(file);
    }

    async function uploadImage(file) {
        uploadSection.classList.add('hidden'); resultSection.classList.remove('hidden'); loadingOverlay.classList.remove('hidden');
        confidenceBar.style.width = uncertaintyBar.style.width = reconBar.style.width = '0%';
        anomalyAlert.classList.add('hidden'); safeAlert.classList.add('hidden');
        const formData = new FormData(); formData.append('file', file);
        try {
            const response = await fetch('/api/predict', {method:'POST',body:formData});
            const data = await response.json();
            if (!response.ok || data.error) throw new Error(data.error || 'Prediction request failed.');
            updateUI(data); await refreshBufferStatus();
        } catch (error) { alert(error.message || 'Prediction failed.'); btnReset.click(); }
        finally { loadingOverlay.classList.add('hidden'); }
    }

    function updateUI(data) {
        diagnosisText.textContent = data.diagnosis;
        diagnosisText.className = data.diagnosis.includes('Leukemia') ? 'diagnosis-leukemia' : 'diagnosis-normal';
        const confidence = data.confidence * 100;
        confidenceVal.textContent = `${confidence.toFixed(1)}%`; confidenceBar.style.width = `${confidence}%`;
        uncertaintyVal.textContent = Number(data.uncertainty).toFixed(6);
        const maxUncertainty = Math.max(data.uncertainty_threshold * 2.5, 1e-8);
        uncertaintyBar.style.width = `${Math.min(data.uncertainty / maxUncertainty * 100, 100)}%`;
        uncertaintyMarker.style.left = `${Math.min(data.uncertainty_threshold / maxUncertainty * 100, 100)}%`;
        uncertaintyBar.style.backgroundColor = data.uncertainty > data.uncertainty_threshold ? 'var(--warning)' : 'var(--success)';
        reconVal.textContent = Number(data.recon_error).toFixed(6);
        const maxRecon = Math.max(data.recon_threshold * 2, 1e-8);
        reconBar.style.width = `${Math.min(data.recon_error / maxRecon * 100, 100)}%`;
        reconMarker.style.left = `${Math.min(data.recon_threshold / maxRecon * 100, 100)}%`;
        reconBar.style.backgroundColor = data.recon_error > data.recon_threshold ? 'var(--warning)' : 'var(--success)';
        (data.is_anomaly ? anomalyAlert : safeAlert).classList.remove('hidden');
    }
});
