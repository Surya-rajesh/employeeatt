// ─────────────────────────────────────────────────────────────────────────────
// Backend availability check
// ─────────────────────────────────────────────────────────────────────────────
let backendAvailable = false;

(async () => {
  try {
    const r = await fetch('/health', { method: 'GET' });
    if (r.ok) backendAvailable = true;
  } catch (_) {
    backendAvailable = false;
  }
  if (!backendAvailable) {
    showBackendBanner();
  }
})();

function showBackendBanner() {
  const banner = document.createElement('div');
  banner.id = 'backend-banner';
  banner.style.cssText = [
    'position:fixed;top:0;left:0;right:0;z-index:9999',
    'background:#b91c1c;color:#fff;text-align:center',
    'padding:10px 16px;font-size:14px;font-weight:600',
    'box-shadow:0 2px 8px rgba(0,0,0,.3)'
  ].join(';');
  banner.innerHTML = '⚠️ The AI backend is not running. Predictions are unavailable in this preview. ' +
    'Run <code style="background:rgba(255,255,255,.2);padding:2px 6px;border-radius:4px">python app.py</code> locally to use the full app.';
  document.body.prepend(banner);
}

function backendError() {
  alert('⚠️ The Flask backend is not running.\n\nTo use predictions, run:\n  python app.py\n\nThen visit http://127.0.0.1:5000');
}

// ─────────────────────────────────────────────────────────────────────────────
// Slider live-update
// ─────────────────────────────────────────────────────────────────────────────
document.querySelectorAll('.slider').forEach(slider => {
  const out = slider.parentElement.querySelector('.range-val');
  if (out) out.textContent = slider.value;
  slider.addEventListener('input', () => {
    if (out) out.textContent = slider.value;
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// Toggle buttons
// ─────────────────────────────────────────────────────────────────────────────
document.querySelectorAll('.toggle-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const target = btn.dataset.target;
    const group = btn.closest('.toggle-group');
    group.querySelectorAll('.toggle-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById(target).value = btn.dataset.val;
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// Single-row Prediction Form
// ─────────────────────────────────────────────────────────────────────────────
const form = document.getElementById('predict-form');
const submitBtn = document.getElementById('submit-btn');
const resultPanel = document.getElementById('result-panel');
const resultCard = document.getElementById('result-card');
const resultIcon = document.getElementById('result-icon');
const resultLabel = document.getElementById('result-label');
const resultSub = document.getElementById('result-sub');
const probFill = document.getElementById('prob-fill');
const probPct = document.getElementById('prob-pct');

form.addEventListener('submit', async (e) => {
  e.preventDefault();

  const payload = {};
  new FormData(form).forEach((value, key) => {
    payload[key] = isNaN(value) ? value : Number(value);
  });

  setLoading(submitBtn, true);

  try {
    if (!backendAvailable) { backendError(); setLoading(submitBtn, false); return; }
    const res = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (data.error) throw new Error(data.error);

    const isRisk = data.prediction === 1;
    const pct = Math.round(data.probability * 100);

    resultCard.className = 'result-card ' + (isRisk ? 'risk' : 'safe');
    resultIcon.textContent = isRisk ? '🔴' : '🟢';
    resultLabel.textContent = data.label;
    resultSub.textContent = isRisk
      ? 'This employee shows a high risk of leaving the organisation.'
      : 'This employee is likely to remain with the organisation.';

    resultPanel.classList.remove('hidden');
    resultPanel.scrollIntoView({ behavior: 'smooth', block: 'center' });

    animateBar(probFill, probPct, pct);

  } catch (err) {
    alert('Prediction failed: ' + err.message);
  } finally {
    setLoading(submitBtn, false);
  }
});

// ─────────────────────────────────────────────────────────────────────────────
// Upload Dataset (Bulk Prediction)
// ─────────────────────────────────────────────────────────────────────────────
const dropZone = document.getElementById('drop-zone');
const csvInput = document.getElementById('csv-input');
const fileNameEl = document.getElementById('file-name');
const btnUpload = document.getElementById('btn-upload');
const batchSummary = document.getElementById('batch-summary');
const tableWrap = document.getElementById('table-wrap');
const tableHead = document.getElementById('table-head');
const tableBody = document.getElementById('table-body');
const btnDownload = document.getElementById('btn-download');

let selectedFile = null;
let lastBatchResults = [];

// Drag-and-drop events
dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('over'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('over');
  const file = e.dataTransfer.files[0];
  if (file) handleFileSelect(file);
});

// Click on drop zone opens file picker
dropZone.addEventListener('click', (e) => {
  if (e.target.tagName !== 'LABEL') csvInput.click();
});

csvInput.addEventListener('change', () => {
  if (csvInput.files[0]) handleFileSelect(csvInput.files[0]);
});

function handleFileSelect(file) {
  if (!file.name.toLowerCase().endsWith('.csv')) {
    alert('Please select a CSV file.');
    return;
  }
  selectedFile = file;
  fileNameEl.textContent = `📄 ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
  btnUpload.disabled = false;
}

// Run bulk prediction
btnUpload.addEventListener('click', async () => {
  if (!selectedFile) return;

  setLoading(btnUpload, true);
  batchSummary.classList.add('hidden');
  tableWrap.classList.add('hidden');

  try {
    if (!backendAvailable) { backendError(); setLoading(btnUpload, false); return; }
    const formData = new FormData();
    formData.append('file', selectedFile);

    const res = await fetch('/upload-dataset', { method: 'POST', body: formData });
    const data = await res.json();
    if (data.error) throw new Error(data.error);

    lastBatchResults = data.results;

    // Update stat cards
    document.getElementById('stat-total').textContent = data.total;
    document.getElementById('stat-stay').textContent = data.likely_stay;
    document.getElementById('stat-risk').textContent = data.at_risk;

    batchSummary.classList.remove('hidden');

    // Build table
    buildTable(data.results);
    tableWrap.classList.remove('hidden');

    tableWrap.scrollIntoView({ behavior: 'smooth', block: 'start' });

  } catch (err) {
    alert('Upload failed: ' + err.message);
  } finally {
    setLoading(btnUpload, false);
  }
});

// Build results table
function buildTable(results) {
  if (!results.length) return;

  // Determine which extra columns exist
  const extraCols = ['Employee No.', 'emp_id', 'Age', 'Department', 'Job Role', 'Monthly Income']
    .filter(c => results[0][c] !== undefined);

  // Header
  const allCols = [...extraCols, 'Row', 'Prediction', 'Risk %'];
  tableHead.innerHTML = '<tr>' + allCols.map(c => `<th>${c}</th>`).join('') + '</tr>';

  // Rows
  tableBody.innerHTML = results.map(r => {
    const isRisk = r.prediction === 1;
    const badge = `<span class="badge ${isRisk ? 'risk' : 'safe'}">${r.label}</span>`;
    const pct = Math.round(r.probability * 100);

    const extra = extraCols.map(c => `<td>${r[c] ?? '—'}</td>`).join('');
    return `<tr>${extra}<td>${r.row}</td><td>${badge}</td><td>${pct}%</td></tr>`;
  }).join('');
}

// Download results as CSV
btnDownload.addEventListener('click', async () => {
  if (!lastBatchResults.length) return;
  try {
    if (!backendAvailable) { backendError(); return; }
    const res = await fetch('/download-results', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ results: lastBatchResults }),
    });
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'attrition_predictions.csv';
    a.click();
    URL.revokeObjectURL(url);
  } catch (err) {
    alert('Download failed: ' + err.message);
  }
});

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────
function setLoading(btn, on) {
  btn.disabled = on;
  btn.querySelector('.btn-text').hidden = on;
  btn.querySelector('.btn-loading').hidden = !on;
}

function animateBar(fillEl, pctEl, targetPct) {
  fillEl.style.width = '0%';
  pctEl.textContent = '0%';
  requestAnimationFrame(() => requestAnimationFrame(() => {
    fillEl.style.width = targetPct + '%';
    let cur = 0;
    const step = Math.max(1, Math.ceil(targetPct / 40));
    const timer = setInterval(() => {
      cur = Math.min(cur + step, targetPct);
      pctEl.textContent = cur + '%';
      if (cur >= targetPct) clearInterval(timer);
    }, 25);
  }));
}
