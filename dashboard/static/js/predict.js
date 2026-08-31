// GasSense — Prediction page logic (CSV upload + manual input).
// All actual inference happens server-side via /predict-upload and
// /predict-manual, which call straight into src/predict.py. This file only
// shapes form data and renders whatever JSON the backend returns.

document.addEventListener("DOMContentLoaded", () => {
  setupTabs();
  setupUpload();
  setupManualForm();
});

// ---------------------------------------------------------------- Tabs ----

function setupTabs() {
  const tabs = document.querySelectorAll(".pill-tab");
  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      tabs.forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      document.getElementById("tab-" + tab.dataset.tab).classList.add("active");
    });
  });
}

// --------------------------------------------------------- CSV Upload ----

let selectedFile = null;

function setupUpload() {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("csvFileInput");
  const runBtn = document.getElementById("runUploadBtn");
  if (!dropzone) return;

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length) handleFileSelect(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener("change", (e) => {
    if (e.target.files.length) handleFileSelect(e.target.files[0]);
  });
  runBtn.addEventListener("click", runUploadPrediction);
}

function handleFileSelect(file) {
  selectedFile = file;
  document.getElementById("fileNameDisplay").textContent = "Selected: " + file.name;
  document.getElementById("runUploadBtn").disabled = false;
  document.getElementById("uploadSummaryCard").style.display = "none";
  document.getElementById("uploadError").style.display = "none";
  document.getElementById("uploadResults").innerHTML = "";
}

async function runUploadPrediction() {
  if (!selectedFile) return;
  const uploadError = document.getElementById("uploadError");
  const uploadLoading = document.getElementById("uploadLoading");
  const uploadResults = document.getElementById("uploadResults");
  const runBtn = document.getElementById("runUploadBtn");

  uploadError.style.display = "none";
  uploadResults.innerHTML = "";
  uploadLoading.style.display = "block";
  runBtn.disabled = true;

  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const res = await fetch("/predict-upload", { method: "POST", body: formData });
    const data = await res.json();
    uploadLoading.style.display = "none";
    runBtn.disabled = false;

    if (!data.ok) {
      showError(uploadError, data.message);
      return;
    }

    renderUploadSummary(data.summary);
    renderCsvResults(data, uploadResults);
  } catch (err) {
    uploadLoading.style.display = "none";
    runBtn.disabled = false;
    showError(uploadError, "Something went wrong while contacting the server: " + err.message);
  }
}

function renderUploadSummary(summary) {
  const card = document.getElementById("uploadSummaryCard");
  card.style.display = "block";
  document.getElementById("sumRows").textContent = summary.n_rows ?? "—";
  document.getElementById("sumFeatures").textContent = summary.n_features_detected ?? "—";
  document.getElementById("sumMissing").textContent = summary.n_missing_values ?? 0;
  document.getElementById("sumInf").textContent = summary.n_infinite_values ?? 0;
}

function renderCsvResults(data, container) {
  const rows = data.results;
  const single = rows.length === 1;

  let html = "";

  if (single) {
    html += singleResultHeroHTML(rows[0]);
  }

  if (data.evaluation) {
    html += `
      <div class="card">
        <div class="card-header">
          <div><div class="card-title">Evaluation (using labels found in your file)</div>
          <div class="card-subtitle">Labels were only used to score results after prediction — never during prediction itself</div></div>
        </div>
        <div class="grid grid-3">
          <div class="metric-card"><div class="metric-label">Samples</div><div class="metric-value">${data.evaluation.n_samples}</div></div>
          <div class="metric-card"><div class="metric-label">Correct</div><div class="metric-value">${data.evaluation.n_correct}</div></div>
          <div class="metric-card"><div class="metric-label">Accuracy</div><div class="metric-value">${pct(data.evaluation.accuracy)}</div></div>
        </div>
      </div>`;
  }

  html += `
    <div class="card">
      <div class="card-header">
        <div><div class="card-title">Prediction Results</div><div class="card-subtitle">${rows.length} row${rows.length > 1 ? "s" : ""} predicted</div></div>
        <a class="btn btn-secondary btn-sm" href="/download-results/${data.result_id}">Download Results</a>
      </div>
      <div class="table-wrap">
        <table class="data-table">
          <thead><tr>
            <th>#</th>
            ${rows[0].batch !== undefined ? "<th>Batch</th>" : ""}
            <th>Predicted Gas</th>
            <th class="numeric">Confidence</th>
            <th>Level</th>
            ${rows[0].true_gas !== undefined ? "<th>True Gas</th><th>Match</th>" : ""}
          </tr></thead>
          <tbody>
            ${rows.map((r, i) => `
              <tr>
                <td>${r.sample_id ?? i + 1}</td>
                ${r.batch !== undefined ? `<td>${r.batch}</td>` : ""}
                <td><span class="badge badge-brand">${r.predicted_gas}</span></td>
                <td class="numeric">${pct(r.confidence)}</td>
                <td>${confidenceBadge(r.confidence_level)}</td>
                ${r.true_gas !== undefined ? `<td>${r.true_gas}</td><td>${r.correct ? '<span class="badge badge-success">Correct</span>' : '<span class="badge badge-danger">Incorrect</span>'}</td>` : ""}
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    </div>`;

  if (single) {
    html += probabilityChartCardHTML(rows[0]);
  }

  container.innerHTML = html;

  if (single) {
    renderProbabilityChart("probChartUpload", rows[0]);
  }
}

// -------------------------------------------------------- Manual Input ----

const N_FEATURES = 128;
const GROUP_SIZE = 32;

function setupManualForm() {
  const container = document.getElementById("manualGroups");
  if (!container) return;

  let html = "";
  for (let start = 1; start <= N_FEATURES; start += GROUP_SIZE) {
    const end = Math.min(start + GROUP_SIZE - 1, N_FEATURES);
    html += `<div class="section-title" style="font-size:13.5px; margin: 22px 0 10px;">Sensor ${start}–${end}</div><div class="sensor-grid">`;
    for (let i = start; i <= end; i++) {
      html += `
        <div class="form-group">
          <label class="sensor-input-label">feature_${i}</label>
          <input type="number" step="any" class="form-input sensor-input" id="feat_${i}" placeholder="0.0">
        </div>`;
    }
    html += `</div>`;
  }
  container.innerHTML = html;

  document.getElementById("runManualBtn").addEventListener("click", runManualPrediction);
  const loadExampleBtn = document.getElementById("loadExampleBtn");
  if (loadExampleBtn) loadExampleBtn.addEventListener("click", loadExampleValues);
}

async function loadExampleValues() {
  try {
    const res = await fetch("/api/example-row");
    const data = await res.json();
    if (!data.ok) return;
    for (let i = 1; i <= N_FEATURES; i++) {
      const el = document.getElementById("feat_" + i);
      if (el && data.features["feature_" + i] !== undefined) {
        el.value = data.features["feature_" + i];
      }
    }
  } catch (err) {
    // silently ignore — this is a convenience feature only
  }
}

async function runManualPrediction() {
  const manualError = document.getElementById("manualError");
  const manualLoading = document.getElementById("manualLoading");
  const manualResults = document.getElementById("manualResults");
  const runBtn = document.getElementById("runManualBtn");

  manualError.style.display = "none";
  manualResults.innerHTML = "";

  const features = {};
  let filledCount = 0;
  for (let i = 1; i <= N_FEATURES; i++) {
    const el = document.getElementById("feat_" + i);
    const val = el.value.trim();
    if (val !== "") {
      features["feature_" + i] = parseFloat(val);
      filledCount++;
    }
  }

  if (filledCount < N_FEATURES) {
    showError(manualError, `Please fill in all 128 sensor values. ${N_FEATURES - filledCount} value(s) are still empty.`);
    return;
  }

  manualLoading.style.display = "block";
  runBtn.disabled = true;

  try {
    const res = await fetch("/predict-manual", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ features }),
    });
    const data = await res.json();
    manualLoading.style.display = "none";
    runBtn.disabled = false;

    if (!data.ok) {
      showError(manualError, data.message);
      return;
    }

    let html = singleResultHeroHTML(data.result);
    html += probabilityChartCardHTML(data.result);
    manualResults.innerHTML = html;
    renderProbabilityChart("probChartUpload", data.result);
  } catch (err) {
    manualLoading.style.display = "none";
    runBtn.disabled = false;
    showError(manualError, "Something went wrong while contacting the server: " + err.message);
  }
}

// ------------------------------------------------------ Shared Widgets ----

function singleResultHeroHTML(r) {
  const initials = r.predicted_gas.slice(0, 2).toUpperCase();
  return `
    <div class="result-hero" style="margin-bottom:20px;">
      <div class="gas-icon">${initials}</div>
      <div>
        <div class="text-muted" style="font-size:11.5px; font-weight:700; text-transform:uppercase; letter-spacing:0.04em;">Predicted Gas</div>
        <div class="gas-name">${r.predicted_gas}</div>
        <div class="gas-confidence">Confidence: <strong>${pct(r.confidence)}</strong> · ${confidenceBadge(r.confidence_level)}
          ${r.alternative_gas ? ` · Runner-up: ${r.alternative_gas} (${pct(r.alternative_confidence)})` : ""}
        </div>
      </div>
    </div>`;
}

function probabilityChartCardHTML(r) {
  const hasProbs = Object.keys(r).some((k) => k.startsWith("probability_"));
  if (!hasProbs) return "";
  return `
    <div class="card">
      <div class="card-title">Probability Distribution</div>
      <div class="chart-box h-220" style="margin-top:14px;"><canvas id="probChartUpload"></canvas></div>
    </div>`;
}

function renderProbabilityChart(canvasId, r) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const probKeys = Object.keys(r).filter((k) => k.startsWith("probability_"));
  const labels = probKeys.map((k) => k.replace("probability_", ""));
  const labelsTitled = labels.map((l) => l.charAt(0).toUpperCase() + l.slice(1));
  const values = probKeys.map((k) => (r[k] * 100).toFixed(2));
  const colors = labelsTitled.map((l) => gasColor(l));

  new Chart(canvas, {
    type: "bar",
    data: {
      labels: labelsTitled,
      datasets: [{ label: "Probability", data: values, backgroundColor: colors, borderRadius: 6 }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { beginAtZero: true, max: 100, ticks: { callback: (v) => v + "%" } } },
    },
  });
}

function confidenceBadge(level) {
  const cls = level === "High" ? "badge-success" : level === "Medium" ? "badge-warning" : "badge-danger";
  return `<span class="badge ${cls}"><span class="badge-dot"></span>${level}</span>`;
}

function showError(el, message) {
  el.style.display = "block";
  el.innerHTML = `
    <div class="error-state">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M12 8v4M12 16h.01"/></svg>
      <div class="title">Something's not right</div>
      <div>${message}</div>
    </div>`;
}
