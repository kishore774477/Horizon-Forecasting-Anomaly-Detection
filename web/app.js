const API = "";

document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
  });
});

function metric(label, value, cls) {
  return `<div class="metric ${cls || ""}"><div class="v">${value}</div><div class="k">${label}</div></div>`;
}

function linePath(values, x, y) {
  return values.map((v, i) => `${i === 0 ? "M" : "L"}${x(i)},${y(v)}`).join(" ");
}

// ---------- Decomposition ----------
async function loadDecomposition() {
  const res = await fetch(`${API}/api/decomposition/demo`);
  const data = await res.json();
  document.getElementById("decomp-metrics").innerHTML =
    metric("Max trend-recovery error (noiseless)", data.max_trend_recovery_error_noiseless.toExponential(2), "good");
  drawDecompChart(data);
}

function drawDecompChart(data) {
  const svg = document.getElementById("decomp-chart");
  const W = 760, H = 320, pad = 40;
  const n = data.series.length;
  const allVals = data.series.concat(data.trend.filter(v => v !== null));
  const minV = Math.min(...allVals), maxV = Math.max(...allVals);
  const x = i => pad + (i / (n - 1)) * (W - 2 * pad);
  const y = v => H - pad - ((v - minV) / (maxV - minV)) * (H - 2 * pad);
  const trendVals = data.trend.map(v => v === null ? data.series[0] : v);
  const seasonalOffset = minV - 15;
  const seasonalVals = data.seasonal.map(v => v + seasonalOffset + (maxV - minV) / 2);
  svg.innerHTML = `
    <path d="${linePath(data.series, x, y)}" fill="none" stroke="#8a96a3" stroke-width="1.5"></path>
    <path d="${linePath(trendVals, x, y)}" fill="none" stroke="#5fd0a0" stroke-width="2"></path>
    <path d="${linePath(seasonalVals, x, y)}" fill="none" stroke="#e8a33d" stroke-width="1.5"></path>
  `;
}

// ---------- Forecaster comparison ----------
async function loadForecasters() {
  const res = await fetch(`${API}/api/forecasters/demo`);
  const data = await res.json();
  const table = document.getElementById("forecast-table");
  const rows = Object.entries(data.results).sort((a, b) => a[1].mae - b[1].mae);
  table.innerHTML = "<tr><th>Forecaster</th><th>MAE</th><th>RMSE</th></tr>" +
    rows.map(([name, m]) => `<tr><td>${name}</td><td>${m.mae.toFixed(3)}</td><td>${m.rmse.toFixed(3)}</td></tr>`).join("");

  const arRes = await fetch(`${API}/api/ar-recovery/demo`);
  const ar = await arRes.json();
  document.getElementById("ar-metrics").innerHTML =
    metric("True phi", ar.true_phi.toFixed(3), "") +
    metric("Recovered phi", ar.recovered_phi.toFixed(4), "good") +
    metric("Recovered intercept", ar.recovered_intercept.toFixed(4), "");
}

// ---------- Leakage demo ----------
async function loadLeakage() {
  const res = await fetch(`${API}/api/leakage/demo`);
  const data = await res.json();
  const table = document.getElementById("leakage-table");
  table.innerHTML = "<tr><th>AR order (p)</th><th>In-sample (leaked) MAE</th><th>Honest walk-forward MAE</th><th>Gap</th></tr>" +
    data.sweep.map(r => {
      const gapPct = (100 * (r.honest_mae - r.in_sample_mae) / r.honest_mae).toFixed(1);
      return `<tr><td>${r.p}</td><td>${r.in_sample_mae.toFixed(3)}</td><td>${r.honest_mae.toFixed(3)}</td><td>${gapPct}%</td></tr>`;
    }).join("");
  drawLeakageChart(data.sweep);
}

function drawLeakageChart(sweep) {
  const svg = document.getElementById("leakage-chart");
  const W = 760, H = 280, pad = 50;
  const maxMae = Math.max(...sweep.map(r => r.honest_mae)) * 1.15;
  const x = i => pad + (i / (sweep.length - 1)) * (W - 2 * pad);
  const y = v => H - pad - (v / maxMae) * (H - 2 * pad);
  const inPath = linePath(sweep.map(r => r.in_sample_mae), x, y);
  const honestPath = linePath(sweep.map(r => r.honest_mae), x, y);
  svg.innerHTML = `
    <path d="${honestPath}" fill="none" stroke="#e8613d" stroke-width="2"></path>
    <path d="${inPath}" fill="none" stroke="#5fd0a0" stroke-width="2"></path>
    ${sweep.map((r, i) => `<circle cx="${x(i)}" cy="${y(r.honest_mae)}" r="3" fill="#e8613d"></circle>
      <circle cx="${x(i)}" cy="${y(r.in_sample_mae)}" r="3" fill="#5fd0a0"></circle>
      <text x="${x(i)}" y="${H - 15}" fill="#8a96a3" font-size="11" text-anchor="middle">p=${r.p}</text>`).join("")}
    <text x="${pad}" y="20" fill="#8a96a3" font-size="12">red = honest walk-forward MAE, green = in-sample (leaked) MAE</text>
  `;
}

// ---------- Anomaly detection ----------
async function loadAnomaly() {
  const res = await fetch(`${API}/api/anomaly/demo`);
  const data = await res.json();
  document.getElementById("anomaly-metrics").innerHTML =
    metric("True regime-change index", data.regime_change_at, "") +
    metric("CUSUM first alarm index", data.cusum_first_alarm_index, "good") +
    metric("Z-score flagged points", data.zscore_flagged_indices.length, "mid");
  drawAnomalyChart(data);
}

function drawAnomalyChart(data) {
  const svg = document.getElementById("anomaly-chart");
  const W = 760, H = 320, pad = 40;
  const n = data.residuals.length;
  const minV = Math.min(...data.residuals), maxV = Math.max(...data.residuals);
  const x = i => pad + (i / (n - 1)) * (W - 2 * pad);
  const y = v => H - pad - ((v - minV) / (maxV - minV)) * (H - 2 * pad);
  const zFlagSet = new Set(data.zscore_flagged_indices);
  const cusumIdx = data.cusum_first_alarm_index;
  const dots = data.indices.map((idx, i) => {
    let color = "#8a96a3", r = 2.5;
    if (zFlagSet.has(idx)) { color = "#e8613d"; r = 4; }
    if (idx === cusumIdx) { color = "#5fd0a0"; r = 5; }
    return `<circle cx="${x(i)}" cy="${y(data.residuals[i])}" r="${r}" fill="${color}"></circle>`;
  }).join("");
  svg.innerHTML = `
    <path d="${linePath(data.residuals, x, y)}" fill="none" stroke="#2d3846" stroke-width="1"></path>
    ${dots}
    <line x1="${pad}" y1="${y(0)}" x2="${W - pad}" y2="${y(0)}" stroke="#2d3846" stroke-dasharray="3,3"></line>
  `;
}

// ---------- init ----------
loadDecomposition();
loadForecasters();
loadLeakage();
loadAnomaly();
