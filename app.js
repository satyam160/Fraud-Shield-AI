/* =============================================================================
   Credit Card Fraud Detection - Interactive Client Controller & Live Simulator
   ============================================================================= */

// Global State
let currentScenario = "coffee";
let currentAmount = 4.75;
let currentHour = 9;
let currentV = {
  "14": 0.0,
  "12": 0.2,
  "4": 0.1,
  "10": -0.1
};

let streamTimer = null;
let isStreamRunning = true;
let activeApiBase = null;
let backendOnline = false;
let loadedModelWeights = null;

const DEFAULT_RENDER_API_URL = "https://fraud-shield-ai.onrender.com";

function resolveCandidateApiBase() {
  if (window.location.protocol === "file:") {
    return null;
  }
  const params = new URLSearchParams(window.location.search);
  const customApi = params.get("api") || window.FRAUD_SHIELD_API_URL;
  if (customApi) {
    return customApi.replace(/\/+$/, "");
  }
  const host = window.location.hostname;
  if (host === "localhost" || host === "127.0.0.1" || host.endsWith(".onrender.com")) {
    return "";
  }
  return DEFAULT_RENDER_API_URL;
}

// Preset Scenarios Library
const PRESETS = {
  coffee: {
    name: "Local Coffee Shop Purchase",
    amount: 4.75,
    hour: 9,
    v: { "14": 0.0, "12": 0.2, "4": 0.1, "10": -0.1 }
  },
  grocery: {
    name: "Supermarket Weekly Groceries",
    amount: 142.50,
    hour: 18,
    v: { "14": 0.2, "12": -0.1, "4": -0.1, "10": 0.2 }
  },
  midnight_burst: {
    name: "Midnight Electronics Mega-Purchase",
    amount: 2850.00,
    hour: 3,
    v: { "14": -7.1, "12": -5.2, "4": 4.8, "10": -4.2 }
  },
  card_testing: {
    name: "Stolen Card Bot Testing (Micro-Charge)",
    amount: 1.20,
    hour: 2,
    v: { "14": -6.0, "12": -4.4, "4": 3.9, "10": -3.1 }
  },
  travel_luxury: {
    name: "Authorized Luxury Hotel Booking",
    amount: 1250.00,
    hour: 14,
    v: { "14": -0.4, "12": 0.1, "4": 0.6, "10": -0.3 }
  }
};

// -----------------------------------------------------------------------------
// Initialize App
// -----------------------------------------------------------------------------
document.addEventListener("DOMContentLoaded", () => {
  initTabs();
  loadScenario("coffee");
  startLiveStream();
  initInferenceBackends();
});

// -----------------------------------------------------------------------------
// Tab Switching
// -----------------------------------------------------------------------------
function initTabs() {
  const tabBtns = document.querySelectorAll(".tab-btn");
  tabBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      tabBtns.forEach(b => b.classList.remove("active"));
      btn.classList.add("active");

      const tabId = btn.getAttribute("data-tab");
      document.querySelectorAll(".tab-content").forEach(c => c.classList.remove("active"));
      const target = document.getElementById(`tab-${tabId}`);
      if (target) target.classList.add("active");
    });
  });
}

// -----------------------------------------------------------------------------
// Preset Loader
// -----------------------------------------------------------------------------
function loadScenario(presetKey) {
  const p = PRESETS[presetKey];
  if (!p) return;

  currentScenario = presetKey;
  currentAmount = p.amount;
  currentHour = p.hour;
  currentV = { ...p.v };

  // Update UI Pills
  document.querySelectorAll(".preset-pill").forEach(pill => {
    pill.classList.remove("active");
  });
  const activeBtn = Array.from(document.querySelectorAll(".preset-pill")).find(el => 
    el.getAttribute("onclick") && el.getAttribute("onclick").includes(`'${presetKey}'`)
  );
  if (activeBtn) activeBtn.classList.add("active");

  // Sync Input Elements
  document.getElementById("amountRange").value = Math.min(p.amount, 4000);
  document.getElementById("amountDisplay").textContent = `$${p.amount.toLocaleString("en-US", {minimumFractionDigits: 2})}`;

  document.getElementById("timeRange").value = p.hour;
  updateTimeDisplay(p.hour);

  document.getElementById("v14Range").value = p.v["14"];
  document.getElementById("v14Display").textContent = p.v["14"].toFixed(2);

  document.getElementById("v12Range").value = p.v["12"];
  document.getElementById("v12Display").textContent = p.v["12"].toFixed(2);

  document.getElementById("v4Range").value = p.v["4"];
  document.getElementById("v4Display").textContent = (p.v["4"] >= 0 ? "+" : "") + p.v["4"].toFixed(2);

  document.getElementById("v10Range").value = p.v["10"];
  document.getElementById("v10Display").textContent = p.v["10"].toFixed(2);

  triggerPrediction();
}

// -----------------------------------------------------------------------------
// Input Handlers
// -----------------------------------------------------------------------------
function onAmountChanged(val) {
  currentAmount = parseFloat(val);
  document.getElementById("amountDisplay").textContent = `$${currentAmount.toLocaleString("en-US", {minimumFractionDigits: 2})}`;
  triggerPrediction();
}

function onTimeChanged(val) {
  currentHour = parseInt(val, 10);
  updateTimeDisplay(currentHour);
  triggerPrediction();
}

function updateTimeDisplay(hour) {
  const period = hour >= 12 ? "PM" : "AM";
  const displayHour = hour % 12 === 0 ? 12 : hour % 12;
  const isNight = hour >= 1 && hour <= 5;
  const note = isNight ? "(Off-Peak / High Risk)" : "(Standard Hours)";
  document.getElementById("timeDisplay").textContent = `${String(displayHour).padStart(2, '0')}:00 ${period} ${note}`;
}

function onVChanged(vIdx, val) {
  currentV[vIdx] = parseFloat(val);
  const displayEl = document.getElementById(`v${vIdx}Display`);
  if (displayEl) {
    displayEl.textContent = (currentV[vIdx] >= 0 ? "+" : "") + currentV[vIdx].toFixed(2);
  }
  triggerPrediction();
}

// -----------------------------------------------------------------------------
// Prediction Engine (Backend API with Trained-Weights & Client Fallback)
// -----------------------------------------------------------------------------
function triggerPrediction() {
  const timeSec = currentHour * 3600;
  
  // Construct 28 PCA features vector
  const vFeatures = new Array(28).fill(0.0);
  vFeatures[13] = currentV["14"];
  vFeatures[11] = currentV["12"];
  vFeatures[3]  = currentV["4"];
  vFeatures[9]  = currentV["10"];

  const payload = {
    amount: currentAmount,
    time_sec: timeSec,
    v_features: vFeatures,
    scenario: PRESETS[currentScenario] ? PRESETS[currentScenario].name : "Interactive Custom"
  };

  if (backendOnline && activeApiBase !== null) {
    fetch(`${activeApiBase}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    })
    .then(res => {
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return res.json();
    })
    .then(data => {
      updateUIWithResult(data);
    })
    .catch(() => {
      backendOnline = false;
      updateUIWithResult(runLocalInference(currentAmount, currentHour, currentV));
    });
    return;
  }

  updateUIWithResult(runLocalInference(currentAmount, currentHour, currentV));
}

function formatAnalysisResult(prob, amount, hour, v) {
  const riskPct = Math.round(prob * 10000) / 100;

  let risk_tier, action, badge_color;
  if (prob >= 0.70) {
    risk_tier = "CRITICAL FRAUD ALERT";
    action = "TRANSACTION BLOCKED";
    badge_color = "red";
  } else if (prob >= 0.35) {
    risk_tier = "HIGH RISK";
    action = "TWO-FACTOR / MANUAL REVIEW";
    badge_color = "amber";
  } else if (prob >= 0.15) {
    risk_tier = "ELEVATED RISK";
    action = "ALLOW WITH MONITORING";
    badge_color = "yellow";
  } else {
    risk_tier = "NORMAL / LOW RISK";
    action = "TRANSACTION APPROVED";
    badge_color = "green";
  }

  const riskFactors = [];
  if (hour >= 1 && hour <= 5) riskFactors.push(`Unusual Off-Peak Time: Transaction occurred at ${String(hour).padStart(2,'0')}:00 AM`);
  if (amount > 1500) riskFactors.push(`High Amount Velocity: $${amount.toLocaleString()} is significantly above median spend ($32.5)`);
  else if (amount <= 2.0) riskFactors.push(`Potential Card Testing: Micro-transaction amount ($${amount.toFixed(2)})`);
  if (v["14"] < -2.5) riskFactors.push(`V14 Anomaly Detected (${v["14"].toFixed(2)}): Strong historical fraud indicator`);
  if (v["12"] < -2.5) riskFactors.push(`V12 Anomaly Detected (${v["12"].toFixed(2)}): High correlation with compromised credentials`);
  if (v["10"] < -2.0) riskFactors.push(`V10 Anomaly Detected (${v["10"].toFixed(2)}): Unusual terminal / location pattern`);
  if (v["4"] > 2.5) riskFactors.push(`V4 Positive Deviation (+${v["4"].toFixed(2)}): Rapid multi-merchant authorization attempt`);
  if (riskFactors.length === 0) riskFactors.push("All behavioral, temporal, and PCA telemetry within standard expected variance.");

  return {
    amount: amount,
    time_hour: `${String(hour).padStart(2, '0')}:00`,
    risk_score_pct: riskPct,
    risk_tier: risk_tier,
    action: action,
    badge_color: badge_color,
    risk_factors: riskFactors,
    features_summary: {
      "V14": v["14"],
      "V12": v["12"],
      "V10": v["10"],
      "V4": v["4"]
    }
  };
}

function runTrainedMLPInference(amount, hour, v) {
  const timeSec = hour * 3600.0;
  const scaledTime = (timeSec - 43200.0) / 28800.0;
  const scaledAmount = (amount - 32.50) / 75.00;

  const input = new Array(30).fill(0.0);
  input[0] = scaledTime;
  input[14] = v["14"]; // V14 (index 1 + 13)
  input[12] = v["12"]; // V12 (index 1 + 11)
  input[4]  = v["4"];  // V4  (index 1 + 3)
  input[10] = v["10"]; // V10 (index 1 + 9)
  input[29] = scaledAmount;

  let current = input;
  const weights = loadedModelWeights.weights;
  const biases = loadedModelWeights.biases;
  const useLeaky = loadedModelWeights.activation === "leaky_relu";

  for (let l = 0; l < weights.length; l++) {
    const W = weights[l];
    const b = biases[l][0];
    const outDim = b.length;
    const isOutput = l === weights.length - 1;
    const next = new Array(outDim);

    for (let j = 0; j < outDim; j++) {
      let z = b[j];
      for (let i = 0; i < current.length; i++) {
        z += current[i] * W[i][j];
      }
      if (isOutput) {
        const clipped = Math.max(-60.0, Math.min(60.0, z));
        next[j] = 1.0 / (1.0 + Math.exp(-clipped));
      } else {
        next[j] = useLeaky ? (z > 0 ? z : 0.01 * z) : Math.max(0.0, z);
      }
    }
    current = next;
  }

  return formatAnalysisResult(current[0], amount, hour, v);
}

// High-fidelity client-side neural surrogate model (used when weights JSON unavailable e.g. file://)
function runClientNeuralFallback(amount, hour, v) {
  let z = -4.5;
  z += (v["14"] * -0.95);
  z += (v["12"] * -0.75);
  z += (v["4"] * 0.85);
  z += (v["10"] * -0.65);

  if (hour >= 1 && hour <= 5) z += 1.2;
  if (amount > 1500) z += 1.8;
  if (amount < 2.0 && (hour >= 1 && hour <= 5)) z += 2.0;

  const prob = 1.0 / (1.0 + Math.exp(-Math.max(-15, Math.min(15, z))));
  return formatAnalysisResult(prob, amount, hour, v);
}

function runLocalInference(amount, hour, v) {
  if (loadedModelWeights && loadedModelWeights.weights) {
    return runTrainedMLPInference(amount, hour, v);
  }
  return runClientNeuralFallback(amount, hour, v);
}

// -----------------------------------------------------------------------------
// Update UI Components
// -----------------------------------------------------------------------------
function updateUIWithResult(data) {
  const riskPct = data.risk_score_pct;
  
  // 1. Text & Risk Percentage
  const pctTextEl = document.getElementById("riskScoreText");
  if (pctTextEl) pctTextEl.textContent = `${riskPct.toFixed(2)}%`;

  // 2. SVG Gauge Path: Arc length is 251.2
  const maxDash = 251.2;
  const offset = maxDash - (maxDash * (riskPct / 100.0));
  const gaugeFill = document.getElementById("gaugePath");

  let gaugeColor = "#10b981"; // green
  if (riskPct >= 70) {
    gaugeColor = "#ef4444"; // red
  } else if (riskPct >= 35) {
    gaugeColor = "#f59e0b"; // amber
  } else if (riskPct >= 15) {
    gaugeColor = "#06b6d4"; // info/yellow
  }

  if (gaugeFill) {
    gaugeFill.style.strokeDashoffset = offset;
    gaugeFill.style.stroke = gaugeColor;
  }

  // 3. Decision Banner
  const banner = document.getElementById("decisionBanner");
  const actionText = document.getElementById("actionText");
  const tierText = document.getElementById("tierText");
  const badge = document.getElementById("decisionBadge");

  if (banner) {
    banner.className = "decision-banner";
    if (riskPct >= 70) {
      banner.classList.add("blocked");
      badge.className = "badge badge-danger";
      badge.textContent = "BLOCKED";
    } else if (riskPct >= 35) {
      banner.classList.add("review");
      badge.className = "badge badge-info";
      badge.textContent = "REVIEW";
    } else {
      banner.classList.add("approved");
      badge.className = "badge badge-success";
      badge.textContent = "APPROVE";
    }
  }

  if (actionText) actionText.textContent = data.action;
  if (tierText) tierText.textContent = `Risk Tier: ${data.risk_tier}`;

  // 4. Explainable AI (XAI) List
  const listEl = document.getElementById("riskFactorsList");
  if (listEl) {
    listEl.innerHTML = "";
    data.risk_factors.forEach(rf => {
      const li = document.createElement("li");
      li.textContent = rf;
      listEl.appendChild(li);
    });
  }

  // 5. Feature Strip
  const stripAmount = document.getElementById("stripAmount");
  const stripTime = document.getElementById("stripTime");
  const stripV14 = document.getElementById("stripV14");
  const stripV12 = document.getElementById("stripV12");
  const stripV4 = document.getElementById("stripV4");

  if (stripAmount) stripAmount.textContent = `$${data.amount.toLocaleString("en-US", {minimumFractionDigits: 2})}`;
  if (stripTime) stripTime.textContent = data.time_hour;
  if (stripV14) stripV14.textContent = (data.features_summary.V14 >= 0 ? "+" : "") + Number(data.features_summary.V14).toFixed(2);
  if (stripV12) stripV12.textContent = (data.features_summary.V12 >= 0 ? "+" : "") + Number(data.features_summary.V12).toFixed(2);
  if (stripV4) stripV4.textContent = (data.features_summary.V4 >= 0 ? "+" : "") + Number(data.features_summary.V4).toFixed(2);
}

// -----------------------------------------------------------------------------
// Live Transaction Feed Simulation
// -----------------------------------------------------------------------------
function startLiveStream() {
  injectSingleStreamRow();
  streamTimer = setInterval(injectSingleStreamRow, 2800);
}

function toggleStream() {
  const btn = document.getElementById("streamToggleBtn");
  if (isStreamRunning) {
    clearInterval(streamTimer);
    isStreamRunning = false;
    btn.textContent = "Resume Stream";
    btn.classList.remove("btn-secondary");
    btn.classList.add("btn-primary");
  } else {
    streamTimer = setInterval(injectSingleStreamRow, 2800);
    isStreamRunning = true;
    btn.textContent = "Pause Stream";
    btn.classList.remove("btn-primary");
    btn.classList.add("btn-secondary");
  }
}

function fetchStreamBatch() {
  for (let i = 0; i < 5; i++) {
    setTimeout(injectSingleStreamRow, i * 200);
  }
}

function injectSingleStreamRow() {
  const tbody = document.getElementById("streamTableBody");
  if (!tbody) return;

  // 12% probability of generating a fraud attempt in live feed
  const isFraud = Math.random() < 0.14;
  let amount, hour, v14, v12, v4, v10, riskFlag;

  if (isFraud) {
    const fraudType = Math.random();
    if (fraudType < 0.5) {
      amount = (Math.random() * 2200 + 400).toFixed(2); // large burst
      hour = Math.floor(Math.random() * 4) + 1; // 1am to 4am
      riskFlag = "Off-Peak Midnight Burst";
    } else {
      amount = (Math.random() * 4 + 0.99).toFixed(2); // micro test
      hour = 2;
      riskFlag = "Card Testing Micro-Probe";
    }
    v14 = -(Math.random() * 3 + 4.5);
    v12 = -(Math.random() * 2.5 + 3.0);
    v4 = (Math.random() * 3 + 3.0);
    v10 = -(Math.random() * 2 + 2.5);
  } else {
    amount = (Math.random() * 85 + 3.5).toFixed(2);
    hour = Math.floor(Math.random() * 14) + 8; // 8am to 10pm
    riskFlag = "Normal Merchant Charge";
    v14 = (Math.random() * 0.8 - 0.4);
    v12 = (Math.random() * 0.8 - 0.4);
    v4 = (Math.random() * 0.8 - 0.4);
    v10 = (Math.random() * 0.8 - 0.4);
  }

  const analysis = runLocalInference(parseFloat(amount), hour, {
    "14": v14, "12": v12, "4": v4, "10": v10
  });

  const now = new Date();
  const timeStr = `${String(now.getHours()).padStart(2,'0')}:${String(now.getMinutes()).padStart(2,'0')}:${String(now.getSeconds()).padStart(2,'0')}`;

  const tr = document.createElement("tr");
  if (analysis.risk_score_pct >= 70) {
    tr.style.backgroundColor = "rgba(239, 68, 68, 0.12)";
  }

  tr.innerHTML = `
    <td style="font-family:'JetBrains Mono', monospace; font-size:0.8rem; color:#94a3b8;">${timeStr}</td>
    <td style="font-weight:700;">$${parseFloat(amount).toLocaleString('en-US', {minimumFractionDigits: 2})}</td>
    <td>
      <span class="badge ${analysis.risk_score_pct >= 70 ? 'badge-danger' : (analysis.risk_score_pct >= 35 ? 'badge-info' : 'badge-success')}">
        ${analysis.risk_score_pct.toFixed(2)}%
      </span>
    </td>
    <td>
      <span style="font-weight:700; color:${analysis.risk_score_pct >= 70 ? '#f87171' : '#34d399'}">
        ${analysis.action}
      </span>
    </td>
    <td style="font-size:0.8rem; color:#cbd5e1;">${riskFlag}</td>
  `;

  tbody.insertBefore(tr, tbody.firstChild);

  // Keep table at 20 rows max
  while (tbody.children.length > 20) {
    tbody.removeChild(tbody.lastChild);
  }
}

// -----------------------------------------------------------------------------
// Accordion
// -----------------------------------------------------------------------------
function toggleAccordion(button) {
  const item = button.closest(".accordion-item");
  if (!item) return;
  item.classList.toggle("open");
}

// -----------------------------------------------------------------------------
// Initialize Remote API & Static Model Weights
// -----------------------------------------------------------------------------
async function initInferenceBackends() {
  const statusEl = document.getElementById("serverStatusText");
  activeApiBase = resolveCandidateApiBase();

  // Load real trained weights JSON on HTTP/HTTPS origins for exact client inference
  if (window.location.protocol !== "file:") {
    try {
      const wRes = await fetch("fraud_mlp_weights.json");
      if (wRes.ok) {
        loadedModelWeights = await wRes.json();
        triggerPrediction();
      }
    } catch (_) {
      // Ignore; fallback remains active
    }
  }

  if (activeApiBase === null) {
    if (statusEl) statusEl.textContent = "Neural Engine: Active (Offline Surrogate)";
    return;
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 3500);
  try {
    const res = await fetch(`${activeApiBase}/api/status`, { signal: controller.signal });
    if (res.ok) {
      const data = await res.json();
      if (data && data.status === "online") {
        backendOnline = true;
        if (statusEl) {
          statusEl.textContent = activeApiBase === ""
            ? "Neural Engine: Active (Python HTTP Server)"
            : "Neural Engine: Active (Render Python API)";
        }
        triggerPrediction();
        return;
      }
    }
  } catch (_) {
    // Backend unavailable or cold-starting; client inference stays active
  } finally {
    clearTimeout(timer);
  }

  if (statusEl) {
    statusEl.textContent = loadedModelWeights
      ? "Neural Engine: Active (Trained MLP Weights)"
      : "Neural Engine: Active (Client High-Speed Fallback)";
  }
}
