/* =========================================================================
   Deep Learning Visual Lab — Client-Side Educational Simulator
   Labs: 1) Neural Network Backprop | 2) Transformer Attention | 3) CNN
   ========================================================================= */

document.addEventListener("DOMContentLoaded", () => {
  initShell();
  initNeuralNetworkLab();
  initTransformerLab();
  initCnnLab();
});

let stopAllTimers = () => {};

/* ======================== SHELL & NAVIGATION ======================== */
function initShell() {
  const html = document.documentElement;
  const themeBtn = document.getElementById("theme-toggle");
  const guideBtn = document.getElementById("guide-toggle");
  const guideDrawer = document.getElementById("guide-drawer");
  const guideClose = document.getElementById("guide-close");
  const tabBtns = document.querySelectorAll(".tab-btn");
  const panels = document.querySelectorAll(".tab-panel");

  themeBtn.addEventListener("click", () => {
    const next = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
    html.setAttribute("data-theme", next);
    themeBtn.textContent = next === "dark" ? "Light Mode" : "Dark Mode";
    window.dispatchEvent(new Event("themechange"));
  });

  guideBtn.addEventListener("click", () => guideDrawer.classList.toggle("hidden"));
  guideClose.addEventListener("click", () => guideDrawer.classList.add("hidden"));

  function activateTab(tabName) {
    stopAllTimers();
    tabBtns.forEach((btn) => {
      const isActive = btn.dataset.tab === tabName;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-selected", String(isActive));
    });
    panels.forEach((panel) => {
      panel.classList.toggle("active", panel.id === `panel-${tabName}`);
    });
    history.replaceState(null, "", `#${tabName}`);
    if (tabName === "transformer") {
      requestAnimationFrame(() => window.dispatchEvent(new Event("resize")));
    }
  }

  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
  });

  const initialHash = window.location.hash.replace("#", "");
  if (["nn", "transformer", "cnn"].includes(initialHash)) {
    activateTab(initialHash);
  }
}

/* ==================== LAB 1: NEURAL NETWORK BACKPROP ==================== */
function initNeuralNetworkLab() {
  const sigmoid = (z) => 1 / (1 + Math.exp(-z));
  const initialWeights = () => ({
    w11: 0.65, w12: -0.45,
    w21: -0.55, w22: 0.75,
    bh1: 0.10, bh2: -0.20,
    v1: 0.80, v2: -0.65,
    bo: 0.05
  });

  let state = {
    x1: 0.8,
    x2: 0.2,
    target: 1,
    lr: 0.8,
    epoch: 0,
    weights: initialWeights(),
    history: [],
    lastGrads: null
  };

  let trainTimer = null;

  const el = {
    x1: document.getElementById("nn-x1"),
    x1Num: document.getElementById("nn-x1-num"),
    x2: document.getElementById("nn-x2"),
    x2Num: document.getElementById("nn-x2-num"),
    target: document.getElementById("nn-target"),
    lr: document.getElementById("nn-lr"),
    lrNum: document.getElementById("nn-lr-num"),
    error: document.getElementById("nn-error"),
    svg: document.getElementById("nn-svg"),
    chart: document.getElementById("nn-loss-chart"),
    epoch: document.getElementById("nn-epoch"),
    pred: document.getElementById("nn-pred-val"),
    loss: document.getElementById("nn-loss-val"),
    math: document.getElementById("nn-math"),
    btnFwd: document.getElementById("nn-btn-forward"),
    btnStep: document.getElementById("nn-btn-step"),
    btnTrain: document.getElementById("nn-btn-train"),
    btnReset: document.getElementById("nn-btn-reset")
  };

  function showError(msg) {
    if (!msg) {
      el.error.classList.add("hidden");
      el.error.textContent = "";
    } else {
      el.error.textContent = msg;
      el.error.classList.remove("hidden");
    }
  }

  function validateInputs() {
    const x1 = parseFloat(el.x1Num.value);
    const x2 = parseFloat(el.x2Num.value);
    const lr = parseFloat(el.lrNum.value);
    if (Number.isNaN(x1) || x1 < 0 || x1 > 1) {
      showError("Validation Error: Input x1 must be between 0.0 and 1.0.");
      return false;
    }
    if (Number.isNaN(x2) || x2 < 0 || x2 > 1) {
      showError("Validation Error: Input x2 must be between 0.0 and 1.0.");
      return false;
    }
    if (Number.isNaN(lr) || lr < 0.01 || lr > 5.0) {
      showError("Validation Error: Learning rate η must be between 0.01 and 5.0.");
      return false;
    }
    showError("");
    state.x1 = x1;
    state.x2 = x2;
    state.lr = lr;
    state.target = parseInt(el.target.value, 10);
    return true;
  }

  function forward() {
    const w = state.weights;
    const zh1 = w.w11 * state.x1 + w.w21 * state.x2 + w.bh1;
    const ah1 = sigmoid(zh1);
    const zh2 = w.w12 * state.x1 + w.w22 * state.x2 + w.bh2;
    const ah2 = sigmoid(zh2);
    const zo = w.v1 * ah1 + w.v2 * ah2 + w.bo;
    const yHat = sigmoid(zo);
    const loss = 0.5 * (yHat - state.target) ** 2;
    return { zh1, ah1, zh2, ah2, zo, yHat, loss };
  }

  function backpropStep() {
    if (!validateInputs()) return;
    const f = forward();
    const w = state.weights;

    const dOut = (f.yHat - state.target) * f.yHat * (1 - f.yHat);
    const dv1 = dOut * f.ah1;
    const dv2 = dOut * f.ah2;
    const dbo = dOut;

    const dH1 = dOut * w.v1 * f.ah1 * (1 - f.ah1);
    const dH2 = dOut * w.v2 * f.ah2 * (1 - f.ah2);

    const dw11 = dH1 * state.x1;
    const dw21 = dH1 * state.x2;
    const dbh1 = dH1;
    const dw12 = dH2 * state.x1;
    const dw22 = dH2 * state.x2;
    const dbh2 = dH2;

    w.v1 -= state.lr * dv1;
    w.v2 -= state.lr * dv2;
    w.bo -= state.lr * dbo;
    w.w11 -= state.lr * dw11;
    w.w21 -= state.lr * dw21;
    w.bh1 -= state.lr * dbh1;
    w.w12 -= state.lr * dw12;
    w.w22 -= state.lr * dw22;
    w.bh2 -= state.lr * dbh2;

    state.epoch += 1;
    state.lastGrads = { dOut, dv1, dv2, dH1, dH2 };
    const after = forward();
    state.history.push(after.loss);
    if (state.history.length > 100) state.history.shift();
    render("bwd");
  }

  function render(pulseMode = "") {
    const f = forward();
    const w = state.weights;

    el.epoch.textContent = state.epoch;
    el.pred.textContent = f.yHat.toFixed(4);
    el.loss.textContent = f.loss.toFixed(5);

    const nodes = {
      x1: { x: 95, y: 105, label: "x₁", val: state.x1, sub: "Input" },
      x2: { x: 95, y: 245, label: "x₂", val: state.x2, sub: "Input" },
      h1: { x: 310, y: 105, label: "h₁", val: f.ah1, sub: `b=${w.bh1.toFixed(2)}` },
      h2: { x: 310, y: 245, label: "h₂", val: f.ah2, sub: `b=${w.bh2.toFixed(2)}` },
      out: { x: 525, y: 175, label: "ŷ", val: f.yHat, sub: `y=${state.target}` }
    };

    const edges = [
      { from: nodes.x1, to: nodes.h1, val: w.w11, lx: 200, ly: 90 },
      { from: nodes.x1, to: nodes.h2, val: w.w12, lx: 175, ly: 148 },
      { from: nodes.x2, to: nodes.h1, val: w.w21, lx: 175, ly: 205 },
      { from: nodes.x2, to: nodes.h2, val: w.w22, lx: 200, ly: 263 },
      { from: nodes.h1, to: nodes.out, val: w.v1, lx: 425, ly: 122 },
      { from: nodes.h2, to: nodes.out, val: w.v2, lx: 425, ly: 232 }
    ];

    const edgeCls = pulseMode === "fwd" ? "edge-pulse-fwd" : pulseMode === "bwd" ? "edge-pulse-bwd" : "";
    let svgHtml = "";

    edges.forEach((e) => {
      const color = e.val >= 0 ? "var(--pos)" : "var(--neg)";
      const width = Math.min(7, Math.max(1.5, Math.abs(e.val) * 3.2));
      svgHtml += `
        <line x1="${e.from.x}" y1="${e.from.y}" x2="${e.to.x}" y2="${e.to.y}"
              stroke="${color}" stroke-width="${width.toFixed(2)}" stroke-opacity="0.85" class="${edgeCls}" />
        <rect x="${e.lx - 24}" y="${e.ly - 11}" width="48" height="20" rx="5" fill="var(--surface)" stroke="var(--border)" />
        <text x="${e.lx}" y="${e.ly + 3}" text-anchor="middle" font-size="11" font-family="monospace" fill="var(--text)">${e.val.toFixed(2)}</text>
      `;
    });

    Object.values(nodes).forEach((n) => {
      svgHtml += `
        <circle cx="${n.x}" cy="${n.y}" r="33" fill="var(--surface-2)" stroke="var(--primary)" stroke-width="2.5" />
        <text x="${n.x}" y="${n.y - 6}" text-anchor="middle" font-size="12" font-weight="700" fill="var(--muted)">${n.label}</text>
        <text x="${n.x}" y="${n.y + 13}" text-anchor="middle" font-size="13" font-weight="700" font-family="monospace" fill="var(--text)">${n.val.toFixed(3)}</text>
        <text x="${n.x}" y="${n.y + 50}" text-anchor="middle" font-size="11" fill="var(--muted)">${n.sub}</text>
      `;
    });

    el.svg.innerHTML = svgHtml;
    drawLossChart();

    const gradText = state.lastGrads
      ? `\nBackprop Gradients (Last Step):\n  δ_out = (ŷ - y)·ŷ(1-ŷ) = ${state.lastGrads.dOut.toFixed(5)}\n  ∂L/∂v₁ = ${state.lastGrads.dv1.toFixed(5)}   |   ∂L/∂v₂ = ${state.lastGrads.dv2.toFixed(5)}\n  δ_h1   = ${state.lastGrads.dH1.toFixed(5)}   |   δ_h2   = ${state.lastGrads.dH2.toFixed(5)}`
      : `\nClick "1 Backprop Step" to compute gradients and update weights.`;

    el.math.textContent =
`Forward Pass:
  z_h1 = (${w.w11.toFixed(2)}×${state.x1}) + (${w.w21.toFixed(2)}×${state.x2}) + ${w.bh1.toFixed(2)} = ${f.zh1.toFixed(4)} → a_h1 = σ(z_h1) = ${f.ah1.toFixed(4)}
  z_h2 = (${w.w12.toFixed(2)}×${state.x1}) + (${w.w22.toFixed(2)}×${state.x2}) + ${w.bh2.toFixed(2)} = ${f.zh2.toFixed(4)} → a_h2 = σ(z_h2) = ${f.ah2.toFixed(4)}
  z_o  = (${w.v1.toFixed(2)}×${f.ah1.toFixed(3)}) + (${w.v2.toFixed(2)}×${f.ah2.toFixed(3)}) + ${w.bo.toFixed(2)} = ${f.zo.toFixed(4)} → ŷ = ${f.yHat.toFixed(4)}
  Loss = ½(ŷ - y)² = ½(${f.yHat.toFixed(4)} - ${state.target})² = ${f.loss.toFixed(5)}${gradText}`;
  }

  function drawLossChart() {
    const ctx = el.chart.getContext("2d");
    const W = el.chart.width;
    const H = el.chart.height;
    ctx.clearRect(0, 0, W, H);

    const style = getComputedStyle(document.documentElement);
    const muted = style.getPropertyValue("--muted").trim();
    const primary = style.getPropertyValue("--primary").trim();

    ctx.strokeStyle = muted;
    ctx.globalAlpha = 0.25;
    ctx.beginPath();
    ctx.moveTo(36, 16);
    ctx.lineTo(36, H - 24);
    ctx.lineTo(W - 14, H - 24);
    ctx.stroke();
    ctx.globalAlpha = 1;

    ctx.fillStyle = muted;
    ctx.font = "11px monospace";
    ctx.fillText("0.5", 6, 22);
    ctx.fillText("0.0", 6, H - 22);

    if (state.history.length < 2) {
      ctx.fillText("Click '1 Backprop Step' or 'Train 50 Steps' to plot loss", 52, H / 2);
      return;
    }

    const maxLoss = Math.max(0.5, ...state.history);
    ctx.strokeStyle = primary;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    state.history.forEach((val, i) => {
      const px = 38 + (i / (state.history.length - 1)) * (W - 56);
      const py = (H - 26) - (val / maxLoss) * (H - 44);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
  }

  function syncPair(rangeEl, numEl) {
    rangeEl.addEventListener("input", () => {
      numEl.value = rangeEl.value;
      if (validateInputs()) render("fwd");
    });
    numEl.addEventListener("input", () => {
      rangeEl.value = numEl.value;
      if (validateInputs()) render("fwd");
    });
  }

  syncPair(el.x1, el.x1Num);
  syncPair(el.x2, el.x2Num);
  syncPair(el.lr, el.lrNum);
  el.target.addEventListener("change", () => { if (validateInputs()) render("fwd"); });

  el.btnFwd.addEventListener("click", () => { if (validateInputs()) render("fwd"); });
  el.btnStep.addEventListener("click", backpropStep);
  el.btnTrain.addEventListener("click", () => {
    if (!validateInputs()) return;
    clearInterval(trainTimer);
    let stepsLeft = 50;
    trainTimer = setInterval(() => {
      backpropStep();
      stepsLeft -= 1;
      if (stepsLeft <= 0) clearInterval(trainTimer);
    }, 35);
  });
  el.btnReset.addEventListener("click", () => {
    clearInterval(trainTimer);
    state.weights = initialWeights();
    state.epoch = 0;
    state.history = [forward().loss];
    state.lastGrads = null;
    showError("");
    render();
  });

  const prevStop = stopAllTimers;
  stopAllTimers = () => { prevStop(); clearInterval(trainTimer); };
  window.addEventListener("themechange", drawLossChart);

  state.history = [forward().loss];
  render();
}

/* ==================== LAB 2: TRANSFORMER SELF-ATTENTION ==================== */
function initTransformerLab() {
  const presets = [
    "The animal didn't cross the street because it was tired",
    "The river bank was steep after heavy rain",
    "The teacher praised the student because she worked hard"
  ];

  // Transparent 4D educational semantic embeddings: [Animate/Entity, Action, Place/Nature, Attribute]
  const lexicon = {
    animal:  [0.96, 0.12, 0.10, 0.25],
    it:      [0.92, 0.08, 0.15, 0.65],
    tired:   [0.72, 0.10, 0.05, 0.94],
    street:  [0.10, 0.15, 0.95, 0.15],
    cross:   [0.25, 0.96, 0.35, 0.10],
    river:   [0.08, 0.12, 0.96, 0.30],
    bank:    [0.12, 0.10, 0.94, 0.55],
    steep:   [0.05, 0.08, 0.65, 0.95],
    rain:    [0.08, 0.30, 0.85, 0.45],
    heavy:   [0.05, 0.10, 0.35, 0.92],
    teacher: [0.90, 0.35, 0.08, 0.25],
    student: [0.96, 0.20, 0.08, 0.40],
    she:     [0.94, 0.18, 0.05, 0.62],
    praised: [0.35, 0.95, 0.05, 0.30],
    worked:  [0.35, 0.92, 0.05, 0.50],
    hard:    [0.20, 0.50, 0.05, 0.95]
  };

  let tokens = presets[0].split(" ");
  let selectedIdx = 7; // "it"

  const el = {
    preset: document.getElementById("tf-preset"),
    input: document.getElementById("tf-input"),
    applyBtn: document.getElementById("tf-btn-apply"),
    scaleToggle: document.getElementById("tf-scale-toggle"),
    temp: document.getElementById("tf-temp"),
    tempVal: document.getElementById("tf-temp-val"),
    error: document.getElementById("tf-error"),
    arcsSvg: document.getElementById("tf-arcs-svg"),
    tokensWrap: document.getElementById("tf-tokens"),
    heatmap: document.getElementById("tf-heatmap"),
    math: document.getElementById("tf-math")
  };

  function showError(msg) {
    if (!msg) {
      el.error.classList.add("hidden");
      el.error.textContent = "";
    } else {
      el.error.textContent = msg;
      el.error.classList.remove("hidden");
    }
  }

  function getVector(word) {
    const clean = word.toLowerCase().replace(/[^a-z']/g, "");
    if (lexicon[clean]) return lexicon[clean];
    if (["the", "a", "an", "was", "after", "because", "didn't"].includes(clean)) {
      return [0.14, 0.14, 0.14, 0.14];
    }
    // Deterministic hash fallback for custom student sentences
    let h = 2166136261;
    for (let i = 0; i < clean.length; i++) {
      h ^= clean.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return [0, 1, 2, 3].map((k) => {
      const v = Math.abs(Math.sin(h * (k + 1) * 0.001));
      return Number((0.15 + v * 0.8).toFixed(2));
    });
  }

  function computeAttention() {
    const vecs = tokens.map(getVector);
    const dk = 4;
    const scale = el.scaleToggle.checked ? Math.sqrt(dk) : 1;
    const temp = parseFloat(el.temp.value);

    const rawMatrix = [];
    const weightMatrix = [];

    for (let i = 0; i < tokens.length; i++) {
      const rawRow = [];
      const scaledRow = [];
      for (let j = 0; j < tokens.length; j++) {
        let dot = 0;
        for (let d = 0; d < dk; d++) dot += vecs[i][d] * vecs[j][d];
        rawRow.push(dot);
        scaledRow.push(dot / (scale * temp));
      }
      const maxVal = Math.max(...scaledRow);
      const exps = scaledRow.map((v) => Math.exp(v - maxVal));
      const sumExp = exps.reduce((a, b) => a + b, 0);
      rawMatrix.push(rawRow);
      weightMatrix.push(exps.map((e) => e / sumExp));
    }

    return { vecs, rawMatrix, weightMatrix, scale, temp };
  }

  function render() {
    const { rawMatrix, weightMatrix, scale, temp } = computeAttention();
    if (selectedIdx >= tokens.length) selectedIdx = 0;

    el.tokensWrap.innerHTML = "";
    tokens.forEach((tok, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `token-pill ${idx === selectedIdx ? "selected" : ""}`;
      btn.textContent = tok;
      btn.addEventListener("click", () => {
        selectedIdx = idx;
        render();
      });
      el.tokensWrap.appendChild(btn);
    });

    // Render heatmap
    let tbl = `<table class="heatmap-table"><thead><tr><th>Q \\ K</th>`;
    tokens.forEach((t) => { tbl += `<th>${t}</th>`; });
    tbl += `</tr></thead><tbody>`;

    weightMatrix.forEach((row, r) => {
      tbl += `<tr class="${r === selectedIdx ? "active-row" : ""}" data-row="${r}"><th>${tokens[r]}</th>`;
      row.forEach((w) => {
        const alpha = Math.min(0.92, Math.max(0.06, w * 1.4));
        const pct = (w * 100).toFixed(0);
        tbl += `<td style="background: rgba(56, 189, 248, ${alpha.toFixed(2)}); color: ${alpha > 0.55 ? "#0b1120" : "var(--text)"}; font-weight:${w > 0.16 ? 700 : 400}">${pct}%</td>`;
      });
      tbl += `</tr>`;
    });
    tbl += `</tbody></table>`;
    el.heatmap.innerHTML = tbl;

    el.heatmap.querySelectorAll("tbody tr").forEach((tr) => {
      tr.addEventListener("click", () => {
        selectedIdx = parseInt(tr.dataset.row, 10);
        render();
      });
    });

    // Math breakdown
    const qTok = tokens[selectedIdx];
    const rowRaw = rawMatrix[selectedIdx];
    const rowW = weightMatrix[selectedIdx];
    const lines = tokens.map((kTok, j) => {
      const scaled = rowRaw[j] / (scale * temp);
      return `  ${kTok.padEnd(11)} | Q·K = ${rowRaw[j].toFixed(3)} | Scaled = ${scaled.toFixed(3)} | Softmax = ${(rowW[j] * 100).toFixed(1)}%`;
    });
    const sumPct = rowW.reduce((a, b) => a + b, 0) * 100;
    el.math.textContent =
`Selected Query Token: "${qTok}"   (d_k = 4, Scale = ${scale.toFixed(2)}, Temp = ${temp.toFixed(1)})
${lines.join("\n")}
  Total Attention Probability = ${sumPct.toFixed(1)}%`;

    requestAnimationFrame(() => drawArcs(rowW));
  }

  function drawArcs(weights) {
    const svg = el.arcsSvg;
    const pills = el.tokensWrap.querySelectorAll(".token-pill");
    if (!pills.length) return;

    const stageRect = svg.getBoundingClientRect();
    const width = stageRect.width || 500;
    const height = 155;
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

    const centers = Array.from(pills).map((p) => {
      const r = p.getBoundingClientRect();
      return r.left - stageRect.left + r.width / 2;
    });

    const x1 = centers[selectedIdx];
    let paths = "";
    weights.forEach((w, j) => {
      const x2 = centers[j];
      const dist = Math.abs(x2 - x1);
      const ctrlY = Math.max(12, height - 24 - dist * 0.34);
      const strokeW = Math.max(1, w * 14);
      const opacity = Math.min(1, Math.max(0.12, w * 2.2));
      if (j === selectedIdx) {
        paths += `<path d="M ${x1 - 8} ${height - 2} C ${x1 - 24} ${height - 58}, ${x1 + 24} ${height - 58}, ${x1 + 8} ${height - 2}" fill="none" stroke="var(--accent)" stroke-width="${strokeW.toFixed(1)}" stroke-opacity="${opacity.toFixed(2)}" />`;
      } else {
        paths += `<path d="M ${x1} ${height - 2} Q ${(x1 + x2) / 2} ${ctrlY}, ${x2} ${height - 2}" fill="none" stroke="var(--primary)" stroke-width="${strokeW.toFixed(1)}" stroke-opacity="${opacity.toFixed(2)}" />`;
      }
    });
    svg.innerHTML = paths;
  }

  el.preset.addEventListener("change", () => {
    const sentence = presets[parseInt(el.preset.value, 10)];
    el.input.value = sentence;
    tokens = sentence.split(" ");
    selectedIdx = el.preset.value === "0" ? 7 : el.preset.value === "1" ? 2 : 6;
    showError("");
    render();
  });

  el.applyBtn.addEventListener("click", () => {
    const cleaned = el.input.value.trim().replace(/\s+/g, " ");
    const parts = cleaned ? cleaned.split(" ") : [];
    if (parts.length < 2 || parts.length > 10) {
      showError("Validation Error: Please enter between 2 and 10 words.");
      return;
    }
    showError("");
    tokens = parts;
    selectedIdx = 0;
    render();
  });

  el.scaleToggle.addEventListener("change", render);
  el.temp.addEventListener("input", () => {
    el.tempVal.textContent = parseFloat(el.temp.value).toFixed(1);
    render();
  });

  window.addEventListener("resize", () => {
    const { weightMatrix } = computeAttention();
    drawArcs(weightMatrix[selectedIdx] || []);
  });

  el.input.value = presets[0];
  render();
}

/* ==================== LAB 3: CNN CONVOLUTION & POOLING ==================== */
function initCnnLab() {
  const patterns = {
    vertical: [
      [0, 0, 10, 10, 0, 0],
      [0, 0, 10, 10, 0, 0],
      [0, 0, 10, 10, 0, 0],
      [0, 0, 10, 10, 0, 0],
      [0, 0, 10, 10, 0, 0],
      [0, 0, 10, 10, 0, 0]
    ],
    horizontal: [
      [0, 0, 0, 0, 0, 0],
      [0, 0, 0, 0, 0, 0],
      [10, 10, 10, 10, 10, 10],
      [10, 10, 10, 10, 10, 10],
      [0, 0, 0, 0, 0, 0],
      [0, 0, 0, 0, 0, 0]
    ],
    cross: [
      [0, 0, 10, 10, 0, 0],
      [0, 0, 10, 10, 0, 0],
      [10, 10, 10, 10, 10, 10],
      [10, 10, 10, 10, 10, 10],
      [0, 0, 10, 10, 0, 0],
      [0, 0, 10, 10, 0, 0]
    ],
    diagonal: [
      [0, 0, 0, 0, 10, 10],
      [0, 0, 0, 10, 10, 0],
      [0, 0, 10, 10, 0, 0],
      [0, 10, 10, 0, 0, 0],
      [10, 10, 0, 0, 0, 0],
      [10, 0, 0, 0, 0, 0]
    ],
    clear: Array.from({ length: 6 }, () => Array(6).fill(0))
  };

  const kernels = {
    vEdge:   [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]],
    hEdge:   [[-1, -1, -1], [0, 0, 0], [1, 1, 1]],
    sharpen: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
    outline: [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]],
    identity:[[0, 0, 0], [0, 1, 0], [0, 0, 0]]
  };

  let grid = patterns.vertical.map((r) => [...r]);
  let kernel = kernels.vEdge.map((r) => [...r]);
  let activeStep = 0; // 0..15
  let scanTimer = null;

  const el = {
    pattern: document.getElementById("cnn-pattern"),
    kernelPreset: document.getElementById("cnn-kernel-preset"),
    kernelGrid: document.getElementById("cnn-kernel-grid"),
    reluToggle: document.getElementById("cnn-relu-toggle"),
    inputGrid: document.getElementById("cnn-input-grid"),
    featureGrid: document.getElementById("cnn-feature-grid"),
    poolGrid: document.getElementById("cnn-pool-grid"),
    stepLabel: document.getElementById("cnn-step-label"),
    math: document.getElementById("cnn-math"),
    error: document.getElementById("cnn-error"),
    prev: document.getElementById("cnn-prev"),
    next: document.getElementById("cnn-next"),
    play: document.getElementById("cnn-play"),
    reset: document.getElementById("cnn-reset")
  };

  function showError(msg) {
    if (!msg) {
      el.error.classList.add("hidden");
      el.error.textContent = "";
    } else {
      el.error.textContent = msg;
      el.error.classList.remove("hidden");
    }
  }

  function buildKernelInputs() {
    el.kernelGrid.innerHTML = "";
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        const inp = document.createElement("input");
        inp.type = "number";
        inp.min = "-9";
        inp.max = "9";
        inp.step = "1";
        inp.className = "kernel-input";
        inp.value = kernel[r][c];
        inp.addEventListener("input", () => {
          const val = parseFloat(inp.value);
          if (Number.isNaN(val) || val < -9 || val > 9) {
            showError("Validation Error: Kernel weights must be between -9 and 9.");
            return;
          }
          showError("");
          kernel[r][c] = val;
          render();
        });
        el.kernelGrid.appendChild(inp);
      }
    }
  }

  function stopScan() {
    clearInterval(scanTimer);
    scanTimer = null;
    el.play.textContent = "▶ Auto-Scan";
  }

  function render() {
    const ar = Math.floor(activeStep / 4);
    const ac = activeStep % 4;
    const useReLU = el.reluToggle.checked;

    el.stepLabel.textContent = `Window Position: Row ${ar}, Col ${ac} (Step ${activeStep + 1} / 16)`;

    // 1. Render 6x6 Input Grid
    el.inputGrid.innerHTML = "";
    for (let r = 0; r < 6; r++) {
      for (let c = 0; c < 6; c++) {
        const val = grid[r][c];
        const cell = document.createElement("button");
        cell.type = "button";
        const inWin = r >= ar && r < ar + 3 && c >= ac && c < ac + 3;
        cell.className = `cell ${inWin ? "in-window" : ""}`;
        cell.textContent = val;
        const shade = Math.round((val / 10) * 210);
        cell.style.background = `rgb(${shade}, ${shade + 12}, ${shade + 24})`;
        cell.style.color = val > 5 ? "#0b1120" : "#e2e8f0";
        cell.addEventListener("click", () => {
          grid[r][c] = grid[r][c] === 0 ? 10 : 0;
          render();
        });
        el.inputGrid.appendChild(cell);
      }
    }

    // 2. Compute 4x4 Feature Map
    const fmap = Array.from({ length: 4 }, () => Array(4).fill(0));
    const rawMap = Array.from({ length: 4 }, () => Array(4).fill(0));
    let maxAbs = 1;

    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        let sum = 0;
        for (let kr = 0; kr < 3; kr++) {
          for (let kc = 0; kc < 3; kc++) {
            sum += grid[r + kr][c + kc] * kernel[kr][kc];
          }
        }
        rawMap[r][c] = sum;
        fmap[r][c] = useReLU ? Math.max(0, sum) : sum;
        maxAbs = Math.max(maxAbs, Math.abs(fmap[r][c]));
      }
    }

    el.featureGrid.innerHTML = "";
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        const val = fmap[r][c];
        const cell = document.createElement("button");
        cell.type = "button";
        cell.className = `cell ${r === ar && c === ac ? "active-out" : ""}`;
        cell.textContent = val;
        const intensity = Math.min(0.85, Math.abs(val) / maxAbs);
        cell.style.background = val >= 0
          ? `rgba(56, 189, 248, ${(0.08 + intensity * 0.72).toFixed(2)})`
          : `rgba(251, 113, 133, ${(0.08 + intensity * 0.72).toFixed(2)})`;
        cell.style.color = intensity > 0.5 ? "#0b1120" : "var(--text)";
        cell.addEventListener("click", () => {
          stopScan();
          activeStep = r * 4 + c;
          render();
        });
        el.featureGrid.appendChild(cell);
      }
    }

    // 3. Compute 2x2 Max-Pooling (Stride 2)
    el.poolGrid.innerHTML = "";
    const activePR = Math.floor(ar / 2);
    const activePC = Math.floor(ac / 2);

    for (let pr = 0; pr < 2; pr++) {
      for (let pc = 0; pc < 2; pc++) {
        const vals = [
          fmap[pr * 2][pc * 2],
          fmap[pr * 2][pc * 2 + 1],
          fmap[pr * 2 + 1][pc * 2],
          fmap[pr * 2 + 1][pc * 2 + 1]
        ];
        const maxV = Math.max(...vals);
        const cell = document.createElement("div");
        cell.className = `cell ${pr === activePR && pc === activePC ? "pool-highlight" : ""}`;
        cell.textContent = maxV;
        cell.style.background = "var(--surface-2)";
        el.poolGrid.appendChild(cell);
      }
    }

    // 4. Dot-Product Math Breakdown
    const terms = [];
    for (let kr = 0; kr < 3; kr++) {
      const rowTerms = [];
      for (let kc = 0; kc < 3; kc++) {
        rowTerms.push(`(${grid[ar + kr][ac + kc]}×${kernel[kr][kc]})`);
      }
      terms.push("  " + rowTerms.join(" + "));
    }
    const rawSum = rawMap[ar][ac];
    const finalVal = fmap[ar][ac];
    const poolVals = [
      fmap[activePR * 2][activePC * 2],
      fmap[activePR * 2][activePC * 2 + 1],
      fmap[activePR * 2 + 1][activePC * 2],
      fmap[activePR * 2 + 1][activePC * 2 + 1]
    ];

    el.math.textContent =
`Convolution at Output (${ar}, ${ac}):
${terms.join(" +\n")}
  Raw Dot-Product Sum = ${rawSum}
  After Activation    = ${useReLU ? `ReLU(${rawSum}) = max(0, ${rawSum}) = ${finalVal}` : `${finalVal} (ReLU Off)`}

Max-Pooling Quadrant (${activePR}, ${activePC}):
  max(${poolVals.join(", ")}) = ${Math.max(...poolVals)}`;
  }

  el.pattern.addEventListener("change", () => {
    grid = patterns[el.pattern.value].map((r) => [...r]);
    render();
  });

  el.kernelPreset.addEventListener("change", () => {
    kernel = kernels[el.kernelPreset.value].map((r) => [...r]);
    showError("");
    buildKernelInputs();
    render();
  });

  el.reluToggle.addEventListener("change", render);
  el.prev.addEventListener("click", () => { stopScan(); activeStep = (activeStep + 15) % 16; render(); });
  el.next.addEventListener("click", () => { stopScan(); activeStep = (activeStep + 1) % 16; render(); });
  el.reset.addEventListener("click", () => { stopScan(); activeStep = 0; render(); });

  el.play.addEventListener("click", () => {
    if (scanTimer) {
      stopScan();
    } else {
      el.play.textContent = "⏸ Pause";
      scanTimer = setInterval(() => {
        activeStep = (activeStep + 1) % 16;
        render();
      }, 650);
    }
  });

  const prevStop = stopAllTimers;
  stopAllTimers = () => { prevStop(); stopScan(); };

  buildKernelInputs();
  render();
}