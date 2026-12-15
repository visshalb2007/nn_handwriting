/* Weight inspection, replay-coupled analytics and model-analysis charts.
 * Handles: adaptive canvas weight heatmap (all layers, scroll/zoom, hover
 * tooltips, selection), selected-weight trajectory + bias, dual-series loss
 * sparkline, bias trajectory, activation distribution, loss/accuracy curves.
 */

import {
  layerOffsets,
  getWeight,
  getBias,
} from "./nn.js";
import {
  $,
  clamp,
  formatSigned,
  formatDelta,
  formatProb,
  formatPercent,
  rgba,
  mixRgbArrays,
  cssRgb,
  setText,
  setHidden,
  isLowercaseLabel,
} from "./ui.js";

const POS = [255, 154, 77];
const NEG = [79, 195, 247];

export function heatColor(weight, maxAbs) {
  const t = Math.sqrt(clamp(Math.abs(weight) / Math.max(maxAbs, 1e-9), 0, 1));
  const target = weight >= 0 ? POS : NEG;
  return mixRgbArrays([22, 22, 21], target, 0.08 + 0.92 * t);
}

function setupCanvas(canvas, fallbackW, fallbackH, forceDpr = null) {
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(60, Math.round(rect.width) || fallbackW);
  const h = Math.max(36, Math.round(rect.height) || fallbackH);
  const dpr = forceDpr || Math.min(window.devicePixelRatio || 1, 2);
  const tw = Math.max(1, Math.round(w * dpr));
  const th = Math.max(1, Math.round(h * dpr));
  if (canvas.width !== tw || canvas.height !== th) {
    canvas.width = tw;
    canvas.height = th;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h, dpr };
}

/** Generic line chart. seriesList: [{ values, rgb }]. */
function drawSeriesChart(canvas, seriesList, epoch, opts = {}) {
  const { ctx, w, h } = setupCanvas(canvas, opts.fallbackW || 220, opts.fallbackH || 74);
  const n = seriesList[0] ? seriesList[0].values.length : 0;
  if (!n) return;
  const e = clamp(Math.round(epoch), 0, n - 1);
  const padL = 5, padR = 8, padT = 10, padB = 9;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const xAt = (i) => padL + (n > 1 ? (i / (n - 1)) * plotW : 0);
  let lo, hi;
  if (opts.domain) {
    lo = opts.domain[0];
    hi = opts.domain[1];
  } else if (opts.zeroFloor) {
    lo = 0;
    hi = Math.max(1e-6, ...seriesList.flatMap((s) => s.values)) * (opts.headroom || 1.06);
  } else {
    const all = seriesList.flatMap((s) => s.values);
    lo = Math.min(...all);
    hi = Math.max(...all);
    const span = Math.max(hi - lo, opts.minSpan || 0.02);
    const pad = span * 0.16;
    lo -= pad;
    hi += pad;
  }
  const span = Math.max(hi - lo, 1e-9);
  const yAt = (v) => padT + (1 - (v - lo) / span) * plotH;

  // Guides
  ctx.lineWidth = 1;
  ctx.strokeStyle = "#1b1b1a";
  for (const frac of [0, 0.5, 1]) {
    const y = Math.round(padT + frac * plotH) + 0.5;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
    ctx.stroke();
  }
  if (opts.zeroLine && lo < 0 && hi > 0) {
    const yz = Math.round(yAt(0)) + 0.5;
    ctx.save();
    ctx.setLineDash([2, 4]);
    ctx.strokeStyle = "#3a3a35";
    ctx.beginPath();
    ctx.moveTo(padL, yz);
    ctx.lineTo(w - padR, yz);
    ctx.stroke();
    ctx.restore();
  }
  // Vertical epoch marker line for analysis curves
  if (opts.verticalMarker) {
    const mx = Math.round(xAt(e)) + 0.5;
    ctx.save();
    ctx.setLineDash([2, 4]);
    ctx.strokeStyle = "#3a3a35";
    ctx.beginPath();
    ctx.moveTo(mx, padT);
    ctx.lineTo(mx, h - padB);
    ctx.stroke();
    ctx.restore();
  }
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  for (const s of seriesList) {
    // Full trajectory dimmed (or solid if opts.fullSolid)
    ctx.strokeStyle = rgba(s.rgb, opts.fullSolid ? 0.9 : 0.28);
    ctx.lineWidth = opts.fullSolid ? 1.65 : 1.1;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = xAt(i);
      const y = yAt(s.values[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
    if (!opts.fullSolid && e > 0) {
      const grad = ctx.createLinearGradient(0, padT, 0, h - padB);
      grad.addColorStop(0, rgba(s.rgb, 0.18));
      grad.addColorStop(1, rgba(s.rgb, 0.0));
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.moveTo(xAt(0), h - padB);
      for (let i = 0; i <= e; i++) ctx.lineTo(xAt(i), yAt(s.values[i]));
      ctx.lineTo(xAt(e), h - padB);
      ctx.closePath();
      ctx.fill();
      ctx.strokeStyle = rgba(s.rgb, 0.98);
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      for (let i = 0; i <= e; i++) {
        const x = xAt(i);
        const y = yAt(s.values[i]);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
  }
  // Markers at current epoch
  for (const s of seriesList) {
    const mx = xAt(e);
    const my = yAt(s.values[e]);
    ctx.beginPath();
    ctx.arc(mx, my, 6.0, 0, Math.PI * 2);
    ctx.fillStyle = rgba(s.rgb, 0.22);
    ctx.fill();
    ctx.beginPath();
    ctx.arc(mx, my, 3.2, 0, Math.PI * 2);
    ctx.fillStyle = rgba(s.rgb, 1);
    ctx.fill();
    ctx.lineWidth = 1.15;
    ctx.strokeStyle = "#f2efe8";
    ctx.stroke();
  }
}

function drawBars(canvas, values, opts = {}) {
  const { ctx, w, h } = setupCanvas(canvas, 220, 86);
  const n = values.length;
  const padL = 4, padR = 4, padT = 8, padB = 8;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  ctx.strokeStyle = "#1b1b1a";
  ctx.lineWidth = 1;
  for (const frac of [0, 0.5, 1]) {
    const y = Math.round(padT + frac * plotH) + 0.5;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
    ctx.stroke();
  }
  const maxV = Math.max(opts.maxValue || 0, ...values, 1e-9);
  const gap = n > 64 ? 0 : 1;
  const bw = Math.max(1, plotW / n - gap);
  const threshold = opts.threshold || 0;
  for (let i = 0; i < n; i++) {
    const v = Math.max(0, values[i]);
    if (v <= 1e-6) continue;
    const bh = Math.max(1, (v / maxV) * plotH);
    const x = padL + (i / n) * plotW;
    const y = padT + plotH - bh;
    const highlight = opts.highlightIndex === i;
    const inactive = v <= threshold;
    ctx.fillStyle = inactive ? "#34342f" : highlight ? "#f2efe8" : cssRgb(mixRgbArrays([110, 84, 58], opts.rgb || POS, 0.35 + 0.65 * Math.sqrt(v / maxV)));
    ctx.fillRect(x, y, bw, bh);
  }
}

export class WeightsPanel {
  constructor() {
    // Replay-zone secondary elements
    this.lossSpark = $("lossSpark");
    this.lossValue = $("lossValue");
    this.accBadge = $("accBadge");
    this.weightEpochEnd = $("weightEpochEnd");
    this.lossLegendEval = $("lossLegendEval");

    // Weight trajectory panel
    this.weightName = $("weightName");
    this.weightValue = $("weightValue");
    this.weightDelta = $("weightDelta");
    this.weightBias = $("weightBias");
    this.weightEpochMeta = $("weightEpochMeta");
    this.weightSpark = $("weightSpark");

    // Heatmap
    this.heatScroll = $("heatmapScroll");
    this.heatCanvas = $("heatmapCanvas");
    this.heatTooltip = $("heatTooltip");
    this.heatTitleAux = $("heatmapTitleAux");
    this.heatDims = $("heatDims");
    this.heatNote = $("heatNote");
    this.layerButtons = Array.from(document.querySelectorAll("#heatmapLayerSwitch [data-layer]"));
    this.heatZoomOut = $("heatZoomOut");
    this.heatZoomIn = $("heatZoomIn");

    // Analysis panel
    this.biasTargetLabel = $("biasTargetLabel");
    this.biasCurrent = $("biasCurrent");
    this.biasDelta = $("biasDelta");
    this.biasSpark = $("biasSpark");
    this.biasNote = $("biasNote");
    this.actButtons = Array.from(document.querySelectorAll("#actLayerSwitch [data-act-layer]"));
    this.actLayerStats = $("actLayerStats");
    this.activationChart = $("activationChart");
    this.actNote = $("actNote");
    this.lossCurveCanvas = $("lossCurveCanvas");
    this.accCurveCanvas = $("accCurveCanvas");
    this.curveLossTrain = $("curveLossTrain");
    this.curveLossEval = $("curveLossEval");
    this.curveAccTrain = $("curveAccTrain");
    this.curveAccEval = $("curveAccEval");
    this.lossCurveLegend = $("lossCurveLegend");
    this.accCurveLegend = $("accCurveLegend");
    this.lossSparkLegendEval = $("lossSparkLegendEval");

    this.session = null;
    this.epoch = 0;
    this.params = null;
    this.inf = null;
    this.layer = 2;
    this.selected = { row: 0, col: 0 };
    this.cellSize = 12;
    this.userZoom = 0;
    this.heatLayout = null;
    this.seriesCache = new Map();
    this.layerMaxCache = new Map();
    this.actLayer = 1;
    this._bind();
  }

  _bind() {
    this.layerButtons.forEach((btn) => {
      btn.addEventListener("click", () => this.setLayer(Number(btn.dataset.layer)));
    });
    this.heatZoomIn.addEventListener("click", () => {
      this.userZoom = clamp(this.userZoom + 2, -2, 6);
      this._drawHeatmap();
    });
    this.heatZoomOut.addEventListener("click", () => {
      this.userZoom = clamp(this.userZoom - 2, -2, 6);
      this._drawHeatmap();
    });
    this.heatCanvas.addEventListener("mousemove", (e) => this._onHeatMove(e));
    this.heatCanvas.addEventListener("mouseleave", () => {
      this.heatTooltip.hidden = true;
    });
    this.heatCanvas.addEventListener("click", (e) => this._onHeatClick(e));
    this.heatScroll.addEventListener("scroll", () => {
      this.heatTooltip.hidden = true;
    });
    this.heatScroll.addEventListener("keydown", (e) => {
      const moves = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] };
      const mv = moves[e.key];
      if (!mv) return;
      e.preventDefault();
      e.stopPropagation();
      const rows = this.session ? this.session.layers[this.layer + 1] : 1;
      const cols = this.session ? this.session.layers[this.layer] : 1;
      this.selectCell(clamp(this.selected.row + mv[0], 0, rows - 1), clamp(this.selected.col + mv[1], 0, cols - 1));
    });
    this.actButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        this.actLayer = Number(btn.dataset.actLayer);
        this._updateActLayerButtons();
        this._drawActivationChart();
      });
    });
  }

  setSession(session) {
    this.session = session;
    this.seriesCache.clear();
    this.layerMaxCache.clear();
    this.userZoom = 0;
    this.layer = session.layers.length - 2; // output weight layer (W3 for 4-layer nets)
    const rows = session.layers[this.layer + 1];
    const cols = session.layers[this.layer];
    // Preserve the familiar H2[8] -> 1 default for digits; otherwise first row/col.
    const row = session.id === "digits" && rows > 1 ? 1 : 0;
    const col = session.id === "digits" && cols > 8 ? 8 : 0;
    this.selected = { row, col };
    this.actLayer = 1;
    this.epoch = session.finalEpoch;
    this.params = session.getParams(this.epoch);
    this.inf = null;
    this._updateLayerButtons();
    this._updateActLayerButtons();
    setText(this.weightEpochEnd, String(session.finalEpoch));
    setText(this.lossSparkLegendEval, session.meta.eval_metric_key === "test" ? "test" : "val");
    this.heatTooltip.hidden = true;
    this.heatScroll.scrollTop = 0;
    this.heatScroll.scrollLeft = 0;
  }

  setEpoch(epoch, params, inference) {
    this.epoch = epoch;
    this.params = params;
    this.inf = inference;
    this._drawHeatmap();
    this._updateWeightReadout();
    this._drawCharts();
    this._drawActivationChart();
  }

  setInference(inference) {
    this.inf = inference;
    this._drawActivationChart();
  }

  refreshCharts() {
    if (!this.session) return;
    this._drawHeatmap();
    this._updateWeightReadout();
    this._drawCharts();
    this._drawActivationChart();
  }

  /* ------------------------------------------------------------ helpers */

  _targetInfo() {
    const s = this.session;
    const layer = this.layer;
    const targetLayer = layer + 1;
    const nIn = s.layers[layer];
    const nOut = s.layers[layer + 1];
    const isOut = targetLayer === s.layers.length - 1;
    const rowLabel = isOut ? s.classes[this.selected.row] : `H${targetLayer}[${this.selected.row}]`;
    const sourceLabel = layer === 0 ? `Input[${this.selected.col}]` : `H${layer}[${this.selected.col}]`;
    const name = isOut ? `H${layer}[${this.selected.col}] → ${s.classes[this.selected.row]}` : `${sourceLabel} → ${rowLabel}`;
    return { targetLayer, nIn, nOut, isOut, rowLabel, sourceLabel, name, targetName: isOut ? `output ${s.classes[this.selected.row]}` : rowLabel };
  }

  _layerMax(layer) {
    if (this.layerMaxCache.has(layer)) return this.layerMaxCache.get(layer);
    const s = this.session;
    let maxAbs = 1e-9;
    for (let e = 0; e <= s.finalEpoch; e++) {
      const params = s.getParams(e);
      const { wOff } = layerOffsets(s.layers);
      const nIn = s.layers[layer], nOut = s.layers[layer + 1];
      const start = wOff[layer];
      const count = nIn * nOut;
      for (let i = 0; i < count; i++) {
        const v = Math.abs(params[start + i]);
        if (v > maxAbs) maxAbs = v;
      }
    }
    this.layerMaxCache.set(layer, maxAbs);
    return maxAbs;
  }

  _weightSeries(layer, from, to) {
    const key = `w:${layer}:${from}:${to}`;
    if (this.seriesCache.has(key)) return this.seriesCache.get(key);
    const s = this.session;
    const values = [];
    for (let e = 0; e <= s.finalEpoch; e++) values.push(getWeight(s.getParams(e), s.layers, layer, from, to));
    this.seriesCache.set(key, values);
    return values;
  }

  _biasSeries(targetLayer, index) {
    const key = `b:${targetLayer}:${index}`;
    if (this.seriesCache.has(key)) return this.seriesCache.get(key);
    const s = this.session;
    const values = [];
    for (let e = 0; e <= s.finalEpoch; e++) values.push(getBias(s.getParams(e), s.layers, targetLayer, index));
    this.seriesCache.set(key, values);
    return values;
  }

  /* ------------------------------------------------------------ heatmap */

  _updateLayerButtons() {
    const s = this.session;
    const L = s.layers.length;
    const names = {
      [L - 2]: "W3 out",
      [L - 3]: "W2 hidden",
      [L - 4]: "W1 in",
    };
    this.layerButtons.forEach((btn) => {
      const layer = Number(btn.dataset.layer);
      const exists = layer >= 0 && layer <= L - 2;
      btn.hidden = !exists;
      btn.classList.toggle("is-active", layer === this.layer);
      btn.setAttribute("aria-selected", layer === this.layer ? "true" : "false");
      btn.tabIndex = layer === this.layer ? 0 : -1;
      btn.textContent = names[layer] || `W${layer + 1}`;
    });
  }

  _updateActLayerButtons() {
    const s = this.session;
    const L = s.layers.length;
    this.actButtons.forEach((btn) => {
      const layer = Number(btn.dataset.actLayer);
      const exists = layer >= 1 && layer < L;
      btn.hidden = !exists;
      btn.classList.toggle("is-active", layer === this.actLayer);
      btn.textContent = layer === L - 1 ? "Out" : `H${layer}`;
      btn.setAttribute("aria-selected", layer === this.actLayer ? "true" : "false");
      btn.tabIndex = layer === this.actLayer ? 0 : -1;
    });
    // Hide any buttons beyond the architecture's layers.
    this.actButtons.forEach((btn) => {
      const layer = Number(btn.dataset.actLayer);
      if (layer >= L) btn.hidden = true;
    });
  }

  setLayer(layer) {
    if (!this.session) return;
    const L = this.session.layers.length;
    if (layer < 0 || layer > L - 2 || layer === this.layer) return;
    this.layer = layer;
    this.userZoom = 0;
    const rows = this.session.layers[layer + 1];
    const cols = this.session.layers[layer];
    this.selected = { row: clamp(this.selected.row, 0, rows - 1), col: clamp(this.selected.col, 0, cols - 1) };
    this._updateLayerButtons();
    this.heatScroll.scrollTop = 0;
    this.heatScroll.scrollLeft = 0;
    this._drawHeatmap();
    this._updateWeightReadout();
    this._drawCharts();
  }

  _autoCellSize(rows, cols) {
    if (rows <= 10 && cols <= 16) return 14;
    if (rows <= 28 && cols <= 48) return 11;
    if (rows <= 30 && cols <= 100) return 10;
    return 9;
  }

  _drawHeatmap() {
    if (!this.session || !this.params) return;
    const s = this.session;
    const layers = s.layers;
    const layer = this.layer;
    const rows = layers[layer + 1];
    const cols = layers[layer];
    const isOut = layer + 1 === layers.length - 1;
    const rowLabels = isOut ? s.classes : Array.from({ length: rows }, (_, i) => `H${layer + 1}[${i}]`);
    // Column labels are plain unit/pixel indices so they stay legible at small cell sizes.
    const colLabels = Array.from({ length: cols }, (_, i) => String(i));
    const cell = clamp(this._autoCellSize(rows, cols) + this.userZoom, 7, 22);
    const labelW = isOut ? (rows > 26 ? 34 : 30) : rows > 48 ? 38 : 32;
    const labelH = 16;
    const cssW = labelW + cols * cell + 2;
    const cssH = labelH + rows * cell + 2;
    const dpr = cssW * cssH > 1_400_000 ? 1 : Math.min(window.devicePixelRatio || 1, 2);
    this.heatCanvas.style.width = `${cssW}px`;
    this.heatCanvas.style.height = `${cssH}px`;
    this.heatCanvas.width = Math.max(1, Math.round(cssW * dpr));
    this.heatCanvas.height = Math.max(1, Math.round(cssH * dpr));
    const ctx = this.heatCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    // background / labels bands
    ctx.fillStyle = "#060606";
    ctx.fillRect(0, 0, cssW, cssH);
    ctx.fillStyle = "#0a0a09";
    ctx.fillRect(0, 0, labelW, cssH);
    ctx.fillRect(0, 0, cssW, labelH);
    const maxAbs = this._layerMax(layer);
    const { wOff } = layerOffsets(layers);
    const base = wOff[layer];
    const gap = cell >= 12 ? 1.5 : 1;
    // cells
    for (let r = 0; r < rows; r++) {
      const y = labelH + r * cell;
      for (let c = 0; c < cols; c++) {
        const w = this.params[base + c * rows + r];
        const rgb = heatColor(w, maxAbs);
        ctx.fillStyle = cssRgb(rgb);
        ctx.fillRect(labelW + c * cell + gap * 0.5, y + gap * 0.5, cell - gap, cell - gap);
      }
    }
    // labels
    const rowStep = rows > 64 ? 4 : rows > 32 ? 2 : 1;
    const colStep = cols > 160 ? 16 : cols > 80 ? 8 : cols > 48 ? 4 : cols > 32 ? 2 : 1;
    ctx.font = "500 8px 'IBM Plex Mono', Consolas, monospace";
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    for (let r = 0; r < rows; r++) {
      if (r % rowStep !== 0) continue;
      ctx.fillStyle = r === this.selected.row ? "#f2efe8" : "#8a8a85";
      ctx.fillText(rowLabels[r], labelW - 5, labelH + r * cell + cell / 2 + 0.5);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (let c = 0; c < cols; c++) {
      if (c % colStep !== 0) continue;
      ctx.fillStyle = c === this.selected.col ? "#f2efe8" : "#8a8a85";
      ctx.fillText(colLabels[c], labelW + c * cell + cell / 2, labelH / 2 + 0.5);
    }
    // selection outline
    const sx = labelW + this.selected.col * cell;
    const sy = labelH + this.selected.row * cell;
    ctx.strokeStyle = "#050505";
    ctx.lineWidth = 3;
    ctx.strokeRect(sx - 0.5, sy - 0.5, cell + 1, cell + 1);
    ctx.strokeStyle = "#f2efe8";
    ctx.lineWidth = 2;
    ctx.strokeRect(sx - 0.5, sy - 0.5, cell + 1, cell + 1);
    if (this.selected.col === 0) {
      ctx.strokeStyle = "#f2efe8";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(1, sy - 0.5, cell + labelW - 2, cell + 1);
    }
    this.heatLayout = { labelW, labelH, cell, rows, cols, rowLabels, colLabels, maxAbs, cssW, cssH };
    this._updateHeatHeader();
    this.heatCanvas.setAttribute(
      "aria-label",
      `Weight heatmap for layer W${layer + 1}, ${rows} target rows by ${cols} source columns at epoch ${this.epoch}. Selected ${this._targetInfo().name}, weight ${formatSigned(getWeight(this.params, layers, layer, this.selected.col, this.selected.row), 6)}.`
    );
  }

  _updateHeatHeader() {
    const s = this.session;
    const info = this._targetInfo();
    const layer = this.layer;
    const wLabel = layer === s.layers.length - 2 ? "W3" : layer === 1 ? "W2" : `W${layer + 1}`;
    const dims = `${info.nOut} target row${info.nOut === 1 ? "" : "s"} × ${info.nIn} source column${info.nIn === 1 ? "" : "s"}`;
    setText(this.heatTitleAux, `${wLabel} · ${info.nOut} × ${info.nIn}`);
    setText(this.heatDims, dims);
    const isOut = info.isOut;
    const rowDesc = isOut ? "classes" : `hidden-${info.targetLayer} units`;
    const colDesc = layer === 0 ? "input pixels" : `hidden-${layer} units`;
    setText(
      this.heatNote,
      `Rows = ${rowDesc} · columns = ${colDesc} · click a cell or use arrow keys · hover for the exact weight · scroll/zoom for large matrices`
    );
  }

  _cellFromEvent(e) {
    if (!this.heatLayout) return null;
    const rect = this.heatCanvas.getBoundingClientRect();
    const x = ((e.clientX - rect.left) * this.heatLayout.cssW) / (rect.width || this.heatLayout.cssW);
    const y = ((e.clientY - rect.top) * this.heatLayout.cssH) / (rect.height || this.heatLayout.cssH);
    const { labelW, labelH, cell, rows, cols } = this.heatLayout;
    const c = Math.floor((x - labelW) / cell);
    const r = Math.floor((y - labelH) / cell);
    if (c < 0 || c >= cols || r < 0 || r >= rows) return null;
    return { row: r, col: c };
  }

  _onHeatMove(e) {
    const cell = this._cellFromEvent(e);
    if (!cell) {
      this.heatTooltip.hidden = true;
      return;
    }
    const s = this.session;
    const layer = this.layer;
    const w = getWeight(this.params, s.layers, layer, cell.col, cell.row);
    const targetLayer = layer + 1;
    const bias = getBias(this.params, s.layers, targetLayer, cell.row);
    const isOut = targetLayer === s.layers.length - 1;
    const rowLabel = isOut ? s.classes[cell.row] : `H${targetLayer}[${cell.row}]`;
    const sourceLabel = layer === 0 ? `Input[${cell.col}]` : `H${layer}[${cell.col}]`;
    const cls = w >= 0 ? "tt-pos" : "tt-neg";
    const arrow = "→";
    this.heatTooltip.innerHTML =
      `<div class="tt-title">W${layer + 1} · epoch ${this.epoch}</div>` +
      `<div>${sourceLabel} ${arrow} ${rowLabel}: <span class="${cls}">w = ${w >= 0 ? "+" : "\u2212"}${Math.abs(w).toFixed(6)}</span></div>` +
      `<div class="tt-muted">target bias ${formatSigned(bias, 6)} · ${cell.col === this.selected.col && cell.row === this.selected.row ? "selected" : "click to select"}</div>`;
    this.heatTooltip.hidden = false;
    const tipW = 250;
    const left = clamp(e.clientX + 14, 8, window.innerWidth - tipW - 8);
    const top = clamp(e.clientY + 14, 8, window.innerHeight - 72);
    this.heatTooltip.style.left = `${left}px`;
    this.heatTooltip.style.top = `${top}px`;
  }

  _onHeatClick(e) {
    const cell = this._cellFromEvent(e);
    if (!cell) return;
    this.selectCell(cell.row, cell.col);
  }

  selectCell(row, col) {
    if (!this.session) return;
    const rows = this.session.layers[this.layer + 1];
    const cols = this.session.layers[this.layer];
    this.selected = { row: clamp(row, 0, rows - 1), col: clamp(col, 0, cols - 1) };
    this._drawHeatmap();
    this._updateWeightReadout();
    this._drawCharts();
  }

  /* ------------------------------------------------------- weight/bias */

  _updateWeightReadout() {
    if (!this.session || !this.params) return;
    const s = this.session;
    const info = this._targetInfo();
    const epoch = this.epoch;
    const series = this._weightSeries(this.layer, this.selected.col, this.selected.row);
    const w = series[epoch];
    const prev = epoch > 0 ? w - series[epoch - 1] : null;
    setText(this.weightName, info.name);
    setText(this.weightValue, formatSigned(w, 4));
    this.weightValue.classList.toggle("is-neg", w < 0);
    setText(this.weightDelta, formatDelta(prev));
    this.weightDelta.title = epoch > 0 ? `Change from epoch ${epoch - 1} to epoch ${epoch}` : "No previous epoch";
    const biasSeries = this._biasSeries(info.targetLayer, this.selected.row);
    const bias = biasSeries[epoch];
    const bPrev = epoch > 0 ? bias - biasSeries[epoch - 1] : null;
    setText(this.weightBias, `bias ${formatSigned(bias, 4)} · ${formatDelta(bPrev)}`);
    setText(this.weightEpochMeta, `Epoch ${epoch} / ${s.finalEpoch}`);
    // Analysis card: bias trajectory for the same target neuron
    setText(this.biasTargetLabel, `${info.targetName} · bias`);
    setText(this.biasCurrent, formatSigned(bias, 4));
    setText(this.biasDelta, `from epoch 0: ${formatSigned(bias - biasSeries[0], 4)}${epoch > 0 ? ` · Δ ${formatSigned(bPrev, 4)}` : ""}`);
    setText(this.biasNote, `Bias of ${info.targetName} across epochs; selected via the ${this.layer === s.layers.length - 2 ? "W3" : this.layer === 1 ? "W2" : "W1"} heatmap cell.`);
    this.biasSpark.setAttribute(
      "aria-label",
      `Bias trajectory of ${info.targetName}: ${formatSigned(bias, 4)} at epoch ${epoch}, change ${formatSigned(bPrev, 4)} from the previous epoch.`
    );
    this.weightSpark.setAttribute(
      "aria-label",
      `Trajectory of weight ${info.name}: ${formatSigned(w, 4)} at epoch ${epoch}${prev === null ? "" : `, change ${formatSigned(prev, 4)} from epoch ${epoch - 1}`}.`
    );
  }

  _drawCharts() {
    if (!this.session) return;
    const s = this.session;
    const e = this.epoch;
    // Weight trajectory
    const wSeries = this._weightSeries(this.layer, this.selected.col, this.selected.row);
    const wCur = wSeries[e];
    drawSeriesChart(this.weightSpark, [{ values: wSeries, rgb: wCur >= 0 ? POS : NEG }], e, { zeroLine: true, fallbackW: 240, fallbackH: 74 });
    // Bias trajectory
    const info = this._targetInfo();
    const bSeries = this._biasSeries(info.targetLayer, this.selected.row);
    drawSeriesChart(this.biasSpark, [{ values: bSeries, rgb: bSeries[e] >= 0 ? POS : NEG }], e, { zeroLine: true, fallbackW: 240, fallbackH: 86 });
    // Loss curve (training + eval)
    const evalKey = s.meta.eval_metric_key === "test" ? "test" : "val";
    const trainLoss = s.history.map((h) => h.train_loss);
    const evalLoss = s.history.map((h) => h[`${evalKey}_loss`]);
    const trainAcc = s.history.map((h) => h.train_acc);
    const evalAcc = s.history.map((h) => h[`${evalKey}_acc`]);
    const entry = s.history[e];
    const maxLoss = Math.max(...trainLoss, ...evalLoss);
    // Replay-zone loss sparkline
    drawSeriesChart(
      this.lossSpark,
      [
        { values: trainLoss, rgb: POS },
        { values: evalLoss, rgb: NEG },
      ],
      e,
      { domain: [0, maxLoss * 1.06], fallbackW: 240, fallbackH: 74 }
    );
    setText(this.lossValue, entry.train_loss.toFixed(4));
    setText(this.accBadge, `${s.meta.eval_name} ${formatPercent(entry[`${evalKey}_acc`], 1)}`);
    this.lossSpark.setAttribute(
      "aria-label",
      `Training and ${evalKey} loss across ${s.finalEpoch} epochs. At epoch ${e}: train loss ${entry.train_loss.toFixed(4)}, ${evalKey} loss ${entry[`${evalKey}_loss`].toFixed(4)}, ${evalKey} accuracy ${formatPercent(entry[`${evalKey}_acc`], 1)}.`
    );
    // Analysis curves (full curves with vertical marker)
    drawSeriesChart(
      this.lossCurveCanvas,
      [
        { values: trainLoss, rgb: POS },
        { values: evalLoss, rgb: NEG },
      ],
      e,
      { domain: [0, maxLoss * 1.06], fullSolid: true, verticalMarker: true, fallbackW: 240, fallbackH: 86 }
    );
    drawSeriesChart(
      this.accCurveCanvas,
      [
        { values: trainAcc, rgb: POS },
        { values: evalAcc, rgb: NEG },
      ],
      e,
      { domain: [0, 1.03], fullSolid: true, verticalMarker: true, fallbackW: 240, fallbackH: 86 }
    );
    setText(this.curveLossTrain, `train ${entry.train_loss.toFixed(4)}`);
    setText(this.curveLossEval, `${evalKey} ${entry[`${evalKey}_loss`].toFixed(4)}`);
    setText(this.curveAccTrain, `train ${formatPercent(entry.train_acc, 2)}`);
    setText(this.curveAccEval, `${evalKey} ${formatPercent(entry[`${evalKey}_acc`], 2)}`);
    setText(this.lossCurveLegend, `train · ${evalKey}`);
    setText(this.accCurveLegend, `train · ${evalKey}`);
    this.lossCurveCanvas.setAttribute("aria-label", `Training and ${evalKey} cross-entropy curves over ${s.finalEpoch} epochs; marker at epoch ${e}.`);
    this.accCurveCanvas.setAttribute("aria-label", `Training and ${evalKey} accuracy curves over ${s.finalEpoch} epochs; marker at epoch ${e}.`);
  }

  /* -------------------------------------------------------- activation */

  _drawActivationChart() {
    if (!this.session) return;
    const s = this.session;
    const layer = clamp(this.actLayer, 1, s.layers.length - 1);
    const L = s.layers.length;
    const isOut = layer === L - 1;
    let values;
    let highlightIndex = -1;
    if (this.inf) {
      values = Array.from(this.inf.acts[layer]);
      if (isOut) highlightIndex = this.inf.pred;
    } else {
      values = new Array(s.layers[layer]).fill(0);
    }
    const maxV = Math.max(...values, 1e-9);
    const activeThreshold = isOut ? 0.001 : 0.01;
    const active = values.filter((v) => v > activeThreshold).length;
    if (isOut) {
      const top = this.inf ? this.inf.pred : 0;
      const conf = this.inf ? this.inf.confidence : 0;
      setText(this.actLayerStats, `${active} / ${s.layers[layer]} classes > 0.1% · top ${s.classes[top]} ${formatProb(conf)}`);
    } else {
      setText(this.actLayerStats, `${active} / ${s.layers[layer]} active · max ${maxV.toFixed(3)} · mean ${(values.reduce((a, b) => a + b, 0) / values.length).toFixed(3)}`);
    }
    drawBars(this.activationChart, values, { rgb: POS, threshold: isOut ? 0.001 : 0.01, highlightIndex });
    this.activationChart.setAttribute(
      "aria-label",
      `Activation distribution for layer ${isOut ? "output softmax" : `H${layer} ReLU`} at epoch ${this.epoch}: ${active} of ${s.layers[layer]} units above threshold, maximum ${maxV.toFixed(3)}.`
    );
    setText(
      this.actNote,
      isOut
        ? "Output probabilities for the current input (full height = 100%). Live inference uses the selected epoch's weights."
        : `ReLU activations for the current input (full height = layer max ${maxV.toFixed(3)}). Inactive or tiny units stay dark.`
    );
  }

  /** Summary for heatmap caption etc. used in tests. */
  getSelection() {
    const info = this.session ? this._targetInfo() : null;
    return {
      layer: this.layer,
      row: this.selected.row,
      col: this.selected.col,
      name: info ? info.name : null,
      epoch: this.epoch,
    };
  }
}
