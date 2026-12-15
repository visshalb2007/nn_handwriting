/* Dynamic neural-network visualization.
 * - Layout and neurons are generated from the loaded model architecture.
 * - Focused view shows all hidden layers + top output classes (all for digits).
 * - Full network shows every neuron/output with zoom & pan.
 * - Edges: top-K |w * activation| per layer, cubic Beziers, amber positive,
 *   blue negative, opacity/width by signal strength, particles on strong edges.
 * - Hover inspection reports activation, bias, top incoming/outgoing signals.
 */

import {
  layerOffsets,
  getBias,
  topIncoming,
  topOutgoing,
} from "./nn.js";
import {
  clamp,
  formatProb,
  formatSigned,
  rgba,
  mixRgbArrays,
  cssRgb,
  formatCount,
} from "./ui.js";

const POS_RGB = [255, 154, 77];
const NEG_RGB = [79, 195, 247];
const TAU = Math.PI * 2;
const FOCUSED_HIDDEN_TOP_K = [30, 26, 22, 18];
const FULL_TOP_K = [44, 36, 30, 24];

function topKPush(list, item, k) {
  if (list.length === k && item.score <= list[k - 1].score) return;
  if (list.length < k) list.push(item);
  else list[k - 1] = item;
  let i = Math.min(list.length, k) - 1;
  while (i > 0 && list[i].score > list[i - 1].score) {
    const tmp = list[i - 1];
    list[i - 1] = list[i];
    list[i] = tmp;
    i--;
  }
}

function cubicPoint(e, t) {
  const u = 1 - t;
  const a = u * u * u;
  const b = 3 * u * u * t;
  const c = 3 * u * t * t;
  const d = t * t * t;
  return {
    x: a * e.x1 + b * e.c1x + c * e.c2x + d * e.x2,
    y: a * e.y1 + b * e.c1y + c * e.c2y + d * e.y2,
  };
}

export class NetworkView {
  constructor(opts) {
    this.canvas = opts.canvas;
    this.ctx = this.canvas.getContext("2d");
    this.scroll = opts.scroll;
    this.inspector = opts.inspector;
    this.hoverReadout = opts.hoverReadout;
    this.zoomBox = opts.zoomBox;
    this.zoomLabel = opts.zoomLabel;
    this.captionEl = opts.captionEl;
    this.onViewModeChange = opts.onViewModeChange || (() => {});
    this.session = null;
    this.params = null;
    this.inf = null;
    this.epoch = 0;
    this.viewMode = "focused";
    this.reducedMotion = false;
    this.hover = null;
    this.dragging = null;
    this.edges = [];
    this.particles = [];
    this.layout = null;
    this.view = { w: 640, h: 318, dpr: 1 };
    this.transform = { scale: 1, tx: 0, ty: 0, fit: 1, min: 1, max: 1 };
    this._bindEvents();
  }

  _bindEvents() {
    const c = this.canvas;
    c.addEventListener("pointermove", (e) => this._onPointerMove(e));
    c.addEventListener("pointerdown", (e) => this._onPointerDown(e));
    c.addEventListener("pointerup", (e) => this._onPointerUp(e));
    c.addEventListener("pointercancel", (e) => this._onPointerUp(e));
    c.addEventListener("pointerleave", () => {
      if (this.dragging) return;
      if (this.hover) {
        this.hover = null;
        this._updateInspector();
        this._drawNow();
      }
    });
    c.addEventListener(
      "wheel",
      (e) => {
        if (this.viewMode !== "full") return;
        e.preventDefault();
        const rect = c.getBoundingClientRect();
        const x = ((e.clientX - rect.left) * this.view.w) / (rect.width || this.view.w);
        const y = ((e.clientY - rect.top) * this.view.h) / (rect.height || this.view.h);
        const factor = Math.exp(-e.deltaY * 0.0014);
        this._zoomAt(factor, x, y);
      },
      { passive: false }
    );
  }

  setReducedMotion(value) {
    this.reducedMotion = !!value;
    if (this.reducedMotion) this._drawNow();
  }

  _updateAria() {
    if (!this.session || !this.layout) {
      this.canvas.setAttribute("aria-label", "Network diagram (no model loaded).");
      return;
    }
    const s = this.session;
    const layers = s.layers;
    const mode = this.viewMode === "full" ? "Full network" : "Focused network";
    let summary = "No active input.";
    if (this.inf) {
      const hidden = [];
      for (let l = 1; l < layers.length - 1; l++) hidden.push(`H${l} ${this.inf.activeCounts[l]} of ${layers[l]} active`);
      summary = `${hidden.join(", ")}; predicted ${s.classes[this.inf.pred]} with ${formatProb(this.inf.confidence)} confidence.`;
    }
    this.canvas.setAttribute(
      "aria-label",
      `${mode} diagram: ${layers.join(" → ")} architecture. ${summary} Amber edges are positive weights, blue edges are negative weights.`
    );
  }

  clear() {
    this.session = null;
    this.params = null;
    this.inf = null;
    this.layout = null;
    this.edges = [];
    this.particles = [];
    this.hover = null;
    this.dragging = null;
    this._updateAria();
    if (this.ctx) {
      this.ctx.setTransform(1, 0, 0, 1, 0, 0);
      this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    }
    if (this.inspector) {
      this.inspector.hidden = true;
      this.inspector.innerHTML = "";
    }
    if (this.zoomBox) this.zoomBox.hidden = true;
    if (this.captionEl) this.captionEl.textContent = "";
    if (this.hoverReadout) this.hoverReadout.textContent = "Loading model…";
  }

  setSession(session) {
    this.session = session;
    this.hover = null;
    this.dragging = null;
    this._updateCaption();
    this._computeLayout();
    this._resetTransform();
    this._buildScene();
    this._updateInspector();
    this._updateZoomUI();
    this._updateAria();
    this._drawNow();
  }

  setViewMode(mode) {
    const next = mode === "full" ? "full" : "focused";
    if (next === this.viewMode) return;
    this.viewMode = next;
    this.hover = null;
    this.dragging = null;
    this._computeLayout();
    this._resetTransform();
    this._buildScene();
    this._updateCaption();
    this._updateInspector();
    this._updateZoomUI();
    this._updateAria();
    this.onViewModeChange(next);
    this._drawNow();
  }

  setData({ params, inference, epoch }) {
    this.params = params;
    this.inf = inference;
    this.epoch = epoch;
    this._computeLayoutForOutputs();
    this._buildScene();
    if (this.hover) {
      const exists = this._nodeExists(this.hover.layer, this.hover.index);
      if (!exists) this.hover = null;
    }
    this._updateInspector();
    this._updateAria();
    this._drawNow();
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    const cssW = Math.max(240, Math.round(rect.width) || 640);
    const cssH = Math.max(180, Math.round(rect.height) || 318);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = Math.max(1, Math.round(cssW * dpr));
    const targetH = Math.max(1, Math.round(cssH * dpr));
    if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
      this.canvas.width = targetW;
      this.canvas.height = targetH;
    }
    this.view = { w: cssW, h: cssH, dpr };
    this._computeLayout();
    this._resetTransform();
    this._updateZoomUI();
    this._drawNow();
  }

  /* ----------------------------------------------------------- layout */

  _shownOutputIndices() {
    const session = this.session;
    if (!session) return [];
    const n = session.layers[session.layers.length - 1];
    if (this.viewMode === "full" || n <= 10) return Array.from({ length: n }, (_, i) => i);
    const k = Math.min(n, 8);
    if (this.inf && this.inf.sorted) return this.inf.sorted.slice(0, k);
    return Array.from({ length: k }, (_, i) => i);
  }

  _computeLayoutForOutputs() {
    if (!this.session) return;
    const prevShown = this.layout ? this.layout.outputNodes.map((n) => n.index) : null;
    const nextShown = this._shownOutputIndices();
    const same =
      prevShown &&
      prevShown.length === nextShown.length &&
      prevShown.every((v, i) => v === nextShown[i]);
    if (same) return;
    this._computeLayout();
    if (this.viewMode === "full") {
      // world size is architecture-only, so the transform stays valid
    } else {
      this._resetTransform();
    }
  }

  _computeLayout() {
    const session = this.session;
    if (!session) {
      this.layout = null;
      return;
    }
    const layers = session.layers;
    const L = layers.length;
    const gridSide = session.side;
    const cells = gridSide * gridSide;
    const full = this.viewMode === "full";
    const vw = this.view.w;
    const vh = this.view.h;
    const worldW = full ? Math.max(vw, 740) : vw;
    const nHidden = L - 2;

    let worldH, top, bottom, cell, xIn, block, hiddenXs = [], xOut, outR, outPitch = 0;
    const shownOut = this._shownOutputIndices();

    if (!full) {
      worldH = vh;
      top = 22;
      bottom = 40;
      const usable = Math.max(120, worldH - top - bottom);
      const cy = top + usable / 2;
      const blockTarget = clamp(worldW * 0.16, 76, 102);
      cell = blockTarget / gridSide;
      block = cell * gridSide;
      xIn = Math.max(block / 2 + 12, worldW * 0.085);
      for (let i = 0; i < nHidden; i++) hiddenXs.push(nHidden === 1 ? worldW * 0.52 : worldW * (0.39 + (0.25 * i) / (nHidden - 1)));
      xOut = worldW * 0.875;
      outR = 8.6;
      const nOutShown = shownOut.length;
      const outSpacing = nOutShown > 1 ? (usable - 28) / (nOutShown - 1) : 0;
      outR = clamp(outSpacing * 0.34, 6.0, 9.2);
      const hidden = [];
      hiddenXs.forEach((x, hi) => {
        const n = layers[hi + 1];
        const margin = 10;
        const spacing = n > 1 ? (usable - 2 * margin) / (n - 1) : 0;
        const r = clamp(spacing * 0.34, 1.15, 4.8);
        const nodes = [];
        for (let i = 0; i < n; i++) {
          nodes.push({ x, y: n > 1 ? top + margin + i * spacing : cy, r, spacing, layer: hi + 1, index: i });
        }
        hidden.push({ layer: hi + 1, nodes, spacing, r, x });
      });
      const outLayer = L - 1;
      const outNodes = shownOut.map((classIndex, pos) => ({
        x: xOut,
        y: nOutShown > 1 ? top + 14 + (pos * (usable - 28)) / (nOutShown - 1) : cy,
        r: outR,
        layer: outLayer,
        index: classIndex,
        pos,
      }));
      const inputCenters = [];
      const x0 = xIn - block / 2;
      const y0 = cy - block / 2;
      for (let r = 0; r < gridSide; r++) {
        for (let c = 0; c < gridSide; c++) {
          inputCenters.push({ x: x0 + (c + 0.5) * cell, y: y0 + (r + 0.5) * cell, r: cell * 0.42 });
        }
      }
      this.layout = {
        full, worldW, worldH, top, bottom, cell, block, xIn, blockX: xIn, blockY: cy,
        inputCenters, hidden, layerNodes: [inputCenters, ...hidden.map((h) => h.nodes), []],
        outputNodes: outNodes, outputLayer: outLayer, shownOut, hiddenXs, xOut,
        usable, cy, maxHidden: Math.max(...hidden.map((h) => h.nodes.length)),
      };
      // sparse layerNodes for output layer
      const outFull = new Array(layers[outLayer]).fill(null);
      for (const n of outNodes) outFull[n.index] = n;
      this.layout.layerNodes[outLayer] = outFull;
      this.layout.outByIndex = outFull;
    } else {
      const pitchHidden = 13;
      const pitchOut = 21;
      const maxHiddenN = Math.max(...layers.slice(1, L - 1));
      cell = gridSide <= 12 ? 8.5 : 6.9;
      block = cell * gridSide;
      const contentH = Math.max(maxHiddenN * pitchHidden, layers[L - 1] * pitchOut, block + 100);
      worldH = Math.max(vh, contentH + 96);
      top = 44;
      bottom = 46;
      const cy = worldH / 2;
      xIn = Math.max(block / 2 + 26, worldW * 0.09);
      for (let i = 0; i < nHidden; i++) hiddenXs.push(nHidden === 1 ? worldW * 0.5 : worldW * (0.37 + (0.28 * i) / (nHidden - 1)));
      xOut = worldW * 0.88;
      const x0 = xIn - block / 2;
      const y0 = cy - block / 2;
      const inputCenters = [];
      for (let r = 0; r < gridSide; r++) {
        for (let c = 0; c < gridSide; c++) {
          inputCenters.push({ x: x0 + (c + 0.5) * cell, y: y0 + (r + 0.5) * cell, r: cell * 0.42 });
        }
      }
      const hidden = [];
      hiddenXs.forEach((x, hi) => {
        const n = layers[hi + 1];
        const pitch = Math.min(pitchHidden, (worldH - 120) / Math.max(1, n - 1));
        const r = clamp(pitch * 0.33, 2.0, 4.8);
        const nodes = [];
        const startY = cy - ((n - 1) * pitch) / 2;
        for (let i = 0; i < n; i++) {
          nodes.push({ x, y: startY + i * pitch, r, spacing: pitch, layer: hi + 1, index: i });
        }
        hidden.push({ layer: hi + 1, nodes, spacing: pitch, r, x });
      });
      const outLayer = L - 1;
      const nOut = layers[outLayer];
      const outPitch = Math.min(pitchOut, (worldH - 120) / Math.max(1, nOut - 1));
      const oR = clamp(outPitch * 0.39, 5.5, 8.8);
      const outFull = new Array(nOut).fill(null);
      const outNodes = [];
      const startY = cy - ((nOut - 1) * outPitch) / 2;
      for (let pos = 0; pos < nOut; pos++) {
        const node = { x: xOut, y: startY + pos * outPitch, r: oR, layer: outLayer, index: pos, pos };
        outFull[pos] = node;
        outNodes.push(node);
      }
      this.layout = {
        full, worldW, worldH, top, bottom, cell, block, xIn, blockX: xIn, blockY: cy,
        inputCenters, hidden, layerNodes: [inputCenters, ...hidden.map((h) => h.nodes), outFull],
        outputNodes: outNodes, outputLayer: outLayer, shownOut: Array.from({ length: nOut }, (_, i) => i),
        hiddenXs, xOut, cy, outFull, maxHidden: maxHiddenN, outPitch,
      };
    }

    const layout = this.layout;
    const labels = [];
    labels.push({ x: xIn, text: `${gridSide} × ${gridSide} pixels` });
    hiddenXs.forEach((x, hi) => labels.push({ x, text: `${layers[hi + 1]} ReLU` }));
    labels.push({ x: xOut, text: `Softmax (${layers[L - 1]})` });
    layout.labels = labels;
    layout.topK = (full ? FULL_TOP_K : FOCUSED_HIDDEN_TOP_K).map((k, i) => k);
  }

  _resetTransform() {
    if (!this.layout) return;
    const { w, h } = this.view;
    if (this.viewMode === "full") {
      const fit = Math.min(w / this.layout.worldW, h / this.layout.worldH) * 0.97;
      this.transform = {
        scale: fit,
        tx: (w - this.layout.worldW * fit) / 2,
        ty: (h - this.layout.worldH * fit) / 2,
        fit,
        min: fit * 0.85,
        max: Math.max(2.2, fit * 7),
      };
    } else {
      this.transform = { scale: 1, tx: 0, ty: 0, fit: 1, min: 1, max: 1 };
    }
  }

  _zoomAt(factor, cx, cy) {
    if (this.viewMode !== "full") return;
    const tr = this.transform;
    const next = clamp(tr.scale * factor, tr.min, tr.max);
    const k = next / tr.scale;
    tr.tx = cx - (cx - tr.tx) * k;
    tr.ty = cy - (cy - tr.ty) * k;
    tr.scale = next;
    this._clampPan();
    this._updateZoomUI();
    this._drawNow();
  }

  _clampPan() {
    const tr = this.transform;
    const { w, h } = this.view;
    const sw = this.layout.worldW * tr.scale;
    const sh = this.layout.worldH * tr.scale;
    const margin = 80;
    if (sw <= w) tr.tx = (w - sw) / 2;
    else tr.tx = clamp(tr.tx, w - sw - margin, margin);
    if (sh <= h) tr.ty = (h - sh) / 2;
    else tr.ty = clamp(tr.ty, h - sh - margin, margin);
  }

  zoomBy(factor) {
    this._zoomAt(factor, this.view.w / 2, this.view.h / 2);
  }

  resetView() {
    if (this.viewMode !== "full") return;
    this._resetTransform();
    this._updateZoomUI();
    this._drawNow();
  }

  _updateZoomUI() {
    if (!this.zoomBox) return;
    this.zoomBox.hidden = this.viewMode !== "full";
    if (this.zoomLabel) this.zoomLabel.textContent = `${Math.round(this.transform.scale * 100)}%`;
  }

  _updateCaption() {
    if (!this.captionEl || !this.session) return;
    const layers = this.session.layers;
    if (this.viewMode === "full") {
      const ks = FULL_TOP_K.slice(0, layers.length - 1).join(" / ");
      this.captionEl.textContent = `Full network · all ${formatCount(layers[0])} inputs, ${layers.slice(1, -1).join(" + ")} hidden units and ${layers[layers.length - 1]} outputs · strongest ${ks} edges per layer by |w × activation| · drag to pan, wheel or buttons to zoom`;
    } else {
      const ks = FOCUSED_HIDDEN_TOP_K.slice(0, layers.length - 1).join(" / ");
      const shown = this._shownOutputIndices().length;
      const nOut = layers[layers.length - 1];
      const outNote = shown < nOut ? `top ${shown} of ${nOut} outputs` : `all ${nOut} outputs`;
      this.captionEl.textContent = `Focused view · ${outNote} · strongest ${ks} edges per layer by |w × activation| · opacity = signal strength · amber positive, blue negative`;
    }
  }

  /* ------------------------------------------------------------ scene */

  _nodePosition(layer, index) {
    const layout = this.layout;
    if (layer === 0) return layout.inputCenters[index];
    const node = layout.layerNodes[layer][index];
    return node || null;
  }

  _buildScene() {
    this.edges = [];
    this.particles = [];
    if (!this.session || !this.layout || !this.inf || !this.params) return;
    const layers = this.session.layers;
    const L = layers.length;
    const layout = this.layout;
    const { wOff } = layerOffsets(layers);
    const full = this.viewMode === "full";
    for (let l = 0; l < L - 1; l++) {
      const nIn = layers[l];
      const nOut = layers[l + 1];
      const isOut = l === L - 2;
      const limit = (full ? FULL_TOP_K[Math.min(l, FULL_TOP_K.length - 1)] : FOCUSED_HIDDEN_TOP_K[Math.min(l, FOCUSED_HIDDEN_TOP_K.length - 1)]);
      const srcActs = this.inf.acts[l];
      const base = wOff[l];
      const picks = [];
      const targetList = isOut && !full ? layout.shownOut : null;
      const srcThreshold = l === 0 ? 0.012 : 0.004;
      for (let i = 0; i < nIn; i++) {
        const a = srcActs[i];
        if (!(a > srcThreshold)) continue;
        const rowBase = base + i * nOut;
        if (targetList) {
          for (let k = 0; k < targetList.length; k++) {
            const j = targetList[k];
            const w = this.params[rowBase + j];
            const score = Math.abs(w * a);
            if (score > 1e-7) topKPush(picks, { layer: l, from: i, to: j, w, score }, limit);
          }
        } else {
          for (let j = 0; j < nOut; j++) {
            const w = this.params[rowBase + j];
            const score = Math.abs(w * a);
            if (score > 1e-7) topKPush(picks, { layer: l, from: i, to: j, w, score }, limit);
          }
        }
      }
      const maxScore = picks.length ? Math.max(picks[0].score, 1e-12) : 1;
      const layerEdges = [];
      for (const pick of picks) {
        const p1 = this._nodePosition(l, pick.from);
        const p2 = this._nodePosition(l + 1, pick.to);
        if (!p1 || !p2) continue;
        const startX = l === 0 ? p1.x + layout.cell * 0.26 : p1.x;
        const bend = isOut ? 0.5 : 0.46;
        const dx = p2.x - startX;
        const norm = Math.sqrt(pick.score / maxScore);
        const edge = {
          layer: l,
          from: pick.from,
          to: pick.to,
          w: pick.w,
          score: pick.score,
          norm,
          alpha: 0.13 + 0.67 * norm,
          width: 0.62 + 1.5 * norm,
          rgb: pick.w >= 0 ? POS_RGB : NEG_RGB,
          x1: startX, y1: p1.y, x2: p2.x, y2: p2.y,
          c1x: startX + dx * bend, c1y: p1.y,
          c2x: p2.x - dx * bend, c2y: p2.y,
        };
        layerEdges.push(edge);
      }
      layerEdges.sort((a, b) => a.score - b.score);
      this.edges.push(...layerEdges);
      // Particles on the strongest edges of this layer.
      const pool = layerEdges.slice(-10).reverse();
      const seed = 20261215 + l * 977 + this.session.id.length * 31;
      let state = seed >>> 0;
      const rand = () => {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        return state / 4294967296;
      };
      pool.forEach((edge, rank) => {
        const count = rank < 3 ? 2 : 1;
        for (let c = 0; c < count; c++) {
          this.particles.push({
            edge,
            offset: (rand() + rank * 0.173 + c * 0.5) % 1,
            speed: 0.12 + 0.26 * edge.norm,
            radius: 1.25 + 1.65 * edge.norm,
            alpha: 0.36 + 0.6 * edge.norm,
            rgb: edge.rgb,
          });
        }
      });
    }
    this.edges.sort((a, b) => a.score - b.score);
  }

  needsParticles() {
    return !this.reducedMotion && this.edges.length > 0 && this.particles.length > 0 && !!this.inf;
  }

  onFrame(ts) {
    if (!this.needsParticles()) return false;
    this._draw(ts / 1000);
    return true;
  }

  _drawNow() {
    this._draw(performance.now() / 1000);
  }

  /* ------------------------------------------------------------ drawing */

  _edgeTouches(edge, node) {
    return (
      (node.layer === edge.layer && node.index === edge.from) ||
      (node.layer === edge.layer + 1 && node.index === edge.to)
    );
  }

  _draw(timeSec) {
    if (!this.layout) return;
    const ctx = this.ctx;
    const { w, h, dpr } = this.view;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (this.viewMode === "focused") this._drawViewportBackdrop(ctx, w, h);
    const tr = this.transform;
    ctx.save();
    ctx.translate(tr.tx, tr.ty);
    ctx.scale(tr.scale, tr.scale);
    const scale = tr.scale;
    const boost = this.viewMode === "full" ? 1 / Math.sqrt(Math.max(0.2, scale)) : 1;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    this._drawGuides(ctx, boost);
    this._drawInputBlock(ctx, boost);
    this._drawEdges(ctx, boost);
    this._drawHiddenNodes(ctx, boost);
    this._drawOutputNodes(ctx, boost);
    this._drawLabels(ctx, boost);
    this._drawParticles(ctx, timeSec, boost);
    this._drawHoverRing(ctx, boost);
    ctx.restore();
  }

  _drawViewportBackdrop(ctx, w, h) {
    // Subtle top/bottom fade inside the canvas field.
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, "rgba(255,255,255,0.018)");
    grad.addColorStop(0.35, "rgba(255,255,255,0)");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);
  }

  _drawGuides(ctx, boost) {
    const layout = this.layout;
    const L = this.session.layers.length;
    ctx.save();
    ctx.strokeStyle = "#171716";
    ctx.lineWidth = 1 * boost;
    ctx.setLineDash([1.5 * boost, 5 * boost]);
    for (let l = 1; l < L; l++) {
      const x = l === L - 1 ? layout.xOut : layout.hiddenXs[l - 1];
      ctx.beginPath();
      ctx.moveTo(x, layout.top - 6);
      ctx.lineTo(x, layout.worldH - layout.bottom + 2);
      ctx.stroke();
    }
    ctx.restore();
    ctx.strokeStyle = "#171716";
    ctx.lineWidth = 1 * boost;
    ctx.beginPath();
    ctx.moveTo(12, layout.worldH - layout.bottom + 9);
    ctx.lineTo(layout.worldW - 12, layout.worldH - layout.bottom + 9);
    ctx.stroke();
  }

  _drawInputBlock(ctx, boost) {
    const layout = this.layout;
    const { cell, block, blockX, blockY } = layout;
    const gap = Math.max(0.55, cell * 0.11);
    const r = Math.max(0.7, cell * 0.16);
    const x0 = blockX - block / 2;
    const y0 = blockY - block / 2;
    const side = this.session.side;
    const input = this.inf ? this.inf.input : null;
    for (let i = 0; i < side * side; i++) {
      const row = Math.floor(i / side);
      const col = i % side;
      const v = input ? clamp(input[i] || 0, 0, 1) : 0;
      const x = x0 + col * cell + gap / 2;
      const y = y0 + row * cell + gap / 2;
      const w = cell - gap;
      const h = cell - gap;
      ctx.beginPath();
      const rr = Math.min(r, w / 2, h / 2);
      ctx.moveTo(x + rr, y);
      ctx.lineTo(x + w - rr, y);
      ctx.quadraticCurveTo(x + w, y, x + w, y + rr);
      ctx.lineTo(x + w, y + h - rr);
      ctx.quadraticCurveTo(x + w, y + h, x + w - rr, y + h);
      ctx.lineTo(x + rr, y + h);
      ctx.quadraticCurveTo(x, y + h, x, y + h - rr);
      ctx.lineTo(x, y + rr);
      ctx.quadraticCurveTo(x, y, x + rr, y);
      ctx.closePath();
      ctx.fillStyle = v <= 0.015 ? "#111110" : cssRgb(mixRgbArrays([28, 28, 25], [242, 239, 232], v));
      ctx.fill();
    }
  }

  _drawEdges(ctx, boost) {
    for (const edge of this.edges) {
      let alpha = edge.alpha;
      let width = edge.width * boost;
      if (this.hover) {
        if (this._edgeTouches(edge, this.hover)) {
          alpha = Math.min(0.98, alpha * 1.45 + 0.18);
          width *= 1.5;
        } else {
          alpha *= 0.15;
        }
      }
      ctx.strokeStyle = rgba(edge.rgb, alpha);
      ctx.lineWidth = width;
      ctx.beginPath();
      ctx.moveTo(edge.x1, edge.y1);
      ctx.bezierCurveTo(edge.c1x, edge.c1y, edge.c2x, edge.c2y, edge.x2, edge.y2);
      ctx.stroke();
    }
  }

  _drawHiddenNodes(ctx, boost) {
    const L = this.session.layers.length;
    for (let l = 1; l < L - 1; l++) {
      const nodes = this.layout.hidden[l - 1].nodes;
      const acts = this.inf ? this.inf.acts[l] : null;
      for (let i = 0; i < nodes.length; i++) {
        const node = nodes[i];
        const a = acts ? clamp(acts[i] || 0, 0, 1) : 0;
        const lit = Math.pow(a, 0.85);
        ctx.beginPath();
        ctx.arc(node.x, node.y, node.r, 0, TAU);
        ctx.fillStyle = cssRgb(mixRgbArrays([42, 42, 37], [242, 239, 232], lit));
        ctx.fill();
        if (node.r > 1.8) {
          ctx.strokeStyle = "rgba(5, 5, 5, 0.65)";
          ctx.lineWidth = 0.75 * boost;
          ctx.stroke();
        }
      }
    }
  }

  _drawOutputNodes(ctx, boost) {
    const layout = this.layout;
    const classes = this.session.classes;
    for (const node of layout.outputNodes) {
      const p = this.inf ? clamp(this.inf.probs[node.index] || 0, 0, 1) : 0;
      const t = Math.pow(p, 0.55);
      const winner = this.inf ? node.index === this.inf.pred : false;
      ctx.beginPath();
      ctx.arc(node.x, node.y, node.r, 0, TAU);
      ctx.fillStyle = cssRgb(mixRgbArrays([29, 25, 21], POS_RGB, t));
      ctx.fill();
      ctx.lineWidth = (winner ? 1.7 : 1.0) * boost;
      ctx.strokeStyle = winner ? "#f2efe8" : rgba(POS_RGB, 0.25 + 0.4 * t);
      ctx.stroke();
      const fs = Math.max(8.5, Math.min(12, node.r * 1.27));
      ctx.font = `${winner ? "600" : "500"} ${fs}px 'IBM Plex Mono', Consolas, monospace`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillStyle = t > 0.55 ? "#1b0f06" : winner ? "#f2efe8" : "#d2d0c9";
      ctx.fillText(classes[node.index], node.x, node.y + 0.6);
      if (!layout.full) {
        ctx.font = `500 9px 'IBM Plex Mono', Consolas, monospace`;
        ctx.textAlign = "left";
        ctx.fillStyle = winner ? "#f2efe8" : "#8a8a85";
        ctx.fillText(formatProb(p), node.x + node.r + 6, node.y + 0.7);
      }
    }
  }

  _drawLabels(ctx, boost) {
    const layout = this.layout;
    const y = layout.worldH - (layout.full ? 18 : 15);
    ctx.font = `500 ${layout.full ? 12 : 10}px 'IBM Plex Mono', Consolas, monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "#8a8a85";
    for (const label of layout.labels) ctx.fillText(label.text, label.x, y);
  }

  _drawParticles(ctx, timeSec, boost) {
    if (this.reducedMotion) return;
    for (const p of this.particles) {
      const t = (((p.offset + p.speed * timeSec) % 1) + 1) % 1;
      let alpha = p.alpha;
      if (this.hover && !this._edgeTouches(p.edge, this.hover)) alpha *= 0.18;
      if (alpha < 0.02) continue;
      const pos = cubicPoint(p.edge, t);
      const fade = 0.62 + 0.38 * Math.sin(Math.PI * t);
      const rad = p.radius * boost;
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, rad * 2.4, 0, TAU);
      ctx.fillStyle = rgba(p.rgb, alpha * 0.16 * fade);
      ctx.fill();
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, rad, 0, TAU);
      ctx.fillStyle = rgba(p.rgb, alpha * fade);
      ctx.fill();
    }
  }

  _drawHoverRing(ctx, boost) {
    const node = this.hover;
    if (!node) return;
    ctx.save();
    ctx.strokeStyle = "#f2efe8";
    if (node.layer === 0) {
      const layout = this.layout;
      const p = layout.inputCenters[node.index];
      const half = layout.cell * 0.46;
      ctx.lineWidth = 1.5 * boost;
      ctx.beginPath();
      ctx.rect(p.x - half, p.y - half, half * 2, half * 2);
      ctx.stroke();
    } else {
      const s = this.layout.layerNodes[node.layer][node.index];
      if (s) {
        ctx.lineWidth = (node.layer === 1 ? 1.3 : 1.6) * boost;
        ctx.beginPath();
        ctx.arc(s.x, s.y, s.r + (node.layer === this.session.layers.length - 1 ? 4.0 : 3.2) * boost, 0, TAU);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  /* ------------------------------------------------------------- hover */

  _nodeExists(layer, index) {
    if (!this.layout) return false;
    if (layer === 0) return index >= 0 && index < this.layout.inputCenters.length;
    const arr = this.layout.layerNodes[layer];
    return !!(arr && arr[index]);
  }

  _nodeAt(clientX, clientY) {
    if (!this.layout || !this.session) return null;
    const rect = this.canvas.getBoundingClientRect();
    const sx = ((clientX - rect.left) * this.view.w) / (rect.width || this.view.w);
    const sy = ((clientY - rect.top) * this.view.h) / (rect.height || this.view.h);
    const tr = this.transform;
    const wx = (sx - tr.tx) / tr.scale;
    const wy = (sy - tr.ty) / tr.scale;
    const layout = this.layout;
    const side = this.session.side;
    const bx = layout.blockX - layout.block / 2;
    const by = layout.blockY - layout.block / 2;
    if (wx >= bx && wx < bx + layout.block && wy >= by && wy < by + layout.block) {
      const col = clamp(Math.floor((wx - bx) / layout.cell), 0, side - 1);
      const row = clamp(Math.floor((wy - by) / layout.cell), 0, side - 1);
      return { layer: 0, index: row * side + col };
    }
    const L = this.session.layers.length;
    const tolWorld = 7 / Math.max(0.35, tr.scale);
    for (let l = 1; l < L - 1; l++) {
      const nodes = layout.hidden[l - 1].nodes;
      if (!nodes.length) continue;
      const x = nodes[0].x;
      const xTol = Math.max(nodes[0].r + 5, 7 / Math.max(0.4, tr.scale));
      if (Math.abs(wx - x) > xTol) continue;
      const spacing = layout.hidden[l - 1].spacing || 8;
      let best = -1;
      let bestDist = Infinity;
      for (let i = 0; i < nodes.length; i++) {
        const d = Math.abs(wy - nodes[i].y);
        if (d < bestDist) { bestDist = d; best = i; }
      }
      const yTol = Math.max(nodes[0].r + 3.5, spacing * 0.55 / Math.max(0.5, Math.min(1, tr.scale * 1.2)));
      if (best >= 0 && bestDist <= yTol + tolWorld * 0.15) return { layer: l, index: best };
    }
    const nodes = layout.outputNodes;
    if (nodes.length) {
      const x = nodes[0].x;
      if (Math.abs(wx - x) <= nodes[0].r + 6 / Math.max(0.5, tr.scale)) {
        let best = null;
        let bestDist = Infinity;
        for (const node of nodes) {
          const d = Math.abs(wy - node.y);
          if (d < bestDist) { bestDist = d; best = node; }
        }
        if (best) {
          const spacing = nodes.length > 1 ? Math.abs(nodes[1].y - nodes[0].y) : 20;
          const yTol = Math.max(best.r + 4, spacing * 0.5);
          if (bestDist <= yTol) return { layer: best.layer, index: best.index };
        }
      }
    }
    return null;
  }

  _nodeLabel(layer, index) {
    if (layer === 0) {
      const side = this.session.side;
      return `Input (${Math.floor(index / side)}, ${index % side})`;
    }
    if (layer === this.session.layers.length - 1) {
      return `Output "${this.session.classes[index]}"`;
    }
    return `H${layer}[${index}]`;
  }

  _setHover(next) {
    const same =
      (this.hover === null && next === null) ||
      (this.hover && next && this.hover.layer === next.layer && this.hover.index === next.index);
    if (same) return;
    this.hover = next;
    this._updateInspector();
    this._drawNow();
  }

  _updateInspector() {
    if (!this.inspector) return;
    const hint = this.viewMode === "full" ? "Drag to pan · scroll to zoom · hover a neuron" : "Hover a neuron to inspect it";
    if (!this.hover || !this.session || !this.params) {
      this.inspector.hidden = true;
      this.inspector.innerHTML = "";
      this.canvas.style.cursor = this.viewMode === "full" ? "grab" : "default";
      if (this.hoverReadout) this.hoverReadout.textContent = hint;
      return;
    }
    const session = this.session;
    const layers = session.layers;
    const layer = this.hover.layer;
    const index = this.hover.index;
    const acc = layers.length - 1;
    const name = this._nodeLabel(layer, index);
    const isInput = layer === 0;
    const isOut = layer === acc;
    // Even with no active input (cleared canvas) show real weights/bias and zero activations.
    const inf = this.inf || {
      input: new Float64Array(layers[0]),
      acts: layers.map((n) => new Float64Array(n)),
      pres: layers.slice(1).map((n) => new Float64Array(n)),
      probs: new Float64Array(layers[acc]),
      pred: -1,
    };
    const activation = inf.acts[layer][index] || 0;
    const bias = isInput ? null : getBias(this.params, layers, layer, index);
    const incoming = topIncoming(this.params, layers, inf.acts, layer, index, 3);
    const outgoing = topOutgoing(this.params, layers, inf.acts, layer, index, 3);
    let stats;
    if (isInput) {
      stats = `<span>pixel</span><b>${activation.toFixed(3)}</b><span>${incoming.length === 0 ? "· source layer" : ""}</span>`;
    } else {
      const z = inf.pres[layer - 1][index];
      stats =
        `<span>activation</span><b>${activation.toFixed(3)}</b>` +
        `<span>· pre-act</span><b>${formatSigned(z, 3)}</b>` +
        `<span>· bias</span><b class="${bias >= 0 ? "pos" : "neg"}">${formatSigned(bias, 4)}</b>`;
    }
    const srcName = (l, i) => this._nodeLabel(l, i).replace("Output ", "");
    const lineIn = incoming.map((c) => {
      const cls = c.signal >= 0 ? "pos" : "neg";
      return `<div class="ni-line"><span>${srcName(layer - 1, c.from)}</span><b class="${cls}">${formatSigned(c.signal, 3)} <span class="ni-sub">w ${formatSigned(c.weight, 3)} · a ${c.activation.toFixed(2)}</span></b></div>`;
    }).join("");
    const lineOut = outgoing.map((c) => {
      const cls = c.weight >= 0 ? "pos" : "neg";
      return `<div class="ni-line"><span>→ ${srcName(layer + 1, c.to)}</span><b class="${cls}">${formatSigned(c.signal, 3)} <span class="ni-sub">w ${formatSigned(c.weight, 3)} · → a ${c.targetActivation.toFixed(2)}</span></b></div>`;
    }).join("");
    const inBlock = isInput
      ? `<div class="ni-empty">Source pixels have no incoming weights.</div>`
      : lineIn || `<div class="ni-empty">No active incoming signals.</div>`;
    const outBlock = isOut
      ? `<div class="ni-empty">Softmax output — no outgoing connections.</div>`
      : lineOut || `<div class="ni-empty">No outgoing weights.</div>`;
    this.inspector.innerHTML =
      `<div class="ni-head"><span class="ni-name">${name}</span><span class="ni-bias">${isInput ? "input" : isOut ? formatProb(activation) : "ReLU"}</span></div>` +
      `<div class="ni-stats">${stats}</div>` +
      `<div class="ni-section"><div class="ni-section-title">Incoming · top weighted signals</div>${inBlock}</div>` +
      `<div class="ni-section"><div class="ni-section-title">Outgoing · top weighted signals</div>${outBlock}</div>`;
    this.inspector.hidden = false;
    if (this.hoverReadout) {
      this.hoverReadout.textContent = `${name} · ${isInput ? `pixel ${activation.toFixed(3)}` : isOut ? `softmax ${formatProb(activation)}` : `ReLU activation ${activation.toFixed(3)}`}`;
    }
  }

  _onPointerMove(e) {
    if (this.dragging) {
      const rect = this.canvas.getBoundingClientRect();
      const sx = ((e.clientX - rect.left) * this.view.w) / (rect.width || this.view.w);
      const sy = ((e.clientY - rect.top) * this.view.h) / (rect.height || this.view.h);
      const dx = (sx - this.dragging.sx) * 1;
      const dy = (sy - this.dragging.sy) * 1;
      if (Math.abs(dx) + Math.abs(dy) > 2) this.dragging.moved = true;
      this.transform.tx = this.dragging.tx + dx;
      this.transform.ty = this.dragging.ty + dy;
      this._clampPan();
      this._drawNow();
      return;
    }
    const hit = this._nodeAt(e.clientX, e.clientY);
    this.canvas.style.cursor = hit ? "pointer" : this.viewMode === "full" ? "grab" : "default";
    this._setHover(hit);
  }

  _onPointerDown(e) {
    if (this.viewMode !== "full" || (e.button !== undefined && e.button !== 0)) return;
    const rect = this.canvas.getBoundingClientRect();
    const sx = ((e.clientX - rect.left) * this.view.w) / (rect.width || this.view.w);
    const sy = ((e.clientY - rect.top) * this.view.h) / (rect.height || this.view.h);
    this.dragging = { sx, sy, tx: this.transform.tx, ty: this.transform.ty, pointerId: e.pointerId, moved: false };
    this.canvas.classList.add("is-panning");
    this.canvas.style.cursor = "grabbing";
    try { this.canvas.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ }
    if (this.hover) this._setHover(null);
    if (e.preventDefault) e.preventDefault();
  }

  _onPointerUp(e) {
    if (!this.dragging) return;
    this.dragging = null;
    this.canvas.classList.remove("is-panning");
    this.canvas.style.cursor = "grab";
    try { this.canvas.releasePointerCapture(e.pointerId); } catch (_) { /* ignore */ }
  }
}
