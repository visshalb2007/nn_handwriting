/* Reusable pointer drawing pad with live preprocessing.
 * Works for any grid side (12x12 digits, 20x20 letters) and stroke count.
 */

import { clamp, nowMs } from "./ui.js";
import {
  PAD_SPACE,
  PAD_STROKE_WIDTH,
  PAD_DPR_CAP,
  preprocessStrokes,
  drawStrokesOnContext,
  drawFeatureBlock,
  mixRgb,
} from "./preprocess.js";

export class DrawingPad {
  constructor({ canvas, frame, miniGrid, onDrawingStart, onInk, onDisplayChange }) {
    this.canvas = canvas;
    this.frame = frame;
    this.ctx = canvas.getContext("2d");
    this.miniGrid = miniGrid;
    this.onDrawingStart = onDrawingStart || (() => {});
    this.onInk = onInk || (() => {});
    this.onDisplayChange = onDisplayChange || (() => {});
    this.gridSide = 12;
    this.targetExtent = 10;
    this.miniCells = [];
    this.displayMode = "blank"; // blank | sample | draw
    this.strokes = [];
    this.currentStroke = null;
    this.sampleFeatures = null;
    this.drawing = false;
    this.pointerId = null;
    this.lastLiveAt = 0;
    this.isEditable = false;
    this.view = { w: 278, h: 278, dpr: 1 };

    canvas.addEventListener("pointerdown", (e) => this._pointerDown(e));
    canvas.addEventListener("pointermove", (e) => this._pointerMove(e));
    canvas.addEventListener("pointerup", (e) => this._pointerEnd(e));
    canvas.addEventListener("pointercancel", (e) => this._pointerEnd(e));
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  }

  setGrid(side, targetExtent) {
    this.gridSide = side;
    this.targetExtent = targetExtent;
    this.miniGrid.textContent = "";
    this.miniGrid.style.setProperty("--mini-side", String(side));
    this.miniGrid.dataset.side = String(side);
    this.miniCells = [];
    for (let i = 0; i < side * side; i++) {
      const cell = document.createElement("span");
      cell.className = "mini-cell";
      this.miniGrid.appendChild(cell);
      this.miniCells.push(cell);
    }
    this.resetBlank();
    this.resize();
  }

  setEditable(editable) {
    this.isEditable = !!editable;
  }

  _emitDisplayChange() {
    this.onDisplayChange(this.displayMode);
  }

  resetBlank() {
    this.displayMode = "blank";
    this.strokes = [];
    this.currentStroke = null;
    this.sampleFeatures = null;
    this.drawing = false;
    this.pointerId = null;
    this.isEditable = false;
    this.updateMini(null);
    this.redraw();
    this._emitDisplayChange();
  }

  loadSample(features, meta = {}) {
    this.displayMode = "sample";
    this.sampleFeatures = features;
    this.strokes = [];
    this.currentStroke = null;
    this.drawing = false;
    this.pointerId = null;
    this.isEditable = false;
    this.updateMini(features);
    this.redraw();
    this._emitDisplayChange(meta);
  }

  loadStrokes(strokes, editable = false) {
    this.displayMode = "draw";
    this.sampleFeatures = null;
    this.strokes = strokes.map((stroke) => stroke.map((p) => ({ x: p.x, y: p.y })));
    this.currentStroke = null;
    this.drawing = false;
    this.pointerId = null;
    this.isEditable = !!editable;
    this.redraw();
    this._emitDisplayChange();
  }

  cloneStrokes() {
    return this.strokes.map((stroke) => stroke.map((p) => ({ x: p.x, y: p.y })));
  }

  /** Remove the last stroke. Returns preprocessing result or {empty:true} / null. */
  undoStroke() {
    if (this.displayMode !== "draw" || this.strokes.length === 0) return null;
    this.strokes.pop();
    this.currentStroke = null;
    this.drawing = false;
    this.pointerId = null;
    if (this.strokes.length === 0) {
      this.updateMini(null);
      this.redraw();
      return { empty: true, features: null, pre: null };
    }
    const pre = preprocessStrokes(this.strokes, this.gridSide, this.targetExtent);
    this.redraw();
    return { empty: pre.empty, pre, features: pre.features };
  }

  preprocessCurrent() {
    return preprocessStrokes(this.strokes, this.gridSide, this.targetExtent);
  }

  updateMini(features) {
    for (let i = 0; i < this.miniCells.length; i++) {
      const v = features ? clamp(features[i] || 0, 0, 1) : 0;
      this.miniCells[i].style.backgroundColor =
        v <= 0.004 ? "#141413" : mixRgb([20, 20, 19], [242, 239, 232], v);
    }
  }

  resize() {
    const rect = this.frame.getBoundingClientRect();
    const cssW = Math.max(1, Math.round(rect.width) || 278);
    const cssH = Math.max(1, Math.round(rect.height) || cssW);
    const dpr = Math.min(window.devicePixelRatio || 1, PAD_DPR_CAP);
    const targetW = Math.max(1, Math.round(cssW * dpr));
    const targetH = Math.max(1, Math.round(cssH * dpr));
    if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
      this.canvas.width = targetW;
      this.canvas.height = targetH;
    }
    this.view = { w: cssW, h: cssH, dpr };
    this.redraw();
  }

  redraw() {
    const W = this.canvas.width;
    const H = this.canvas.height;
    if (!W || !H) return;
    const ctx = this.ctx;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, W, H);
    if (this.displayMode === "sample" && this.sampleFeatures) {
      drawFeatureBlock(ctx, this.sampleFeatures, this.gridSide, W, H);
      return;
    }
    if (this.displayMode === "draw" && this.strokes.length > 0) {
      drawStrokesOnContext(ctx, this.strokes, W / PAD_SPACE, H / PAD_SPACE, "#f2efe8", PAD_STROKE_WIDTH, true);
    }
  }

  _pointFromEvent(e) {
    const rect = this.canvas.getBoundingClientRect();
    const w = rect.width || this.view.w || 278;
    const h = rect.height || this.view.h || w;
    return {
      x: clamp(((e.clientX - rect.left) * PAD_SPACE) / w, 0, PAD_SPACE),
      y: clamp(((e.clientY - rect.top) * PAD_SPACE) / h, 0, PAD_SPACE),
    };
  }

  _pointerDown(e) {
    if (e.button !== undefined && e.button !== 0) return;
    if (e.pointerType === "mouse" && e.button !== 0) return;
    const append = this.isEditable && this.displayMode === "draw" && this.strokes.length > 0;
    if (!append) {
      // Start a fresh user drawing: clear any sample/demo/mine strokes and notify.
      this.displayMode = "draw";
      this.sampleFeatures = null;
      this.strokes = [];
      this.currentStroke = null;
      this.isEditable = true;
      this.onDrawingStart();
    }
    const point = this._pointFromEvent(e);
    this.currentStroke = [point];
    this.strokes.push(this.currentStroke);
    this.drawing = true;
    this.pointerId = e.pointerId !== undefined ? e.pointerId : 1;
    if (this.canvas.setPointerCapture) {
      try { this.canvas.setPointerCapture(this.pointerId); } catch (_) { /* ignore */ }
    }
    this.redraw();
    this._emitInk(false);
    if (e.preventDefault) e.preventDefault();
  }

  _pointerMove(e) {
    if (!this.drawing) return;
    if (this.pointerId !== null && e.pointerId !== undefined && e.pointerId !== this.pointerId) return;
    const stroke = this.currentStroke;
    if (!stroke) return;
    const point = this._pointFromEvent(e);
    const last = stroke[stroke.length - 1];
    const dx = point.x - last.x;
    const dy = point.y - last.y;
    if (dx * dx + dy * dy < 0.4) return;
    stroke.push(point);
    this.redraw();
    const t = nowMs();
    if (t - this.lastLiveAt >= 65) {
      this.lastLiveAt = t;
      this._emitInk(false);
    }
    if (e.preventDefault) e.preventDefault();
  }

  _pointerEnd(e) {
    if (!this.drawing) return;
    if (this.pointerId !== null && e.pointerId !== undefined && e.pointerId !== this.pointerId) return;
    this.drawing = false;
    this.currentStroke = null;
    if (this.canvas.releasePointerCapture) {
      try { this.canvas.releasePointerCapture(this.pointerId); } catch (_) { /* ignore */ }
    }
    this.pointerId = null;
    this.redraw();
    this._emitInk(true);
    if (e.preventDefault) e.preventDefault();
  }

  _emitInk(commit) {
    const pre = this.preprocessCurrent();
    this.onInk({ commit, pre, features: pre.features, strokes: this.strokes });
  }
}
