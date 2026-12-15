/* Model evaluation + mistake/sample explorer.
 * Full-split metrics, interactive confusion matrix, per-class metrics,
 * confused pairs, filters (correct / errors / low-confidence / high-conf
 * errors / character / cell) and a paged thumbnail browser.
 */

import {
  $,
  clamp,
  formatCount,
  formatProb,
  formatPercent,
  formatSigned,
  escapeHtml,
  isLowercaseLabel,
  setText,
} from "./ui.js";
import { drawThumbnail } from "./preprocess.js";

const PAGE_SIZE = 24;
const KIND_LABELS = {
  all: "All samples",
  correct: "Correctly classified",
  error: "Misclassified",
  low: "Low confidence (<60% or margin <15 pts)",
  high_error: "High-confidence errors (≥90%)",
};

export class EvaluationPanel {
  constructor({ onSelectSample, onRandomSample }) {
    this.onSelectSample = onSelectSample || (() => {});
    this.onRandomSample = onRandomSample || (() => {});
    this.session = null;
    this.filter = { kind: "all", char: null, cell: null };
    this.page = 0;
    this.activeId = null;
    this.cmLayout = null;
    this.cmHover = null;

    this.metricStrip = $("metricStrip");
    this.evaluationSub = $("evaluationSub");
    this.evaluationSplitPill = $("evaluationSplitPill");
    this.confusionScroll = $("confusionScroll");
    this.confusionCanvas = $("confusionCanvas");
    this.cmTooltip = $("cmTooltip");
    this.cmNote = $("cmNote");
    this.classChips = $("classChips");
    this.classDetail = $("classDetail");
    this.charSelectedLabel = $("charSelectedLabel");
    this.viewCorrectBtn = $("viewCorrectBtn");
    this.viewErrorsBtn = $("viewErrorsBtn");
    this.pairList = $("pairList");
    this.diagnostics = $("diagnostics");
    this.sampleSummary = $("sampleSummary");
    this.filterChips = Array.from(document.querySelectorAll("#filterChips [data-filter]"));
    this.resetFiltersBtn = $("resetFiltersBtn");
    this.randomSampleBtn = $("randomSampleBtn");
    this.filterStatus = $("filterStatus");
    this.sampleGrid = $("sampleGrid");
    this.samplePager = $("samplePager");
    this.samplePrevBtn = $("samplePrevBtn");
    this.samplePageLabel = $("samplePageLabel");
    this.sampleNextBtn = $("sampleNextBtn");

    this._bind();
  }

  _bind() {
    this.filterChips.forEach((btn) => {
      btn.addEventListener("click", () => {
        this.filter.kind = btn.dataset.filter;
        this.filter.cell = null;
        this._applyFilters();
      });
    });
    this.resetFiltersBtn.addEventListener("click", () => {
      this.filter = { kind: "all", char: null, cell: null };
      this._applyFilters();
    });
    this.randomSampleBtn.addEventListener("click", () => {
      const list = this.getFilteredSamples();
      if (!list.length) return;
      const sample = list[Math.floor(Math.random() * list.length)];
      this.onRandomSample(sample);
    });
    this.viewCorrectBtn.addEventListener("click", () => {
      if (this.filter.char === null) return;
      this.filter.kind = "correct";
      this.filter.cell = null;
      this._applyFilters();
    });
    this.viewErrorsBtn.addEventListener("click", () => {
      if (this.filter.char === null) return;
      this.filter.kind = "error";
      this.filter.cell = null;
      this._applyFilters();
    });
    this.samplePrevBtn.addEventListener("click", () => {
      if (this.page > 0) {
        this.page--;
        this._renderSampleGrid();
      }
    });
    this.sampleNextBtn.addEventListener("click", () => {
      const total = Math.max(1, Math.ceil(this.getFilteredSamples().length / PAGE_SIZE));
      if (this.page < total - 1) {
        this.page++;
        this._renderSampleGrid();
      }
    });
    this.confusionCanvas.addEventListener("mousemove", (e) => this._onCmMove(e));
    this.confusionCanvas.addEventListener("mouseleave", () => {
      this.cmTooltip.hidden = true;
    });
    this.confusionCanvas.addEventListener("click", (e) => this._onCmClick(e));
    this.confusionScroll.addEventListener("scroll", () => {
      this.cmTooltip.hidden = true;
    });
  }

  /* ----------------------------------------------------------- session */

  setSession(session) {
    this.session = session;
    this.filter = { kind: "all", char: null, cell: null };
    this.page = 0;
    this.activeId = null;
    this.cmHover = null;
    this.cmTooltip.hidden = true;
    this._renderMetrics();
    this._renderClasses();
    this._renderPairs();
    this._renderDiagnostics();
    this.confusionScroll.scrollTop = 0;
    this.confusionScroll.scrollLeft = 0;
    this._drawConfusion();
    this._applyFilters();
  }

  setActiveSample(sampleId, source) {
    this.activeId = source === "test" || source === "mistake" ? sampleId : null;
    Array.from(this.sampleGrid.children).forEach((card) => {
      if (card.classList && card.classList.contains("sample-card")) {
        card.classList.toggle("is-active", Number(card.dataset.id) === this.activeId);
      }
    });
  }

  _renderMetrics() {
    const s = this.session;
    const ev = s.evaluation;
    const meta = s.meta;
    const errors = ev.samples - Math.round(ev.accuracy * ev.samples);
    const items = [
      { label: "Test accuracy", value: formatPercent(ev.accuracy, 2), sub: `${formatCount(Math.round(ev.accuracy * ev.samples))} / ${formatCount(ev.samples)} correct`, amber: true },
      { label: "Macro F1", value: formatPercent(ev.macro_f1, 2), sub: "unweighted class mean" },
      { label: "Macro precision", value: formatPercent(ev.macro_precision, 2), sub: "unweighted class mean" },
      { label: "Macro recall", value: formatPercent(ev.macro_recall, 2), sub: "balanced accuracy" },
      { label: "Top-2 accuracy", value: formatPercent(ev.top2_accuracy, 2), sub: "true label in top 2" },
      { label: "Test cross-entropy", value: ev.loss.toFixed(4), sub: "float64 exported weights" },
      { label: "Errors", value: formatCount(errors), sub: `${formatPercent(1 - ev.accuracy, 2)} error rate` },
      { label: "Parameters", value: formatCount(meta.param_count || s.layers.reduce((a, b, i, arr) => (i ? a + arr[i - 1] * b + b : 0), 0)), sub: s.layers.join(" → ") },
    ];
    this.metricStrip.innerHTML = items
      .map(
        (m) =>
          `<div class="metric"><span class="metric-label">${m.label}</span><span class="metric-value${m.amber ? " is-amber" : ""}">${m.value}</span><span class="metric-sub">${m.sub}</span></div>`
      )
      .join("");
    const splitName = "Test";
    this.evaluationSub.textContent = `Full official held-out test split · ${formatCount(ev.samples)} samples · ${s.classCount} classes · ${meta.dataset}. All metrics in this section are computed from the full split; the explorer below uses a deterministic embedded subset.`;
    this.evaluationSplitPill.innerHTML = `TEST · <b>${formatCount(ev.samples)}</b> held-out · ${formatPercent(ev.accuracy, 2)}`;
  }

  _renderClasses() {
    const s = this.session;
    const ev = s.evaluation;
    let html = `<button class="char-chip is-all is-active" type="button" data-char="all" aria-pressed="true">All</button>`;
    ev.per_class.forEach((pc) => {
      html += `<button class="char-chip${isLowercaseLabel(pc.label) ? " is-lower" : ""}" type="button" data-char="${pc.index}" aria-pressed="false" title="${escapeHtml(`${pc.label}: ${formatPercent(pc.accuracy, 1)} accuracy, F1 ${formatPercent(pc.f1, 1)}, support ${formatCount(pc.support)}`)}">${escapeHtml(pc.label)}</button>`;
    });
    this.classChips.innerHTML = html;
    Array.from(this.classChips.querySelectorAll("[data-char]")).forEach((btn) => {
      btn.addEventListener("click", () => {
        const v = btn.dataset.char;
        this.filter.char = v === "all" ? null : Number(v);
        this.filter.cell = null;
        this._applyFilters();
      });
    });
    this._updateClassDetail();
  }

  _updateClassDetail() {
    const s = this.session;
    const ev = s.evaluation;
    const char = this.filter.char;
    if (char === null) {
      this.charSelectedLabel.textContent = "All classes";
      this.classDetail.innerHTML = `<div class="cd-empty">Select a character above, a confusion-matrix cell, or a confused pair to inspect its precision, recall, F1 and examples.</div>`;
      this.viewCorrectBtn.disabled = true;
      this.viewErrorsBtn.disabled = true;
      this.viewCorrectBtn.classList.remove("is-active");
      this.viewErrorsBtn.classList.remove("is-active");
      return;
    }
    const pc = ev.per_class[char];
    this.charSelectedLabel.textContent = `Character ${pc.label}`;
    this.classDetail.innerHTML =
      `<div class="cd-item"><span class="cd-label">Accuracy</span><span class="cd-value amber">${formatPercent(pc.accuracy, 2)}</span></div>` +
      `<div class="cd-item"><span class="cd-label">Precision</span><span class="cd-value">${formatPercent(pc.precision, 2)}</span></div>` +
      `<div class="cd-item"><span class="cd-label">Recall</span><span class="cd-value">${formatPercent(pc.recall, 2)}</span></div>` +
      `<div class="cd-item"><span class="cd-label">F1-score</span><span class="cd-value">${formatPercent(pc.f1, 2)}</span></div>` +
      `<div class="cd-item"><span class="cd-label">Support</span><span class="cd-value">${formatCount(pc.support)} test</span></div>` +
      `<div class="cd-item"><span class="cd-label">Errors / mean conf</span><span class="cd-value">${formatCount(pc.errors)} · ${formatPercent(pc.mean_confidence, 1)}</span></div>`;
    this.viewCorrectBtn.disabled = false;
    this.viewErrorsBtn.disabled = false;
    this.viewCorrectBtn.classList.toggle("is-active", this.filter.kind === "correct" && !this.filter.cell);
    this.viewErrorsBtn.classList.toggle("is-active", this.filter.kind === "error" && !this.filter.cell);
  }

  _renderPairs() {
    const s = this.session;
    const pairs = s.evaluation.confused_pairs.slice(0, 12);
    if (!pairs.length) {
      this.pairList.innerHTML = `<li class="pair-empty">No misclassified test samples.</li>`;
      return;
    }
    this.pairList.innerHTML = pairs
      .map((p, i) => {
        const tcls = isLowercaseLabel(p.true_label) ? " is-lower" : "";
        const pcls = isLowercaseLabel(p.pred_label) ? " is-lower" : "";
        return `<li><button class="pair-item" type="button" data-true="${p.true}" data-pred="${p.pred}" title="Show explorer samples: true ${escapeHtml(p.true_label)} → predicted ${escapeHtml(p.pred_label)}">
          <span class="pi-rank">${String(i + 1).padStart(2, "0")}</span>
          <span class="pi-chars"><span class="${tcls.trim()}">${escapeHtml(p.true_label)}</span><span class="arrow">→</span><span class="${pcls.trim()}">${escapeHtml(p.pred_label)}</span></span>
          <span class="pi-count">${formatCount(p.count)}</span>
          <span class="pi-rate">${formatPercent(p.rate, 1)}</span>
        </button></li>`;
      })
      .join("");
    Array.from(this.pairList.querySelectorAll("[data-true]")).forEach((btn) => {
      btn.addEventListener("click", () => {
        const t = Number(btn.dataset.true);
        const p = Number(btn.dataset.pred);
        this.filter.kind = "all";
        this.filter.char = t;
        this.filter.cell = { true: t, pred: p };
        this._applyFilters();
      });
    });
  }

  _renderDiagnostics() {
    const ev = this.session.evaluation;
    const lc = ev.low_confidence;
    const hc = ev.high_confidence_errors;
    const top = ev.confused_pairs[0];
    this.diagnostics.innerHTML =
      `<div class="diag-row"><span>Low confidence &lt; ${Math.round(lc.threshold * 100)}%</span><span class="val-blue">${formatCount(lc.count)} samples (${formatPercent(lc.rate, 1)}) · acc ${lc.accuracy === null ? "—" : formatPercent(lc.accuracy, 1)}</span></div>` +
      `<div class="diag-row"><span>High-confidence errors ≥ ${Math.round(hc.threshold * 100)}%</span><span class="val-blue">${formatCount(hc.count)} of ${formatCount(hc.high_confidence_count)} high-conf. predictions (${formatPercent(hc.rate_of_high_confidence || 0, 2)})</span></div>` +
      `<div class="diag-row"><span>Most confused pair</span><span class="val-amber">${top ? `${escapeHtml(top.true_label)} → ${escapeHtml(top.pred_label)} · ${formatCount(top.count)} (${formatPercent(top.rate, 1)} of ${escapeHtml(top.true_label)})` : "—"}</span></div>` +
      `<div class="diag-row"><span>Confidence is softmax, not truth</span><span>${formatCount(ev.low_confidence_errors)} low-conf. errors · ${formatCount(ev.high_confidence_errors_count)} high-conf. errors</span></div>`;
  }

  /* ---------------------------------------------------- confusion matrix */

  _drawConfusion() {
    if (!this.session) return;
    const s = this.session;
    const ev = s.evaluation;
    const n = s.classCount;
    const cell = n <= 10 ? 36 : n <= 26 ? 21 : 15;
    const labelW = n <= 10 ? 24 : n <= 26 ? 20 : 24;
    const labelH = n <= 10 ? 20 : n <= 26 ? 16 : 14;
    const cssW = labelW + n * cell + 2;
    const cssH = labelH + n * cell + 2;
    const dpr = cssW * cssH > 1_200_000 ? 1 : Math.min(window.devicePixelRatio || 1, 2);
    this.confusionCanvas.style.width = `${cssW}px`;
    this.confusionCanvas.style.height = `${cssH}px`;
    this.confusionCanvas.width = Math.max(1, Math.round(cssW * dpr));
    this.confusionCanvas.height = Math.max(1, Math.round(cssH * dpr));
    const ctx = this.confusionCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#060606";
    ctx.fillRect(0, 0, cssW, cssH);
    ctx.fillStyle = "#0a0a09";
    ctx.fillRect(0, 0, labelW, cssH);
    ctx.fillRect(0, 0, cssW, labelH);
    const cm = ev.confusion_matrix;
    const classes = s.classes;
    let maxOff = 1;
    for (let t = 0; t < n; t++) {
      for (let p = 0; p < n; p++) {
        if (t !== p && cm[t][p] > maxOff) maxOff = cm[t][p];
      }
    }
    const gap = cell >= 20 ? 1.5 : 1;
    const POS = [255, 154, 77];
    const NEG = [79, 195, 247];
    for (let t = 0; t < n; t++) {
      const support = ev.per_class[t].support || 1;
      for (let p = 0; p < n; p++) {
        const v = cm[t][p];
        const x = labelW + p * cell + gap * 0.5;
        const y = labelH + t * cell + gap * 0.5;
        let r, g, b;
        if (v === 0) {
          r = 19; g = 19; b = 18;
        } else if (t === p) {
          const k = 0.18 + 0.82 * Math.sqrt(clamp(v / support, 0, 1));
          r = Math.round(22 + (POS[0] - 22) * k);
          g = Math.round(22 + (POS[1] - 22) * k);
          b = Math.round(21 + (POS[2] - 21) * k);
        } else {
          const k = 0.15 + 0.85 * Math.sqrt(clamp(v / maxOff, 0, 1));
          r = Math.round(22 + (NEG[0] - 22) * k * 0.92);
          g = Math.round(22 + (NEG[1] - 22) * k * 0.92);
          b = Math.round(21 + (NEG[2] - 21) * k * 0.92);
        }
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(x, y, cell - gap, cell - gap);
      }
    }
    // Labels
    const fs = n > 26 ? 6.8 : 8;
    ctx.font = `500 ${fs}px 'IBM Plex Mono', Consolas, monospace`;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let r = 0; r < n; r++) {
      const selectedRow = this.filter.cell ? this.filter.cell.true === r : this.filter.char === r;
      ctx.fillStyle = selectedRow ? "#f2efe8" : "#8a8a85";
      ctx.fillText(classes[r], labelW - 5, labelH + r * cell + cell / 2 + 0.5);
    }
    ctx.textAlign = "center";
    for (let c = 0; c < n; c++) {
      const selectedCol = this.filter.cell ? this.filter.cell.pred === c : false;
      ctx.fillStyle = selectedCol ? "#4fc3f7" : "#8a8a85";
      ctx.fillText(classes[c], labelW + c * cell + cell / 2, labelH / 2 + 0.5);
    }
    // selection outline
    if (this.filter.cell) {
      const { true: t, pred: p } = this.filter.cell;
      const x = labelW + p * cell;
      const y = labelH + t * cell;
      ctx.strokeStyle = "#050505";
      ctx.lineWidth = 3.5;
      ctx.strokeRect(x - 0.5, y - 0.5, cell + 1, cell + 1);
      ctx.strokeStyle = "#f2efe8";
      ctx.lineWidth = 2;
      ctx.strokeRect(x - 0.5, y - 0.5, cell + 1, cell + 1);
    }
    this.cmLayout = { n, cell, labelW, labelH, cssW, cssH, maxOff };
    this.confusionCanvas.setAttribute(
      "aria-label",
      `Confusion matrix, ${n} classes. Rows are true labels and columns are predicted labels. Diagonal cells are correct predictions in amber, off-diagonal confusions in cyan. Click a cell to explore samples.`
    );
    setText(this.cmNote, "Rows = true label · columns = predicted label · amber diagonal = correct · cyan off-diagonal = confusions · click a cell to explore those test samples. Colour intensity is relative to the true-class support (diagonal) or the largest confusion count (off-diagonal).");
  }

  _cmCellFromEvent(e) {
    if (!this.cmLayout) return null;
    const rect = this.confusionCanvas.getBoundingClientRect();
    const x = ((e.clientX - rect.left) * this.cmLayout.cssW) / (rect.width || this.cmLayout.cssW);
    const y = ((e.clientY - rect.top) * this.cmLayout.cssH) / (rect.height || this.cmLayout.cssH);
    const c = Math.floor((x - this.cmLayout.labelW) / this.cmLayout.cell);
    const r = Math.floor((y - this.cmLayout.labelH) / this.cmLayout.cell);
    if (c < 0 || c >= this.cmLayout.n || r < 0 || r >= this.cmLayout.n) return null;
    return { true: r, pred: c };
  }

  _onCmMove(e) {
    const cell = this._cmCellFromEvent(e);
    if (!cell) {
      this.cmTooltip.hidden = true;
      return;
    }
    const s = this.session;
    const ev = s.evaluation;
    const count = ev.confusion_matrix[cell.true][cell.pred];
    const pc = ev.per_class[cell.true];
    const trueLabel = s.classes[cell.true];
    const predLabel = s.classes[cell.pred];
    const rate = pc.support ? count / pc.support : 0;
    this.cmTooltip.innerHTML =
      `<div>True <b>${escapeHtml(trueLabel)}</b> → predicted <b>${escapeHtml(predLabel)}</b></div>` +
      `<div class="${cell.true === cell.pred ? "tt-pos" : "tt-neg"}">${formatCount(count)} samples · ${formatPercent(rate, 2)} of true ${escapeHtml(trueLabel)}</div>` +
      `<div class="tt-muted">click to filter the sample explorer</div>`;
    this.cmTooltip.hidden = false;
    const left = clamp(e.clientX + 14, 8, window.innerWidth - 260);
    const top = clamp(e.clientY + 14, 8, window.innerHeight - 76);
    this.cmTooltip.style.left = `${left}px`;
    this.cmTooltip.style.top = `${top}px`;
  }

  _onCmClick(e) {
    const cell = this._cmCellFromEvent(e);
    if (!cell) return;
    this.cmTooltip.hidden = true;
    this.filter.kind = "all";
    this.filter.char = cell.true;
    this.filter.cell = cell;
    this._applyFilters();
  }

  /* ---------------------------------------------------- filters + grid */

  getFilteredSamples() {
    if (!this.session) return [];
    const { kind, char, cell } = this.filter;
    return this.session.samples.filter((sample) => {
      if (cell && !(sample.label_index === cell.true && sample.pred === cell.pred)) return false;
      if (char !== null && sample.label_index !== char) return false;
      if (kind === "correct") return sample.correct === true;
      if (kind === "error") return sample.correct === false;
      if (kind === "low") return sample.is_low_confidence === true;
      if (kind === "high_error") return sample.is_high_confidence_error === true;
      return true;
    });
  }

  pickNextSample(activeId) {
    const list = this.getFilteredSamples();
    if (!list.length) return null;
    let idx = list.findIndex((s) => s.id === activeId);
    if (idx < 0) return list[0];
    return list[(idx + 1) % list.length];
  }

  pickRandomSample() {
    const list = this.getFilteredSamples();
    if (!list.length) return null;
    return list[Math.floor(Math.random() * list.length)];
  }

  _applyFilters() {
    const list = this.getFilteredSamples();
    this.page = 0;
    this._syncFilterControls();
    this._updateClassDetail();
    this._drawConfusion();
    this._updateFilterStatus(list);
    this._renderSampleGrid();
  }

  _syncFilterControls() {
    const { kind, char } = this.filter;
    this.filterChips.forEach((btn) => {
      const on = btn.dataset.filter === kind && !this.filter.cell;
      btn.classList.toggle("is-active", on);
      btn.setAttribute("aria-pressed", on ? "true" : "false");
    });
    Array.from(this.classChips.querySelectorAll("[data-char]")).forEach((btn) => {
      const v = btn.dataset.char;
      const on = v === "all" ? char === null : Number(v) === char;
      btn.classList.toggle("is-active", on);
      btn.setAttribute("aria-pressed", on ? "true" : "false");
    });
    Array.from(this.pairList.querySelectorAll("[data-true]")).forEach((btn) => {
      const cell = this.filter.cell;
      const on = !!(cell && Number(btn.dataset.true) === cell.true && Number(btn.dataset.pred) === cell.pred && cell.true !== cell.pred);
      btn.classList.toggle("is-active", on);
    });
  }

  _updateFilterStatus(list) {
    const s = this.session;
    const f = this.filter;
    const pills = [];
    if (f.cell) {
      pills.push(`<span class="filter-pill">true ${escapeHtml(s.classes[f.cell.true])} → predicted ${escapeHtml(s.classes[f.cell.pred])}</span>`);
    } else {
      if (f.kind !== "all") pills.push(`<span class="filter-pill">${escapeHtml(KIND_LABELS[f.kind])}</span>`);
      if (f.char !== null) pills.push(`<span class="filter-pill">true character ${escapeHtml(s.classes[f.char])}</span>`);
    }
    const hasFilter = pills.length > 0;
    this.filterStatus.innerHTML =
      `<span class="fs-left"><b>${formatCount(list.length)}</b> of ${formatCount(s.samples.length)} embedded held-out samples ${hasFilter ? pills.join("") : ""}</span>` +
      `<span>Header “Next sample” follows this filter</span>`;
    this.resetFiltersBtn.disabled = !hasFilter;
  }

  _renderSampleGrid() {
    const s = this.session;
    const list = this.getFilteredSamples();
    const totalPages = Math.max(1, Math.ceil(list.length / PAGE_SIZE));
    this.page = clamp(this.page, 0, totalPages - 1);
    const start = this.page * PAGE_SIZE;
    const slice = list.slice(start, start + PAGE_SIZE);
    this.samplePager.hidden = list.length === 0;
    this.samplePageLabel.textContent = `Page ${list.length ? this.page + 1 : 0} / ${totalPages} · ${formatCount(list.length)} samples`;
    this.samplePrevBtn.disabled = this.page <= 0;
    this.sampleNextBtn.disabled = this.page >= totalPages - 1;
    this.sampleSummary.textContent = `Explorer subset: ${formatCount(s.samples.length)} embedded held-out test samples (${formatCount(s.explorer.misclassified_ids.length)} errors, ${formatCount(s.explorer.low_confidence_ids.length)} low-confidence, ${formatCount(s.explorer.high_confidence_error_ids.length)} high-confidence errors) out of ${formatCount(s.evaluation.samples)} official test samples. Click any card to load it into the drawing pad and network.`;
    if (!slice.length) {
      this.sampleGrid.innerHTML = `<div class="sample-empty">No embedded explorer samples match this filter. Try another character, cell, or filter.</div>`;
      return;
    }
    this.sampleGrid.innerHTML = "";
    const frag = document.createDocumentFragment();
    for (const sample of slice) {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "sample-card" + (sample.correct ? "" : " is-error") + (sample.id === this.activeId ? " is-active" : "");
      card.dataset.id = String(sample.id);
      const tags = [];
      if (sample.is_high_confidence_error) tags.push("high-conf error");
      else if (!sample.correct) tags.push("misclassified");
      if (sample.is_low_confidence) tags.push("low confidence");
      card.title = `True ${sample.label} · predicted ${sample.pred_label} · confidence ${formatConfidenceShort(sample.confidence)} · top-2 gap ${(sample.top2_gap * 100).toFixed(1)} pts${tags.length ? ` · ${tags.join(", ")}` : ""} (final model diagnostics)`;
      card.setAttribute(
        "aria-label",
        `Held-out test sample: true ${sample.label}, predicted ${sample.pred_label}, confidence ${formatConfidenceShort(sample.confidence)}. Click to load into the drawing pad.`
      );

      const wrap = document.createElement("div");
      wrap.className = "sample-thumb-wrap";
      const canvas = document.createElement("canvas");
      canvas.className = "sample-thumb";
      canvas.width = 108;
      canvas.height = 108;
      canvas.setAttribute("aria-hidden", "true");
      const ctx = canvas.getContext("2d");
      ctx.scale(2, 2);
      drawThumbnail(ctx, s.getFeatures(sample), s.side, 54, 54);
      wrap.appendChild(canvas);
      const tag = document.createElement("span");
      tag.className = "sample-tag-top" + (sample.correct ? "" : " is-error");
      tag.innerHTML = `true: ${escapeHtml(sample.label)}`;
      wrap.appendChild(tag);

      const meta = document.createElement("div");
      meta.className = "sample-card-meta";
      meta.innerHTML =
        `<span class="sample-true${isLowercaseLabel(sample.label) ? " is-lower" : ""}">${escapeHtml(sample.label)}</span>` +
        `<span class="sample-pred">→ <b>${escapeHtml(sample.pred_label)}</b></span>`;
      const conf = document.createElement("div");
      conf.className = "sample-conf";
      conf.textContent = `${formatConfidenceShort(sample.confidence)} confidence`;

      card.appendChild(wrap);
      card.appendChild(meta);
      card.appendChild(conf);
      card.addEventListener("click", () => this.onSelectSample(sample.id, "explorer"));
      frag.appendChild(card);
    }
    this.sampleGrid.appendChild(frag);
  }
}

function formatConfidenceShort(p) {
  return p >= 0.99995 ? "100.0%" : `${(p * 100).toFixed(1)}%`;
}
