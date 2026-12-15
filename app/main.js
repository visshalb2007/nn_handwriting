/* Character playground orchestration.
 * Model registry + lazy loading, mode/case switching, input state, inference
 * with the selected epoch's checkpoint, prediction panel, replay, My Tests,
 * demo, fullscreen, shortcuts, network view controls, evaluation glue.
 */

import {
  $,
  $$,
  clamp,
  pad2,
  pad3,
  formatProb,
  formatConfidence,
  formatPercent,
  formatSigned,
  formatMargin,
  formatCount,
  setText,
  isLowercaseLabel,
  nowMs,
  escapeHtml,
} from "./ui.js";
import { ModelStore } from "./registry.js";
import { forward } from "./nn.js";
import {
  drawStrokesOnContext,
  drawFeatureBlock,
  preprocessStrokes,
  mixRgb,
  PAD_STROKE_WIDTH,
} from "./preprocess.js";
import { DrawingPad } from "./drawing-pad.js";
import { NetworkView } from "./network-view.js";
import { WeightsPanel } from "./weights.js";
import { ReplayController } from "./replay.js";
import { EvaluationPanel } from "./evaluation.js";
import { DemoController } from "./demo.js";
import { DEMO_TRACKS } from "./demo-tracks.js";

/* ------------------------------------------------------------- DOM refs */

const dom = {
  body: document.body,
  pageTitle: $("pageTitle"),
  titleAccent: $("titleAccent"),
  brandArch: $("brandArch"),
  brandSr: $("brandSr"),
  modeSwitch: $("modeSwitch"),
  groupDigits: $("groupDigits"),
  groupAlphabet: $("groupAlphabet"),
  caseWrap: $("caseWrap"),
  caseTabs: $$("#caseSwitch [data-mode]"),
  modeSubtitle: $("modeSubtitle"),
  reuseBtn: $("reuseBtn"),
  modelStatus: $("modelStatus"),
  modelStatusText: $("modelStatusText"),
  mistakeBtn: $("mistakeBtn"),
  nextBtn: $("nextBtn"),
  demoBtn: $("demoBtn"),
  demoGlyph: $("demoGlyph"),
  demoLabel: $("demoLabel"),
  fsBtn: $("fsBtn"),
  fsLabel: $("fsLabel"),

  padFrame: $("padFrame"),
  padCanvas: $("padCanvas"),
  padEmpty: $("padEmpty"),
  padEmptyTitle: $("padEmptyTitle"),
  padEmptyHint: $("padEmptyHint"),
  trueTag: $("trueTag"),
  trueTagValue: $("trueTagValue"),
  callTag: $("callTag"),
  callTagValue: $("callTagValue"),
  padMode: $("padMode"),
  undoBtn: $("undoBtn"),
  clearBtn: $("clearBtn"),
  miniGrid: $("miniGrid"),
  inputModeLabel: $("inputModeLabel"),
  inputNote: $("inputNote"),
  inkMeta: $("inkMeta"),

  networkViewBtns: $$("#networkViewSwitch [data-view]"),
  activeLine: $("activeLine"),
  diagramScroll: $("diagramScroll"),
  networkCanvas: $("networkCanvas"),
  scrollHint: $("scrollHint"),
  networkZoom: $("networkZoom"),
  zoomOutBtn: $("zoomOutBtn"),
  zoomInBtn: $("zoomInBtn"),
  zoomResetBtn: $("zoomResetBtn"),
  zoomLabel: $("zoomLabel"),
  hoverReadout: $("hoverReadout"),
  diagramCaption: $("diagramCaption"),

  predClassMeta: $("predClassMeta"),
  predDigit: $("predDigit"),
  confValue: $("confValue"),
  marginValue: $("marginValue"),
  uncertaintyBadge: $("uncertaintyBadge"),
  predNote: $("predNote"),
  probListLabel: $("probListLabel"),
  topKMeta: $("topKMeta"),
  probList: $("probList"),
  toggleAllBtn: $("toggleAllBtn"),
  toggleAllLabel: $("toggleAllLabel"),
  topKNote: $("topKNote"),
  livePrediction: $("livePrediction"),
  confusionHint: $("confusionHint"),

  replayBtn: $("replayBtn"),
  analysisToggleBtn: $("analysisToggleBtn"),
  analysisBody: $("analysisBody"),

  myTestsCount: $("myTestsCount"),
  testsStrip: $("testsStrip"),

  scoreLine: $("scoreLine"),
  metaCredit: $("metaCredit"),

  shortcuts: $("shortcuts"),
  shortcutsBtn: $("shortcutsBtn"),
  shortcutsPop: $("shortcutsPop"),

  heatTooltip: $("heatTooltip"),
  cmTooltip: $("cmTooltip"),
  toast: $("toast"),
};

/* ---------------------------------------------------------------- state */

const state = {
  store: null,
  registry: null,
  session: null,
  modeId: null,
  group: "digits",
  lastCase: "upper",
  epoch: 0,
  params: null,
  inference: null,
  input: {
    source: "blank", // blank | sample | drawing | mine | demo
    features: null,
    sampleId: null,
    label: null,
    labelIndex: null,
    mistake: false,
    mistakePos: 0,
    mistakeTotal: 0,
    recordId: null,
    demoLabel: null,
    demoIndex: 0,
  },
  myTests: { digits: [], upper: [], lower: [], mixed: [] },
  nextRecordId: { digits: 1, upper: 1, lower: 1, mixed: 1 },
  ui: {
    loading: false,
    pendingModeId: null,
    requestSeq: 0,
    expandedClasses: false,
    fullNetwork: false,
    reuseStrokes: null,
    analysisOpen: true,
    reducedMotion: false,
    tickHandle: null,
    lastTs: 0,
  },
};

let probRows = [];
let probEmptyEl = null;

/* ----------------------------------------------------------- components */

const pad = new DrawingPad({
  canvas: dom.padCanvas,
  frame: dom.padFrame,
  miniGrid: dom.miniGrid,
  onDrawingStart: () => handleDrawingStart(),
  onInk: (payload) => handlePadInk(payload),
  onDisplayChange: () => updatePadChrome(),
});

const network = new NetworkView({
  canvas: dom.networkCanvas,
  scroll: dom.diagramScroll,
  inspector: $("neuronInspector"),
  hoverReadout: dom.hoverReadout,
  zoomBox: dom.networkZoom,
  zoomLabel: dom.zoomLabel,
  captionEl: dom.diagramCaption,
  onViewModeChange: () => {
    state.ui.fullNetwork = network.viewMode === "full";
    syncNetworkViewUI();
  },
});

const weights = new WeightsPanel();

const evaluation = new EvaluationPanel({
  onSelectSample: (sampleId) => loadSample(sampleId, { reason: "explorer", announce: true }),
  onRandomSample: (sample) => loadSample(sample.id, { reason: "random", announce: true }),
});

const replay = new ReplayController({
  onEpochChange: (epoch) => applyEpoch(epoch),
  onPlayStateChange: (playing) => {
    if (playing) {
      if (demo.active) stopDemo(false);
      ensureTick();
    }
  },
  onNeedTick: () => ensureTick(),
});

const demo = new DemoController({
  getTracks: () => DEMO_TRACKS[state.modeId] || [],
  onStart: (index, track) => handleDemoStart(index, track),
  onUpdate: (strokes, track, index, flags) => handleDemoUpdate(strokes, track, index, flags),
  onStateChange: (active) => updateDemoButton(active),
  onNeedTick: () => ensureTick(),
});

/* ---------------------------------------------------------- animation */

function anyAnimating() {
  if (document.hidden) return false;
  return demo.active || replay.playing || network.needsParticles();
}

function masterTick(ts) {
  state.ui.tickHandle = null;
  if (document.hidden) return;
  if (!state.ui.lastTs) state.ui.lastTs = ts;
  const dt = Math.min(0.05, Math.max(0, (ts - state.ui.lastTs) / 1000));
  state.ui.lastTs = ts;
  let busy = false;
  if (demo.active) {
    demo.onFrame(dt);
    busy = true;
  }
  if (replay.onFrame(dt)) busy = true;
  if (network.onFrame(ts)) busy = true;
  if ((busy || anyAnimating()) && !document.hidden) {
    state.ui.tickHandle = requestAnimationFrame(masterTick);
  }
}

function ensureTick() {
  if (state.ui.tickHandle !== null) return;
  if (document.hidden) return;
  state.ui.lastTs = 0;
  state.ui.tickHandle = requestAnimationFrame(masterTick);
}

function cancelTick() {
  if (state.ui.tickHandle !== null) {
    cancelAnimationFrame(state.ui.tickHandle);
    state.ui.tickHandle = null;
  }
}

/* ----------------------------------------------------------- formatting */

function modelNameForMode(modeId) {
  const entry = state.store && state.store.entries.get(modeId);
  if (!entry) return modeId;
  return entry.case_label ? `${entry.mode_label.toLowerCase()} ${entry.case_label.toLowerCase()}` : entry.mode_label.toLowerCase();
}

function classListText(layers) {
  return layers.join(" → ");
}

function activeLineText(inf) {
  const session = state.session;
  if (!session) return "No model loaded";
  const layers = session.layers;
  const parts = [];
  if (inf) {
    for (let l = 1; l < layers.length - 1; l++) parts.push(`${inf.activeCounts[l]} / ${layers[l]} active`);
  } else {
    for (let l = 1; l < layers.length - 1; l++) parts.push(`0 / ${layers[l]} active`);
  }
  return parts.join(" · ");
}

function probabilityOfTop2(inf) {
  const sorted = inf.sorted;
  if (sorted.length < 2) return "";
  return `Top-2 gap ${formatMargin(inf.top2Gap)}`;
}

function announce(text) {
  if (dom.livePrediction) dom.livePrediction.textContent = text;
}

let toastTimer = null;
function showToast(message, ms = 2800) {
  if (!dom.toast) return;
  dom.toast.textContent = message;
  dom.toast.classList.add("is-visible");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => dom.toast.classList.remove("is-visible"), ms);
}

/* ----------------------------------------------------------- mode identity */

function applyModeIdentity(session) {
  const meta = session.meta;
  const group = meta.group;
  const side = meta.input_side;
  state.group = group;
  dom.body.dataset.group = group;
  dom.body.dataset.mode = session.id;
  setText(dom.titleAccent, group === "digits" ? "digits" : "alphabets");
  document.title = `${meta.title}${meta.case_label ? " · " + meta.case_label : ""} · neural network demo`;
  setText(dom.brandArch, meta.architecture.join(" → "));
  setText(dom.brandSr, `Neural network: ${meta.architecture.join(" to ")}`);
  dom.modeSwitch.style.setProperty("--mode-index", group === "digits" ? "0" : "1");
  const updateTab = (btn, active) => {
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
    btn.tabIndex = active ? 0 : -1;
  };
  updateTab(dom.groupDigits, group === "digits");
  updateTab(dom.groupAlphabet, group === "alphabet");
  const isAlphabet = group === "alphabet";
  dom.caseWrap.classList.toggle("is-open", isAlphabet);
  dom.caseWrap.setAttribute("aria-hidden", isAlphabet ? "false" : "true");
  dom.caseWrap.inert = !isAlphabet;
  dom.caseTabs.forEach((btn) => {
    const active = btn.dataset.mode === session.id;
    updateTab(btn, active);
  });
  const casePart = meta.case_label ? ` · ${meta.case_label} ${meta.case_range}` : "";
  dom.modeSubtitle.innerHTML = `${escapeHtml(meta.subtitle)} · <strong>${meta.class_count} output classes</strong>${casePart} · ${side} × ${side} input`;
  setText(dom.padEmptyTitle, meta.subtitle);
  setText(dom.padEmptyHint, "or press N for a sample");
  setText(dom.predClassMeta, `Softmax · ${meta.class_count} classes`);
  setText(dom.inputModeLabel, `${side} × ${side} input`);
  // Contextual similarity / uncertainty hint
  const hints = {
    digits: "Softmax confidence is not guaranteed correctness. Visually similar digits (3/8, 4/9, 5/6, 1/7, 0/6) can be confused — check the top-2 margin and held-out examples.",
    upper: "Visually similar letterforms such as O/C/D/Q, I/T/J/L, E/F, U/V/W, P/R, M/N/W are easily confused. Softmax confidence is a model score, not proof.",
    lower: "Lowercase confusions are common: i/l, g/q, c/e, u/v, a/o, n/h. Check the top-2 margin and held-out examples; confidence is not guaranteed correctness.",
    mixed: "Case is hard: visually identical shapes such as O/o, C/c, S/s, U/u, V/v, X/x, P/p, W/w can only be separated with context — this single-glyph model may pick either case. Softmax confidence is not truth.",
  };
  setText(dom.confusionHint, hints[session.id] || hints[session.meta.group]);
  // Footer
  const ev = session.evaluation;
  const errors = ev.samples - Math.round(ev.accuracy * ev.samples);
  const noun = group === "digits" ? "digits" : "letters";
  dom.scoreLine.innerHTML =
    `<strong>${formatPercent(ev.accuracy, 2)}%</strong> on ${formatCount(ev.samples)} held-out ${noun}` +
    `<span class="meta-sep">·</span><span>${formatCount(errors)} misclassified</span>`;
  const credits = {
    digits: "UCI digits · 8 × 8 → 12 × 12 bicubic · float64",
    upper: "EMNIST ByClass uppercase A–Z · 20 × 20 · float64",
    lower: "EMNIST ByClass lowercase a–z · 20 × 20 · float64",
    mixed: "EMNIST ByClass letters A–Z + a–z · 20 × 20 · float64",
  };
  setText(dom.metaCredit, credits[session.id] || meta.dataset);
  syncNetworkViewUI();
}

function syncNetworkViewUI() {
  const mode = network.viewMode;
  const full = mode === "full";
  dom.networkViewBtns.forEach((btn) => {
    const active = btn.dataset.view === mode;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
    btn.tabIndex = active ? 0 : -1;
  });
  dom.diagramScroll.setAttribute(
    "aria-label",
    full
      ? "Full network diagram. Drag to pan, use the mouse wheel or zoom buttons to zoom, hover a neuron to inspect it. On small screens scroll horizontally."
      : "Focused network diagram. Hover a neuron to inspect it. On small screens scroll horizontally."
  );
  dom.scrollHint.textContent = full ? "zoom / pan" : "scroll →";
}

/* ------------------------------------------------------------ loading UI */

function setLoading(loading, modeId) {
  state.ui.loading = loading;
  state.ui.pendingModeId = loading ? modeId : null;
  dom.modelStatus.classList.toggle("is-loading", loading);
  dom.modelStatus.classList.toggle("is-ready", !loading && !!state.session);
  dom.modelStatus.classList.toggle("is-error", false);
  setText(dom.modelStatusText, loading ? `Loading ${modeId}` : "Model ready");
  const disable = loading;
  [dom.mistakeBtn, dom.nextBtn, dom.demoBtn, dom.undoBtn, dom.clearBtn].forEach((b) => {
    if (b) b.disabled = disable;
  });
  dom.replayBtn.disabled = disable;
  if (!loading) dom.reuseBtn.disabled = false;
}

function setModelError(message) {
  state.ui.loading = false;
  dom.modelStatus.classList.remove("is-loading", "is-ready");
  dom.modelStatus.classList.add("is-error");
  setText(dom.modelStatusText, "Model unavailable");
  setText(dom.modeSubtitle, message);
  setText(dom.padEmptyTitle, "Cannot load the model");
  setText(dom.padEmptyHint, "Serve this folder over HTTP and reload");
  dom.padEmpty.hidden = false;
  setText(dom.padMode, "Offline file?");
  setText(dom.predNote, message);
  [dom.mistakeBtn, dom.nextBtn, dom.demoBtn, dom.undoBtn, dom.clearBtn, dom.replayBtn].forEach((b) => {
    if (b) b.disabled = true;
  });
  showToast(message, 6000);
}

/* -------------------------------------------------------------- prediction */

function buildProbRows(session) {
  dom.probList.textContent = "";
  probRows = [];
  for (let c = 0; c < session.classCount; c++) {
    const el = document.createElement("div");
    el.className = "prob-row";
    el.setAttribute("role", "listitem");
    const rankEl = document.createElement("span");
    rankEl.className = "prob-rank";
    const digitEl = document.createElement("span");
    digitEl.className = "prob-digit" + (isLowercaseLabel(session.classes[c]) ? " is-lowercase" : "");
    digitEl.textContent = session.classes[c];
    const track = document.createElement("span");
    track.className = "prob-track";
    const fill = document.createElement("span");
    fill.className = "prob-fill";
    fill.style.width = "0%";
    track.appendChild(fill);
    const val = document.createElement("span");
    val.className = "prob-val";
    val.textContent = "—";
    el.appendChild(rankEl);
    el.appendChild(digitEl);
    el.appendChild(track);
    el.appendChild(val);
    dom.probList.appendChild(el);
    probRows.push({ el, rankEl, digitEl, fill, val, index: c });
  }
  probEmptyEl = document.createElement("div");
  probEmptyEl.className = "prob-empty micro-note";
  probEmptyEl.textContent = "No prediction yet.";
  dom.probList.appendChild(probEmptyEl);
}

function updateProbList() {
  const s = state.session;
  const inf = state.inference;
  if (!s || !probRows.length) return;
  if (!inf) {
    probRows.forEach((r) => {
      r.el.hidden = true;
      r.el.classList.remove("is-winner");
    });
    if (probEmptyEl) {
      probEmptyEl.hidden = false;
      probEmptyEl.textContent = state.ui.loading ? "Loading model…" : `Draw a ${s.meta.group === "digits" ? "digit" : "letter"} or load a sample to see class probabilities.`;
      // keep the empty hint at the top
      probEmptyEl.style.order = "-1";
    }
    setText(dom.probListLabel, `Top ${Math.min(5, s.classCount)} predictions`);
    setText(dom.topKMeta, "softmax probabilities");
    dom.toggleAllBtn.hidden = true;
    setText(dom.toggleAllLabel, `View all ${s.classCount} classes`);
    dom.toggleAllBtn.setAttribute("aria-expanded", "false");
    setText(dom.topKNote, `Top ${Math.min(5, s.classCount)} by probability`);
    return;
  }
  if (probEmptyEl) probEmptyEl.hidden = true;
  const showAll = state.ui.expandedClasses;
  const topN = Math.min(5, s.classCount);
  const visibleCount = showAll ? s.classCount : topN;
  const ranks = new Array(s.classCount);
  inf.sorted.forEach((c, i) => { ranks[c] = i; });
  for (let c = 0; c < s.classCount; c++) {
    const row = probRows[c];
    const rank = ranks[c];
    const p = inf.probs[c];
    row.el.style.order = String(rank);
    row.el.hidden = rank >= visibleCount;
    row.rankEl.textContent = String(rank + 1).padStart(2, "0");
    row.el.classList.toggle("is-winner", c === inf.pred);
    row.fill.style.width = `${(p * 100).toFixed(2)}%`;
    row.val.textContent = formatProb(p);
    row.el.setAttribute("aria-label", `${s.classes[c]}: ${formatProb(p)} probability, rank ${rank + 1}`);
  }
  setText(dom.probListLabel, showAll ? `All ${s.classCount} classes` : `Top ${topN} predictions`);
  setText(dom.topKMeta, "probability · softmax");
  dom.toggleAllBtn.hidden = s.classCount <= topN;
  dom.toggleAllLabel.textContent = showAll ? `Show top ${topN} only` : `View all ${s.classCount} classes`;
  dom.toggleAllBtn.setAttribute("aria-expanded", showAll ? "true" : "false");
  dom.probList.classList.toggle("is-expanded", showAll);
  setText(dom.topKNote, showAll ? `All ${s.classCount} classes · ordered by probability` : `Top ${topN} by probability`);
}

function predictionNote() {
  const s = state.session;
  const inf = state.inference;
  const inp = state.input;
  const epochNote = s && state.epoch !== s.finalEpoch ? ` · epoch ${state.epoch} checkpoint` : "";
  if (!inf) {
    if (inp.source === "drawing") return { text: "Keep drawing — no ink yet." + epochNote, cls: "readout-note" };
    if (inp.source === "demo") return { text: "Pre-recorded stroke path" + epochNote, cls: "readout-note" };
    return { text: `Draw a ${s && s.meta.group === "alphabet" ? "letter" : "digit"} or load a sample.`, cls: "readout-note" };
  }
  if (inp.source === "sample") {
    const correct = inf.pred === inp.labelIndex;
    const label = inp.mistake ? "Misclassified example" : "Held-out test sample";
    return {
      text: `${label} · true ${inp.label} · ${correct ? "correct" : "incorrect"}${epochNote}`,
      cls: correct ? "readout-note" : "readout-note is-error",
    };
  }
  if (inp.source === "drawing") return { text: `Your drawing · live prediction${epochNote}`, cls: "readout-note" };
  if (inp.source === "mine") return { text: `From My Tests · saved drawing${epochNote}`, cls: "readout-note" };
  if (inp.source === "demo") return { text: `Pre-recorded demo path${epochNote}`, cls: "readout-note" };
  return { text: `Live prediction${epochNote}`, cls: "readout-note" };
}

function renderEmptyPrediction(noteOverride = null) {
  state.inference = null;
  if (dom.predDigit) {
    dom.predDigit.textContent = "–";
    dom.predDigit.classList.add("is-empty");
    dom.predDigit.classList.remove("is-wide");
  }
  setText(dom.confValue, "—");
  setText(dom.marginValue, "Top-2 gap —");
  dom.uncertaintyBadge.hidden = true;
  const note = predictionNote();
  setText(dom.predNote, noteOverride || note.text);
  dom.predNote.className = "readout-note";
  setText(dom.activeLine, activeLineText(null));
  updateProbList();
  updatePadChrome();
}

function renderInference(reason, opts = {}) {
  const s = state.session;
  const inf = state.inference;
  const { announce: shouldAnnounce = false, updateWeights = true } = opts;
  if (!s) {
    renderEmptyPrediction("Loading model…");
    return;
  }
  if (!inf) {
    renderEmptyPrediction();
    network.setData({ params: state.params, inference: null, epoch: state.epoch });
    if (updateWeights) weights.setInference(null);
    return;
  }
  const label = s.classes[inf.pred];
  dom.predDigit.textContent = label;
  dom.predDigit.classList.remove("is-empty");
  dom.predDigit.classList.toggle("is-wide", ["W", "M", "m", "w"].includes(label));
  setText(dom.confValue, formatConfidence(inf.confidence));
  setText(dom.marginValue, probabilityOfTop2(inf));
  dom.uncertaintyBadge.hidden = !(inf.confidence < 0.6 || inf.top2Gap < 0.15);
  dom.uncertaintyBadge.title = `Softmax confidence ${formatConfidence(inf.confidence)}; top-2 margin ${formatMargin(inf.top2Gap)}. Low confidence or a narrow margin means the model is ambiguous — it is not guaranteed correctness.`;
  setText(dom.activeLine, activeLineText(inf));
  updateProbList();
  const note = predictionNote();
  setText(dom.predNote, note.text);
  dom.predNote.className = note.cls;
  // Tags for dataset samples
  const isSample = state.input.source === "sample";
  dom.trueTag.hidden = !isSample;
  if (isSample) setText(dom.trueTagValue, state.input.label);
  const wrong = isSample && inf.pred !== state.input.labelIndex;
  dom.callTag.hidden = !wrong;
  if (wrong) setText(dom.callTagValue, label);
  network.setData({ params: state.params, inference: inf, epoch: state.epoch });
  if (updateWeights) weights.setInference(inf);
  if (network.needsParticles()) ensureTick();
  updatePadChrome();
  if (shouldAnnounce) announceFor(reason);
}

function announceFor(reason) {
  const s = state.session;
  const inf = state.inference;
  if (!s || !inf) return;
  const pred = s.classes[inf.pred];
  const conf = formatConfidence(inf.confidence);
  const epochNote = state.epoch !== s.finalEpoch ? ` Using epoch ${state.epoch} checkpoint.` : "";
  const inp = state.input;
  if (inp.source === "sample") {
    const correct = inf.pred === inp.labelIndex;
    if (reason === "mistake") {
      announce(`Misclassified sample ${inp.mistakePos + 1} of ${inp.mistakeTotal}. True label ${inp.label}. Predicted ${pred} with ${conf} confidence.${epochNote}`);
    } else if (reason === "explorer") {
      announce(`Loaded held-out sample, true label ${inp.label}. Predicted ${pred} with ${conf} confidence. ${correct ? "Correct." : "Incorrect."}${epochNote}`);
    } else {
      announce(`Held-out sample, true label ${inp.label}. Predicted ${pred} with ${conf} confidence. ${correct ? "Correct." : "Incorrect."}${epochNote}`);
    }
    return;
  }
  if (inp.source === "demo") return;
  if (reason === "undo") {
    announce(`Stroke undone. Prediction: ${pred}. Confidence ${conf}.${epochNote}`);
  } else if (reason === "mine") {
    announce(`Saved drawing loaded. Predicted ${pred} with ${conf} confidence.${epochNote}`);
  } else if (reason === "reuse") {
    announce(`Previous drawing reused. Predicted ${pred} with ${conf} confidence.${epochNote}`);
  } else {
    announce(`Prediction: ${pred}. Confidence ${conf}. Top-2 gap ${(inf.top2Gap * 100).toFixed(1)} points.${epochNote}`);
  }
}

/* ------------------------------------------------------------- input chrome */

function sourceLabel() {
  if (state.ui.loading) return "Loading…";
  if (!state.session) return "Waiting";
  const src = state.input.source;
  if (src === "sample") return state.input.mistake ? "Misclassified" : "Held-out sample";
  if (src === "drawing") return "Your drawing";
  if (src === "mine") return "My tests";
  if (src === "demo") return demo.active ? "Live demo" : "Demo drawing";
  return "Waiting for ink";
}

function updatePadChrome() {
  const s = state.session;
  const loading = state.ui.loading;
  if (!dom.padEmpty) return;
  dom.padEmpty.hidden = pad.displayMode !== "blank";
  dom.padFrame.classList.toggle("is-sample", pad.displayMode === "sample");
  dom.undoBtn.disabled = loading || !(pad.displayMode === "draw" && pad.strokes.length > 0 && state.input.source !== "demo");
  dom.clearBtn.disabled = loading;
  setText(dom.padMode, sourceLabel());
  if (!s) {
    setText(dom.inputModeLabel, "—");
    setText(dom.inputNote, loading ? "loading model assets…" : "—");
    setText(dom.inkMeta, loading ? "loading…" : "no model");
    dom.padCanvas.setAttribute("aria-label", loading ? "Drawing pad while the model loads." : "Drawing pad.");
    return;
  }
  const side = s.side;
  const pixels = side * side;
  setText(dom.inputModeLabel, `${side} × ${side} input`);
  const src = state.input.source;
  if (loading) {
    setText(dom.inputNote, "loading model assets…");
    setText(dom.inkMeta, "loading…");
  } else if (src === "sample") {
    setText(dom.inputNote, state.input.mistake ? `misclassified · ${pixels} px` : `held-out · ${pixels} pixels`);
    setText(dom.inkMeta, state.input.mistake
      ? `mistake ${pad3(state.input.mistakePos + 1)}/${pad3(state.input.mistakeTotal)}`
      : `sample ${pad3(state.input.sampleId + 1)}/${pad3(s.samples.length)}`);
  } else if (src === "drawing") {
    setText(dom.inputNote, `${pixels} pixels · normalized 0–1`);
    setText(dom.inkMeta, "your ink");
  } else if (src === "mine") {
    setText(dom.inputNote, `saved drawing · ${pixels} pixels`);
    setText(dom.inkMeta, `saved #${pad2(state.input.recordId)}`);
  } else if (src === "demo") {
    const total = (DEMO_TRACKS[state.modeId] || []).length;
    setText(dom.inputNote, `stroke path · ${side} × ${side}`);
    setText(dom.inkMeta, `demo ${(demo.index % Math.max(1, total)) + 1} / ${total}`);
  } else {
    setText(dom.inputNote, `${pixels} pixels · normalized 0–1`);
    setText(dom.inkMeta, "no input yet");
  }
  let aria;
  if (loading) aria = "Drawing pad while the model loads.";
  else if (src === "sample") aria = `Drawing pad showing held-out test sample ${state.input.sampleId + 1} of ${s.samples.length}; true label ${state.input.label}.`;
  else if (src === "drawing") aria = `Drawing pad with your ${s.meta.group === "digits" ? "digit" : "letter"} strokes. Keep drawing or press C to clear.`;
  else if (src === "mine") aria = `Drawing pad showing a saved drawing from My Tests${state.inference ? `, predicted ${s.classes[state.inference.pred]}` : ""}.`;
  else if (src === "demo") aria = "Drawing pad replaying a pre-recorded demo stroke path.";
  else aria = `Drawing pad. Draw a ${s.meta.group === "digits" ? "digit" : "letter"} with a mouse, pen or finger.`;
  dom.padCanvas.setAttribute("aria-label", aria);
}

/* ---------------------------------------------------------- epoch handling */

function applyEpoch(epoch) {
  const s = state.session;
  if (!s) return;
  state.epoch = epoch;
  state.params = s.getParams(epoch);
  state.inference = state.input.features ? forward(state.params, state.input.features, s.layers) : null;
  renderInference("epoch", { announce: false, updateWeights: false });
  weights.setEpoch(epoch, state.params, state.inference);
  if (state.inference && network.needsParticles()) ensureTick();
}

/* ------------------------------------------------------------- input actions */

function handleDrawingStart() {
  if (state.ui.loading || !state.session) return;
  if (demo.active) stopDemo(false);
  if (replay.playing) replay.stop();
  state.input = {
    source: "drawing",
    features: null,
    sampleId: null,
    label: null,
    labelIndex: null,
    mistake: false,
    mistakePos: 0,
    mistakeTotal: 0,
    recordId: null,
    demoLabel: null,
    demoIndex: 0,
  };
  state.inference = null;
  dom.trueTag.hidden = true;
  dom.callTag.hidden = true;
  dom.padEmpty.hidden = true;
  dom.reuseBtn.hidden = true;
  state.ui.reuseStrokes = null;
  state.ui.expandedClasses = false;
  evaluation.setActiveSample(null);
  uiCurrentRecordChanged();
  pad.setEditable(true);
  updatePadChrome();
}

function handlePadInk({ commit, pre, features }) {
  if (state.ui.loading || !state.session) return;
  const s = state.session;
  state.input.source = "drawing";
  state.input.features = pre.empty ? null : features;
  pad.setEditable(true);
  pad.updateMini(features);
  state.inference = pre.empty ? null : forward(state.params, features, s.layers);
  renderInference(commit ? "draw-commit" : "live", { announce: commit });
}

function pickInitialSample(session) {
  if (session.id === "digits" && session.sampleById.has(13)) return 13;
  // Prefer a clear, high-confidence correctly classified held-out example.
  for (const id of session.explorer.correct_ids) {
    const sample = session.sampleById.get(id);
    if (sample && sample.correct && sample.confidence >= 0.9) return id;
  }
  if (session.explorer.correct_ids.length) return session.explorer.correct_ids[0];
  return session.samples.length ? session.samples[0].id : null;
}

function loadSample(sampleId, opts = {}) {
  if (state.ui.loading || !state.session) return null;
  const s = state.session;
  const sample = s.sampleById.get(sampleId);
  if (!sample) return null;
  if (demo.active) stopDemo(false);
  const features = s.getFeatures(sample);
  state.input = {
    source: "sample",
    features,
    sampleId: sample.id,
    label: sample.label,
    labelIndex: sample.label_index,
    mistake: !!opts.mistake,
    mistakePos: opts.mistakePos || 0,
    mistakeTotal: opts.mistakeTotal || 0,
    recordId: null,
    demoLabel: null,
    demoIndex: 0,
  };
  state.ui.currentRecordId = null;
  pad.setEditable(false);
  pad.loadSample(features, { labelIndex: sample.label_index });
  dom.trueTag.hidden = false;
  setText(dom.trueTagValue, sample.label);
  dom.padEmpty.hidden = true;
  evaluation.setActiveSample(sample.id, "test");
  renderMyTests();
  state.inference = forward(state.params, features, s.layers);
  renderInference(opts.reason || "load", { announce: opts.announce !== false });
  return sample;
}

function nextSample() {
  if (state.ui.loading || !state.session) return;
  const activeId = state.input.source === "sample" ? state.input.sampleId : null;
  let sample = evaluation.pickNextSample(activeId);
  if (!sample) {
    // If the active filter is empty, fall back to all samples.
    evaluation.filter = { kind: "all", char: null, cell: null };
    evaluation._applyFilters();
    sample = evaluation.pickNextSample(null);
  }
  if (!sample) {
    announce("No explorer samples available.");
    return;
  }
  loadSample(sample.id, { reason: "next", announce: true });
}

function loadMistake() {
  if (state.ui.loading || !state.session) return;
  const mis = state.session.explorer.misclassified_ids;
  if (!mis.length) {
    announce("No misclassified embedded samples for this mode.");
    return;
  }
  let next = 0;
  if (state.input.source === "sample" && state.input.mistake) {
    const pos = mis.indexOf(state.input.sampleId);
    next = pos >= 0 ? (pos + 1) % mis.length : 0;
  }
  loadSample(mis[next], {
    reason: "mistake",
    mistake: true,
    mistakePos: next,
    mistakeTotal: mis.length,
    announce: true,
  });
}

function uiCurrentRecordChanged() {
  renderMyTests();
}

function undoCurrent() {
  if (state.ui.loading || !state.session || demo.active) return;
  if (pad.displayMode !== "draw" || pad.strokes.length === 0) return;
  if (state.input.source === "demo") return;
  const wasMine = state.input.source === "mine";
  const res = pad.undoStroke();
  if (!res) return;
  if (wasMine) state.ui.currentRecordId = null;
  state.input.source = "drawing";
  state.input.sampleId = null;
  state.input.label = null;
  state.input.labelIndex = null;
  state.input.mistake = false;
  state.input.recordId = null;
  state.input.demoLabel = null;
  pad.setEditable(true);
  dom.padEmpty.hidden = true;
  dom.trueTag.hidden = true;
  dom.callTag.hidden = true;
  evaluation.setActiveSample(null);
  renderMyTests();
  if (res.empty) {
    state.input.features = null;
    state.inference = null;
    pad.updateMini(null);
    renderEmptyPrediction("Stroke removed. Canvas is empty — draw again.");
    network.setData({ params: state.params, inference: null, epoch: state.epoch });
    weights.setInference(null);
    announce("Last stroke undone. Canvas is empty.");
  } else {
    state.input.features = res.features;
    pad.updateMini(res.features);
    state.inference = forward(state.params, res.features, state.session.layers);
    renderInference("undo", { announce: true });
  }
  updatePadChrome();
}

function createThumbnailDataUrl(strokes, features, side) {
  const size = 112;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#060606";
  ctx.fillRect(0, 0, size, size);
  if (strokes && strokes.length) {
    drawStrokesOnContext(ctx, strokes, size / 320, size / 320, "#f2efe8", PAD_STROKE_WIDTH, false);
  } else if (features) {
    drawFeatureBlock(ctx, features, side, size, size, { fill: 0.84, base: [8, 8, 7] });
  }
  try {
    return canvas.toDataURL("image/png");
  } catch (_) {
    return "";
  }
}

function clearCurrentInput() {
  if (state.ui.loading || !state.session) return;
  if (demo.active) stopDemo(false);
  if (replay.playing) replay.stop();
  const s = state.session;
  const modeId = state.modeId;
  let saved = null;
  if (state.input.source === "drawing" && pad.displayMode === "draw" && pad.strokes.length > 0) {
    const pre = pad.preprocessCurrent();
    if (!pre.empty) {
      const inf = forward(state.params, pre.features, s.layers);
      const record = {
        id: state.nextRecordId[modeId]++,
        mode: modeId,
        pred: inf.pred,
        predLabel: s.classes[inf.pred],
        confidence: inf.confidence,
        features: Array.from(pre.features),
        strokes: pad.cloneStrokes(),
        thumb: createThumbnailDataUrl(pad.strokes, pre.features, s.side),
      };
      const list = state.myTests[modeId];
      list.unshift(record);
      if (list.length > 6) list.length = 6;
      saved = record;
    }
  }
  pad.resetBlank();
  state.input = {
    source: "blank",
    features: null,
    sampleId: null,
    label: null,
    labelIndex: null,
    mistake: false,
    mistakePos: 0,
    mistakeTotal: 0,
    recordId: null,
    demoLabel: null,
    demoIndex: 0,
  };
  state.ui.currentRecordId = null;
  state.ui.reuseStrokes = null;
  dom.reuseBtn.hidden = true;
  dom.trueTag.hidden = true;
  dom.callTag.hidden = true;
  evaluation.setActiveSample(null);
  renderMyTests();
  renderEmptyPrediction();
  network.setData({ params: state.params, inference: null, epoch: state.epoch });
  weights.setInference(null);
  updatePadChrome();
  announce(
    saved
      ? `Canvas cleared. Saved drawing to My Tests: predicted ${saved.predLabel} with ${formatConfidence(saved.confidence)} confidence.`
      : "Canvas cleared. Draw a glyph or press N for a held-out sample."
  );
}

/* --------------------------------------------------------------- My Tests */

function renderMyTests() {
  if (!state.session) return;
  const modeId = state.modeId;
  const records = state.myTests[modeId] || [];
  setText(dom.myTestsCount, `${records.length} / 6`);
  dom.testsStrip.textContent = "";
  records.forEach((rec, index) => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "test-card" + (state.input.source === "mine" && state.ui.currentRecordId === rec.id ? " is-active" : "");
    card.dataset.id = String(rec.id);
    card.title = "Reload this drawing";
    card.setAttribute(
      "aria-label",
      `Saved drawing ${index + 1}: predicted ${rec.predLabel} with ${formatConfidence(rec.confidence)} confidence. Reload this drawing.`
    );
    const img = document.createElement("img");
    img.className = "test-thumb";
    img.width = 44;
    img.height = 44;
    img.alt = "";
    img.draggable = false;
    if (rec.thumb) img.src = rec.thumb;
    const copy = document.createElement("span");
    copy.className = "test-card-copy";
    const predLine = document.createElement("span");
    predLine.className = "test-card-pred";
    predLine.innerHTML = `<span class="arrow" aria-hidden="true">→</span><span class="pred">${escapeHtml(rec.predLabel)}</span>`;
    const conf = document.createElement("span");
    conf.className = "test-card-conf";
    conf.textContent = `${formatConfidence(rec.confidence)} · #${pad2(rec.id)}`;
    copy.appendChild(predLine);
    copy.appendChild(conf);
    card.appendChild(img);
    card.appendChild(copy);
    card.addEventListener("click", () => loadSavedDrawing(rec.id));
    dom.testsStrip.appendChild(card);
  });
  const emptySlots = 6 - records.length;
  for (let i = 0; i < emptySlots; i++) {
    const slot = document.createElement("span");
    slot.className = "test-slot";
    slot.setAttribute("aria-hidden", "true");
    slot.textContent = pad2(records.length + i + 1);
    dom.testsStrip.appendChild(slot);
  }
}

function loadSavedDrawing(id) {
  if (state.ui.loading || !state.session) return;
  const s = state.session;
  const rec = (state.myTests[state.modeId] || []).find((r) => r.id === id);
  if (!rec) return;
  if (demo.active) stopDemo(false);
  if (replay.playing) replay.stop();
  evaluation.setActiveSample(null);
  dom.trueTag.hidden = true;
  dom.callTag.hidden = true;
  dom.reuseBtn.hidden = true;
  state.ui.reuseStrokes = null;
  state.input = {
    source: "mine",
    features: Float64Array.from(rec.features),
    sampleId: null,
    label: null,
    labelIndex: null,
    mistake: false,
    mistakePos: 0,
    mistakeTotal: 0,
    recordId: rec.id,
    demoLabel: null,
    demoIndex: 0,
  };
  state.ui.currentRecordId = rec.id;
  state.ui.expandedClasses = false;
  pad.setEditable(false);
  pad.loadStrokes(rec.strokes, false);
  pad.updateMini(state.input.features);
  dom.padEmpty.hidden = true;
  state.inference = forward(state.params, state.input.features, s.layers);
  renderMyTests();
  renderInference("mine", { announce: true });
}

/* ------------------------------------------------------------------ demo */

function updateDemoButton(active) {
  dom.demoBtn.setAttribute("aria-pressed", active ? "true" : "false");
  dom.demoBtn.classList.toggle("is-active", active);
  setText(dom.demoLabel, active ? "Stop demo" : "Play demo");
  setText(dom.demoGlyph, active ? "\u25A0" : "\u25B7");
  dom.demoBtn.title = active ? "Stop the pre-recorded demo" : "Animate pre-recorded stroke paths for this mode";
}

function handleDemoStart(index, track) {
  state.input = {
    source: "demo",
    features: null,
    sampleId: null,
    label: null,
    labelIndex: null,
    mistake: false,
    mistakePos: 0,
    mistakeTotal: 0,
    recordId: null,
    demoLabel: track.label,
    demoIndex: index,
  };
  state.inference = null;
  state.ui.currentRecordId = null;
  dom.trueTag.hidden = true;
  dom.callTag.hidden = true;
  dom.padEmpty.hidden = true;
  evaluation.setActiveSample(null);
  pad.displayMode = "draw";
  pad.sampleFeatures = null;
  pad.strokes = [];
  pad.isEditable = false;
  pad.updateMini(null);
  pad._emitDisplayChange("demo");
  renderEmptyPrediction("Pre-recorded demo path · starting…");
  network.setData({ params: state.params, inference: null, epoch: state.epoch });
  weights.setInference(null);
}

function handleDemoUpdate(strokes, track, index, flags) {
  if (state.ui.loading || !state.session) return;
  const s = state.session;
  const clone = strokes.map((st) => st.map((p) => ({ x: p.x, y: p.y })));
  pad.displayMode = "draw";
  pad.sampleFeatures = null;
  pad.strokes = clone;
  pad.isEditable = false;
  pad.redraw();
  state.input.source = "demo";
  state.input.demoLabel = track.label;
  state.input.demoIndex = index;
  if (flags.begin || flags.live || flags.complete) {
    const pre = pad.preprocessCurrent();
    state.input.features = pre.empty ? null : pre.features;
    pad.updateMini(pre.features);
    state.inference = pre.empty ? null : forward(state.params, pre.features, s.layers);
    renderInference(flags.complete ? "demo-complete" : "demo-live", { announce: false });
  }
}

function startDemo() {
  if (state.ui.loading || !state.session || demo.active) return;
  const tracks = DEMO_TRACKS[state.modeId] || [];
  if (!tracks.length) {
    showToast("No demo paths for this mode.");
    return;
  }
  if (replay.playing) replay.stop();
  demo.start();
}

function stopDemo(finalize = true) {
  const wasActive = demo.active;
  if (wasActive) demo.stop();
  if (!finalize || !wasActive || state.input.source !== "demo") return;
  if (!state.session) return;
  if (pad.strokes.length > 0) {
    const pre = pad.preprocessCurrent();
    state.input.features = pre.empty ? null : pre.features;
    pad.updateMini(pre.features);
    state.inference = pre.empty ? null : forward(state.params, pre.features, state.session.layers);
    renderInference("demo-stop", { announce: false });
  } else {
    pad.resetBlank();
    state.input = { ...state.input, source: "blank", features: null, demoLabel: null };
    renderEmptyPrediction();
    network.setData({ params: state.params, inference: null, epoch: state.epoch });
    weights.setInference(null);
    updatePadChrome();
  }
}

function toggleDemo() {
  if (demo.active) stopDemo(true);
  else startDemo();
}

/* ----------------------------------------------------------- mode switching */

async function activateMode(modeId, { initial = false } = {}) {
  if (!state.store) return;
  if (!initial && state.session && state.modeId === modeId) return;
  if (state.ui.loading && state.ui.pendingModeId === modeId) return;
  let snapshot = null;
  if (!initial && state.session && state.input.source === "drawing" && pad.displayMode === "draw" && pad.strokes.length > 0) {
    snapshot = pad.cloneStrokes();
  }
  if (demo.active) stopDemo(false);
  replay.stop(false);
  const seq = ++state.ui.requestSeq;
  state.ui.reuseStrokes = snapshot;
  state.session = null;
  state.params = null;
  state.inference = null;
  state.epoch = 0;
  state.input = {
    source: "blank",
    features: null,
    sampleId: null,
    label: null,
    labelIndex: null,
    mistake: false,
    mistakePos: 0,
    mistakeTotal: 0,
    recordId: null,
    demoLabel: null,
    demoIndex: 0,
  };
  state.ui.currentRecordId = null;
  state.ui.expandedClasses = false;
  dom.reuseBtn.hidden = true;
  dom.trueTag.hidden = true;
  dom.callTag.hidden = true;
  dom.padEmpty.hidden = false;
  setText(dom.padEmptyTitle, "Loading model…");
  setText(dom.padEmptyHint, `fetching ${modeId} weights`);
  setText(dom.padMode, "Loading…");
  announce("");
  setLoading(true, modeId);
  network.clear();
  pad.resetBlank();
  buildProbRowsEmpty();
  renderEmptyPrediction("Loading model…");
  network.clear();
  evaluation.setActiveSample(null);

  let session;
  try {
    session = await state.store.loadSession(modeId);
  } catch (err) {
    if (seq !== state.ui.requestSeq) return;
    console.error(err);
    setModelError("Model load failed. Serve this folder over HTTP (python -m http.server) and reload.");
    return;
  }
  if (seq !== state.ui.requestSeq) return;
  await activateLoadedSession(session, { initial });
}

function buildProbRowsEmpty() {
  // Clear stale probability rows while a new model loads.
  dom.probList.textContent = "";
  probRows = [];
  probEmptyEl = null;
}

async function activateLoadedSession(session, { initial }) {
  state.session = session;
  state.modeId = session.id;
  state.group = session.meta.group;
  if (session.meta.group === "alphabet") state.lastCase = session.id;
  state.epoch = session.finalEpoch;
  state.params = session.topParams;
  state.inference = null;
  state.ui.expandedClasses = false;
  state.ui.fullNetwork = false;
  network.setViewMode("focused");
  setLoading(false);
  pad.setGrid(session.side, session.meta.preprocess.target_extent ?? session.side - 2);
  applyModeIdentity(session);
  buildProbRows(session);
  network.resize();
  network.setSession(session);
  replay.setSession(session);
  weights.setSession(session);
  weights.setEpoch(state.epoch, state.params, null);
  evaluation.setSession(session);
  syncNetworkViewUI();
  dom.reuseBtn.hidden = !(state.ui.reuseStrokes && !initial);
  dom.reuseBtn.disabled = false;
  state.ui.currentRecordId = null;
  renderMyTests();
  const initialId = pickInitialSample(session);
  if (initialId !== null) {
    loadSample(initialId, { reason: "initial", announce: false });
  } else {
    renderEmptyPrediction();
  }
  setLoading(false);
  if (session.id) {
    try {
      history.replaceState(null, "", `#${session.id}`);
    } catch (_) { /* ignore history restrictions */ }
  }
  if (network.needsParticles()) ensureTick();
}

function currentModeTabClick(group) {
  if (!state.store) return;
  if (group === "digits") {
    if (state.session && state.modeId === "digits") return;
    activateMode("digits");
  } else {
    if (state.session && state.group === "alphabet") return;
    activateMode(state.lastCase || "upper");
  }
}

function reuseDrawing() {
  if (state.ui.loading || !state.session || !state.ui.reuseStrokes) return;
  const strokes = state.ui.reuseStrokes.map((st) => st.map((p) => ({ x: p.x, y: p.y })));
  if (demo.active) stopDemo(false);
  if (replay.playing) replay.stop();
  state.ui.reuseStrokes = null;
  dom.reuseBtn.hidden = true;
  state.ui.currentRecordId = null;
  state.ui.expandedClasses = false;
  state.input = {
    source: "drawing",
    features: null,
    sampleId: null,
    label: null,
    labelIndex: null,
    mistake: false,
    mistakePos: 0,
    mistakeTotal: 0,
    recordId: null,
    demoLabel: null,
    demoIndex: 0,
  };
  dom.trueTag.hidden = true;
  dom.callTag.hidden = true;
  dom.padEmpty.hidden = true;
  evaluation.setActiveSample(null);
  pad.loadStrokes(strokes, true);
  pad.setEditable(true);
  const pre = pad.preprocessCurrent();
  state.input.features = pre.empty ? null : pre.features;
  pad.updateMini(pre.features);
  renderMyTests();
  state.inference = pre.empty ? null : forward(state.params, pre.features, state.session.layers);
  renderInference("reuse", { announce: true });
  updatePadChrome();
}

/* --------------------------------------------------------- fullscreen/help */

function fullscreenElement() {
  return document.fullscreenElement || document.webkitFullscreenElement || null;
}

function updateFullscreenButton() {
  const active = !!fullscreenElement();
  setText(dom.fsLabel, active ? "Exit full screen" : "Full screen");
  dom.fsBtn.setAttribute("aria-pressed", active ? "true" : "false");
  dom.fsBtn.title = active ? "Exit full screen (F)" : "Full screen (F)";
}

function toggleFullscreen() {
  const root = document.documentElement;
  if (!fullscreenElement()) {
    const request = root.requestFullscreen || root.webkitRequestFullscreen;
    if (!request) {
      announce("Full screen is not available in this browser.");
      return;
    }
    try {
      const result = request.call(root);
      if (result && result.catch) result.catch(() => announce("Full screen was blocked by the browser."));
    } catch (_) {
      announce("Full screen is not available in this browser.");
    }
  } else {
    const exit = document.exitFullscreen || document.webkitExitFullscreen;
    if (!exit) return;
    try {
      const result = exit.call(document);
      if (result && result.catch) result.catch(() => {});
    } catch (_) { /* ignore */ }
  }
}

function setShortcutsOpen(open) {
  dom.shortcuts.classList.toggle("is-open", !!open);
  dom.shortcutsBtn.setAttribute("aria-expanded", open ? "true" : "false");
}

/* --------------------------------------------------------- shortcuts + keys */

function isTextInput(target) {
  if (!target) return false;
  const tag = String(target.tagName || "").toUpperCase();
  if (tag === "TEXTAREA" || tag === "SELECT") return true;
  if (tag === "INPUT") {
    const t = target.type || target.getAttribute?.("type") || "text";
    return t !== "range" && t !== "button" && t !== "checkbox" && t !== "radio";
  }
  return target.isContentEditable === true;
}

function tagOf(target) {
  return String((target && target.tagName) || "").toUpperCase();
}

function handleModeTabKeys(e, container, buttons, onActivate) {
  if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
  const list = buttons.filter((b) => !b.hidden && !b.disabled);
  const enabled = Array.from(container.querySelectorAll('[role="tab"]')).filter((b) => !b.disabled && !b.hidden && b.tabIndex >= 0 || list.includes(b));
  const unique = Array.from(new Set(enabled));
  if (!unique.length) return;
  const cur = unique.indexOf(document.activeElement);
  if (cur < 0) return;
  e.preventDefault();
  e.stopPropagation();
  let next = cur + (e.key === "ArrowRight" || e.key === "End" ? 1 : -1);
  if (e.key === "Home") next = 0;
  if (e.key === "End") next = unique.length - 1;
  next = (next + unique.length) % unique.length;
  unique[next].focus();
  onActivate(unique[next]);
}

function bindEvents() {
  // Header controls
  dom.mistakeBtn.addEventListener("click", loadMistake);
  dom.nextBtn.addEventListener("click", nextSample);
  dom.demoBtn.addEventListener("click", toggleDemo);
  dom.fsBtn.addEventListener("click", toggleFullscreen);
  document.addEventListener("fullscreenchange", updateFullscreenButton);
  document.addEventListener("webkitfullscreenchange", updateFullscreenButton);
  dom.undoBtn.addEventListener("click", undoCurrent);
  dom.clearBtn.addEventListener("click", clearCurrentInput);
  dom.reuseBtn.addEventListener("click", reuseDrawing);

  // Mode + case switcher
  dom.groupDigits.addEventListener("click", () => currentModeTabClick("digits"));
  dom.groupAlphabet.addEventListener("click", () => currentModeTabClick("alphabet"));
  dom.caseTabs.forEach((btn) => btn.addEventListener("click", () => activateMode(btn.dataset.mode)));
  dom.modeSwitch.addEventListener("keydown", (e) => {
    const tabs = [dom.groupDigits, dom.groupAlphabet];
    if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
    e.preventDefault();
    e.stopPropagation();
    const cur = tabs.indexOf(document.activeElement);
    const next = tabs[(cur + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length];
    next.focus();
    if (next === dom.groupDigits) currentModeTabClick("digits");
    else currentModeTabClick("alphabet");
  });
  dom.caseTabs.forEach((btn) => {
    btn.addEventListener("keydown", (e) => {
      if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
      const list = dom.caseTabs;
      const cur = list.indexOf(document.activeElement);
      e.preventDefault();
      e.stopPropagation();
      const next = list[(cur + (e.key === "ArrowRight" ? 1 : -1) + list.length) % list.length];
      next.focus();
      activateMode(next.dataset.mode);
    });
  });

  // Network view controls
  dom.networkViewBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!state.session) return;
      network.setViewMode(btn.dataset.view);
    });
  });
  dom.networkViewBtns.forEach((btn) => {
    btn.addEventListener("keydown", (e) => {
      if (!["ArrowLeft", "ArrowRight"].includes(e.key) || !state.session) return;
      e.preventDefault();
      e.stopPropagation();
      const mode = btn.dataset.view === "focused" ? "full" : "focused";
      network.setViewMode(mode);
      const nextBtn = dom.networkViewBtns.find((b) => b.dataset.view === mode);
      if (nextBtn) nextBtn.focus();
    });
  });
  dom.zoomInBtn.addEventListener("click", () => network.zoomBy(1.25));
  dom.zoomOutBtn.addEventListener("click", () => network.zoomBy(0.8));
  dom.zoomResetBtn.addEventListener("click", () => network.resetView());

  // Prediction expand/collapse
  dom.toggleAllBtn.addEventListener("click", () => {
    state.ui.expandedClasses = !state.ui.expandedClasses;
    updateProbList();
  });

  // Analysis collapse
  dom.analysisToggleBtn.addEventListener("click", () => {
    const open = !state.ui.analysisOpen;
    state.ui.analysisOpen = open;
    dom.analysisBody.hidden = !open;
    dom.analysisToggleBtn.setAttribute("aria-expanded", open ? "true" : "false");
    dom.analysisToggleBtn.textContent = open ? "Collapse" : "Expand";
    if (open) weights.refreshCharts();
  });

  // Shortcuts popover
  dom.shortcutsBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    setShortcutsOpen(!dom.shortcuts.classList.contains("is-open"));
  });
  document.addEventListener("click", (e) => {
    if (!dom.shortcuts.classList.contains("is-open")) return;
    if (e.target === dom.shortcutsBtn) return;
    if (dom.shortcuts.contains && dom.shortcuts.contains(e.target)) return;
    setShortcutsOpen(false);
  });

  // Keyboard shortcuts
  document.addEventListener("keydown", (e) => {
    if (e.defaultPrevented || e.altKey) return;
    const target = e.target || {};
    const tag = tagOf(target);
    const isButton = tag === "BUTTON" || tag === "A" || tag === "SUMMARY";
    const isRange = tag === "INPUT" && (target.type === "range" || target.getAttribute?.("type") === "range");
    const editable = isTextInput(target);
    const key = e.key || "";
    const lower = key.length === 1 ? key.toLowerCase() : "";
    const mod = e.ctrlKey || e.metaKey;

    if (mod && !e.shiftKey && lower === "z") {
      if (editable) return;
      e.preventDefault();
      undoCurrent();
      return;
    }
    if (mod) return;
    if (key === "Escape") {
      if (dom.shortcuts.classList.contains("is-open")) {
        setShortcutsOpen(false);
        e.preventDefault();
        return;
      }
      if (demo.active) {
        stopDemo(true);
        e.preventDefault();
      }
      return;
    }
    if (editable) return;
    if (key === " " || key === "Spacebar" || e.code === "Space") {
      if (isButton) return; // native button activation
      e.preventDefault();
      if (!state.ui.loading) replay.togglePlay();
      return;
    }
    if (key === "ArrowLeft" || key === "ArrowRight") {
      if (isRange) return; // native range handles and emits input
      e.preventDefault();
      if (state.session && !state.ui.loading) replay.nudge(key === "ArrowRight" ? 1 : -1);
      return;
    }
    if (lower === "c") {
      e.preventDefault();
      if (!state.ui.loading) clearCurrentInput();
    } else if (lower === "f") {
      e.preventDefault();
      toggleFullscreen();
    } else if (lower === "n") {
      e.preventDefault();
      if (!state.ui.loading) nextSample();
    } else if (lower === "m") {
      e.preventDefault();
      if (!state.ui.loading) loadMistake();
    } else if (lower === "z") {
      e.preventDefault();
      if (!state.ui.loading) undoCurrent();
    } else if (key === "?") {
      e.preventDefault();
      setShortcutsOpen(!dom.shortcuts.classList.contains("is-open"));
    }
  });

  // Mouse clicks on action buttons release focus so Space remains the replay shortcut.
  // Heatmap/scroll focus and keyboard-activated buttons keep their focus.
  document.addEventListener("pointerup", (e) => {
    const target = e.target;
    const button = target && target.closest ? target.closest("button") : null;
    if (button && button.classList && !button.closest(".eval-panel") && button.blur) button.blur();
  });

  // Visibility + reduced motion
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      cancelTick();
    } else {
      state.ui.lastTs = 0;
      if (state.session) network._drawNow();
      ensureTick();
    }
  });

  const motionQuery = window.matchMedia ? window.matchMedia("(prefers-reduced-motion: reduce)") : null;
  state.ui.reducedMotion = !!(motionQuery && motionQuery.matches);
  network.setReducedMotion(state.ui.reducedMotion);
  replay.setReducedMotion(state.ui.reducedMotion);
  if (motionQuery) {
    const onChange = (ev) => {
      state.ui.reducedMotion = !!ev.matches;
      network.setReducedMotion(state.ui.reducedMotion);
      replay.setReducedMotion(state.ui.reducedMotion);
      if (!state.ui.reducedMotion) ensureTick();
      if (state.session) network._drawNow();
    };
    if (motionQuery.addEventListener) motionQuery.addEventListener("change", onChange);
    else if (motionQuery.addListener) motionQuery.addListener(onChange);
  }

  // Resize
  let resizeRaf = null;
  window.addEventListener("resize", () => {
    if (resizeRaf) cancelAnimationFrame(resizeRaf);
    resizeRaf = requestAnimationFrame(() => {
      resizeRaf = null;
      pad.resize();
      if (state.session) {
        network.resize();
        weights.refreshCharts();
      }
    });
  });
}

/* -------------------------------------------------------------------- boot */

function parseHashMode() {
  const raw = decodeURIComponent((location.hash || "").replace(/^#/, "")).toLowerCase();
  return ["digits", "upper", "lower", "mixed"].includes(raw) ? raw : null;
}

async function boot() {
  bindEvents();
  setText(dom.padEmptyTitle, "Loading model…");
  setText(dom.padEmptyHint, "reading model registry");
  dom.modelStatus.classList.add("is-loading");
  const registryUrl = new URL("assets/models/registry.json", document.baseURI).href;
  state.store = new ModelStore(registryUrl);
  try {
    state.registry = await state.store.init();
  } catch (err) {
    console.error(err);
    setModelError("Cannot load models. Serve this folder over HTTP (python -m http.server) — fetch() is blocked on file://.");
    return;
  }
  const initialMode = parseHashMode() || "digits";
  await activateMode(initialMode, { initial: true });
  if (document.fonts && document.fonts.ready && document.fonts.ready.then) {
    document.fonts.ready.then(() => {
      pad.resize();
      if (state.session) {
        network.resize();
        weights.refreshCharts();
      }
    });
  }
}

// Expose a small debug/read-only API for console exploration and automated tests.
globalThis.__PLAYGROUND__ = {
  state,
  get session() { return state.session; },
  getParams: (epoch) => (state.session ? state.session.getParams(epoch) : null),
  forwardCache: new Map(),
  replay,
  network,
  weights,
  evaluation,
  demo,
  pad,
  activateMode,
  loadSample,
  applyEpoch,
  nextSample,
  loadMistake,
  clearCurrentInput,
  undoCurrent,
  nextSample,
  reuseDrawing,
};

boot();
