#!/usr/bin/env node
"use strict";

/*
 * Node test suite for Digits.html.
 *
 * The page script is executed inside a vm context with a mock DOM and a mock
 * 2D canvas (including a tiny software rasterizer for stroke ink). This checks
 * the inference engine, replay data, preprocessing, history and shortcuts.
 * It does NOT test browser rendering, CSS layout, fonts, pointer capture or
 * real Canvas2D output; Playwright is used separately for those checks.
 *
 * Usage: node test.cjs
 */

const fs = require("fs");
const path = require("path");
const vm = require("vm");
const assert = require("assert");

const ROOT = __dirname;
const HTML_PATH = path.join(ROOT, "Digits.html");
const PRED_PATH = path.join(ROOT, "pred.json");
const html = fs.readFileSync(HTML_PATH, "utf8");

const scriptMatches = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
if (scriptMatches.length === 0) {
  console.error("Could not find the inline viewer script in Digits.html");
  process.exit(1);
}
const viewerScript = scriptMatches[scriptMatches.length - 1][1];

/* ========================================================================== *
 *  Mock CanvasRenderingContext2D
 * ========================================================================== */

function clampValue(v, lo, hi) {
  return Math.min(hi, Math.max(lo, v));
}

function parseColor(value) {
  if (typeof value !== "string") return [0, 0, 0, 1];
  const s = value.trim().toLowerCase();
  if (s === "white") return [255, 255, 255, 1];
  if (s === "black") return [0, 0, 0, 1];
  if (s === "transparent") return [0, 0, 0, 0];
  if (s[0] === "#") {
    let h = s.slice(1);
    if (h.length === 3) h = h.split("").map((c) => c + c).join("");
    if (h.length === 6 || h.length === 8) {
      const r = parseInt(h.slice(0, 2), 16);
      const g = parseInt(h.slice(2, 4), 16);
      const b = parseInt(h.slice(4, 6), 16);
      const a = h.length === 8 ? parseInt(h.slice(6, 8), 16) / 255 : 1;
      if (![r, g, b, a].some(Number.isNaN)) return [r, g, b, a];
    }
  }
  const m = s.match(/^rgba?\(([^)]+)\)$/);
  if (m) {
    const p = m[1].split(",").map((x) => parseFloat(x));
    if (p.length >= 3) return [p[0] || 0, p[1] || 0, p[2] || 0, p.length > 3 && !Number.isNaN(p[3]) ? p[3] : 1];
  }
  return [128, 128, 128, 1];
}

function pointSegmentDistance(px, py, x1, y1, x2, y2) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len2 = dx * dx + dy * dy;
  if (len2 < 1e-12) return Math.hypot(px - x1, py - y1);
  const t = clampValue(((px - x1) * dx + (py - y1) * dy) / len2, 0, 1);
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}

function createContext(canvas) {
  const ctx = {
    canvas,
    fillStyle: "#000000",
    strokeStyle: "#000000",
    lineWidth: 1,
    lineCap: "butt",
    lineJoin: "miter",
    font: "10px sans-serif",
    textAlign: "start",
    textBaseline: "alphabetic",
    shadowColor: "transparent",
    shadowBlur: 0,
    globalAlpha: 1,
    _path: [],
    _stack: [],
    _buf: null,
    _bw: Math.max(0, canvas.width | 0),
    _bh: Math.max(0, canvas.height | 0),

    _resize(w, h) {
      this._bw = Math.max(0, w | 0);
      this._bh = Math.max(0, h | 0);
      this._buf = null;
    },
    _ensure() {
      const w = Math.max(0, canvas.width | 0);
      const h = Math.max(0, canvas.height | 0);
      if (!this._buf || this._bw !== w || this._bh !== h) {
        this._bw = w;
        this._bh = h;
        this._buf = new Uint8ClampedArray(Math.max(1, w * h * 4));
      }
    },
    _blend(px, py, color, alpha) {
      if (px < 0 || py < 0 || px >= this._bw || py >= this._bh) return;
      const a = clampValue(alpha * (color[3] === undefined ? 1 : color[3]), 0, 1);
      if (a <= 0) return;
      const i = (py * this._bw + px) * 4;
      const buf = this._buf;
      const da = buf[i + 3] / 255;
      const outA = a + da * (1 - a);
      if (outA <= 0) return;
      buf[i] = Math.round((color[0] * a + buf[i] * da * (1 - a)) / outA);
      buf[i + 1] = Math.round((color[1] * a + buf[i + 1] * da * (1 - a)) / outA);
      buf[i + 2] = Math.round((color[2] * a + buf[i + 2] * da * (1 - a)) / outA);
      buf[i + 3] = Math.round(outA * 255);
    },
    save() {
      this._stack.push({
        fillStyle: this.fillStyle, strokeStyle: this.strokeStyle, lineWidth: this.lineWidth,
        lineCap: this.lineCap, lineJoin: this.lineJoin, shadowColor: this.shadowColor, shadowBlur: this.shadowBlur,
      });
    },
    restore() {
      const s = this._stack.pop();
      if (s) Object.assign(this, s);
    },
    setTransform() {},
    resetTransform() {},
    translate() {},
    scale() {},
    rotate() {},
    clearRect(x, y, w, h) {
      this._ensure();
      const x0 = Math.max(0, Math.floor(x));
      const y0 = Math.max(0, Math.floor(y));
      const x1 = Math.min(this._bw, Math.ceil(x + w));
      const y1 = Math.min(this._bh, Math.ceil(y + h));
      for (let py = y0; py < y1; py++) {
        for (let px = x0; px < x1; px++) {
          const i = (py * this._bw + px) * 4;
          this._buf[i] = this._buf[i + 1] = this._buf[i + 2] = this._buf[i + 3] = 0;
        }
      }
    },
    fillRect(x, y, w, h) {
      this._ensure();
      const c = parseColor(this.fillStyle);
      const x0 = Math.max(0, Math.floor(x));
      const y0 = Math.max(0, Math.floor(y));
      const x1 = Math.min(this._bw, Math.ceil(x + w));
      const y1 = Math.min(this._bh, Math.ceil(y + h));
      for (let py = y0; py < y1; py++) {
        for (let px = x0; px < x1; px++) this._blend(px, py, c, c[3]);
      }
    },
    beginPath() { this._path = []; },
    closePath() {},
    moveTo(x, y) { this._path.push({ t: "M", x, y }); },
    lineTo(x, y) { this._path.push({ t: "L", x, y }); },
    bezierCurveTo(x1, y1, x2, y2, x, y) {
      this._path.push({ t: "C", x1, y1, x2, y2, x, y });
      this._path.push({ t: "M", x, y });
    },
    quadraticCurveTo(cx, cy, x, y) {
      this._path.push({ t: "Q", cx, cy, x, y });
    },
    arc(x, y, r) { this._path.push({ t: "A", x, y, r }); },
    rect(x, y, w, h) { this._path.push({ t: "R", x, y, w, h }); },
    stroke() {
      this._ensure();
      const c = parseColor(this.strokeStyle);
      const r = Math.max(0.5, this.lineWidth / 2);
      let last = null;
      for (const p of this._path) {
        if (p.t === "M") {
          last = p;
        } else if (p.t === "L" && last) {
          const x1 = last.x, y1 = last.y, x2 = p.x, y2 = p.y;
          const minX = Math.max(0, Math.floor(Math.min(x1, x2) - r - 1));
          const maxX = Math.min(this._bw - 1, Math.ceil(Math.max(x1, x2) + r + 1));
          const minY = Math.max(0, Math.floor(Math.min(y1, y2) - r - 1));
          const maxY = Math.min(this._bh - 1, Math.ceil(Math.max(y1, y2) + r + 1));
          for (let py = minY; py <= maxY; py++) {
            for (let px = minX; px <= maxX; px++) {
              const d = pointSegmentDistance(px + 0.5, py + 0.5, x1, y1, x2, y2);
              if (d <= r + 0.5) this._blend(px, py, c, c[3] * clampValue(r + 0.5 - d, 0, 1));
            }
          }
          last = p;
        }
      }
    },
    fill() {
      this._ensure();
      const c = parseColor(this.fillStyle);
      for (const p of this._path) {
        if (p.t === "A") {
          const minX = Math.max(0, Math.floor(p.x - p.r - 1));
          const maxX = Math.min(this._bw - 1, Math.ceil(p.x + p.r + 1));
          const minY = Math.max(0, Math.floor(p.y - p.r - 1));
          const maxY = Math.min(this._bh - 1, Math.ceil(p.y + p.r + 1));
          for (let py = minY; py <= maxY; py++) {
            for (let px = minX; px <= maxX; px++) {
              const d = Math.hypot(px + 0.5 - p.x, py + 0.5 - p.y);
              if (d <= p.r + 0.5) this._blend(px, py, c, c[3] * clampValue(p.r + 0.5 - d, 0, 1));
            }
          }
        }
      }
    },
    drawImage() {},
    createLinearGradient() { return { addColorStop() {} }; },
    createRadialGradient() { return { addColorStop() {} }; },
    setLineDash() {},
    getLineDash() { return []; },
    measureText(text) { return { width: String(text).length * 6 }; },
    fillText() {},
    strokeText() {},
    getImageData(x, y, w, h) {
      this._ensure();
      const out = new Uint8ClampedArray(w * h * 4);
      for (let yy = 0; yy < h; yy++) {
        for (let xx = 0; xx < w; xx++) {
          const sx = x + xx, sy = y + yy;
          if (sx >= 0 && sx < this._bw && sy >= 0 && sy < this._bh) {
            const si = (sy * this._bw + sx) * 4;
            const di = (yy * w + xx) * 4;
            out[di] = this._buf[si];
            out[di + 1] = this._buf[si + 1];
            out[di + 2] = this._buf[si + 2];
            out[di + 3] = this._buf[si + 3];
          }
        }
      }
      return { data: out, width: w, height: h };
    },
    putImageData() {},
  };
  return ctx;
}

/* ========================================================================== *
 *  Mock DOM
 * ========================================================================== */

const RECT_DEFAULTS = {
  padCanvas: [0, 0, 320, 320],
  padFrame: [0, 0, 320, 320],
  networkCanvas: [0, 0, 640, 304],
  weightSpark: [0, 0, 220, 74],
  lossSpark: [0, 0, 220, 74],
};

const ELEMENT_HINTS = {
  padCanvas: "canvas", networkCanvas: "canvas", weightSpark: "canvas", lossSpark: "canvas",
  epochSlider: "input", undoBtn: "button", clearBtn: "button", replayBtn: "button",
  nextBtn: "button", mistakeBtn: "button", demoBtn: "button", fsBtn: "button",
  shortcutsBtn: "button",
};

function createMockDom() {
  const elements = new Map();
  const documentListeners = new Map();
  const windowListeners = new Map();
  const rafQueue = new Map();
  let nextRafId = 1;
  let now = 1000;

  class MockElement {
    constructor(tagName, id) {
      this._tag = String(tagName || "div").toUpperCase();
      this._id = id || "";
      this._classes = new Set();
      this._listeners = new Map();
      this._attrs = {};
      this._textContent = "";
      this._rect = null;
      this._ctx = null;
      this.children = [];
      this.parentNode = null;
      this.innerHTML = "";
      this.style = this._makeStyle();
      this.dataset = {};
      this.hidden = false;
      this.disabled = false;
      this.value = "";
      this.title = "";
      this.type = "";
      this.min = "";
      this.max = "";
      this.tabIndex = -1;
      this.src = "";
      this.alt = "";
      this.draggable = false;
      const self = this;
      this.classList = {
        add(...names) { for (const n of names) if (n) self._classes.add(n); },
        remove(...names) { for (const n of names) self._classes.delete(n); },
        toggle(name, force) {
          const on = force === undefined ? !self._classes.has(name) : !!force;
          if (on) self._classes.add(name); else self._classes.delete(name);
          return on;
        },
        contains(name) { return self._classes.has(name); },
      };
      if (this._tag === "CANVAS") {
        this._width = 300;
        this._height = 150;
        Object.defineProperty(this, "width", {
          configurable: true,
          get() { return self._width; },
          set(v) {
            self._width = Math.max(0, Number(v) || 0);
            if (self._ctx) self._ctx._resize(self._width, self._height);
          },
        });
        Object.defineProperty(this, "height", {
          configurable: true,
          get() { return self._height; },
          set(v) {
            self._height = Math.max(0, Number(v) || 0);
            if (self._ctx) self._ctx._resize(self._width, self._height);
          },
        });
      }
    }

    _makeStyle() {
      const props = {};
      return {
        _props: props,
        setProperty(name, value) { props[name] = String(value); },
        getPropertyValue(name) { return props[name] || ""; },
        removeProperty(name) { delete props[name]; },
      };
    }

    get id() { return this._id; }
    set id(v) { this._id = String(v); }
    get tagName() { return this._tag; }
    get className() { return Array.from(this._classes).join(" "); }
    set className(v) {
      this._classes = new Set(String(v || "").split(/\s+/).filter(Boolean));
    }
    get textContent() {
      if (this.children.length > 0) {
        return this._textContent + this.children.map((c) => c.textContent).join("");
      }
      return this._textContent;
    }
    set textContent(v) {
      this._textContent = v === null || v === undefined ? "" : String(v);
      if (this._textContent === "") this.children = [];
    }

    appendChild(child) {
      child.parentNode = this;
      this.children.push(child);
      return child;
    }
    removeChild(child) {
      const i = this.children.indexOf(child);
      if (i >= 0) this.children.splice(i, 1);
      child.parentNode = null;
      return child;
    }
    contains(node) {
      let n = node;
      while (n) {
        if (n === this) return true;
        n = n.parentNode;
      }
      return false;
    }
    closest(selector) {
      let n = this;
      while (n) {
        if (selector === "button" && n.tagName === "BUTTON") return n;
        if (selector[0] === "." && n.classList && n.classList.contains(selector.slice(1))) return n;
        n = n.parentNode;
      }
      return null;
    }
    setAttribute(name, value) {
      const v = String(value);
      this._attrs[name] = v;
      if (name === "class") this.className = v;
      if (name === "tabindex") this.tabIndex = Number(v);
      if (name === "type") this.type = v;
    }
    getAttribute(name) {
      return Object.prototype.hasOwnProperty.call(this._attrs, name) ? this._attrs[name] : null;
    }
    removeAttribute(name) { delete this._attrs[name]; }
    addEventListener(type, fn) {
      if (!this._listeners.has(type)) this._listeners.set(type, []);
      this._listeners.get(type).push(fn);
    }
    focus() { document.activeElement = this; }
    blur() { if (document.activeElement === this) document.activeElement = document.body; }
    dispatch(type, init = {}) {
      const event = Object.assign(
        {
          type,
          bubbles: true,
          defaultPrevented: false,
          _stopped: false,
          preventDefault() { this.defaultPrevented = true; },
          stopPropagation() { this._stopped = true; },
        },
        init
      );
      if (!event.target) event.target = this;
      let node = this;
      while (node && !event._stopped) {
        event.currentTarget = node;
        const list = node._listeners && node._listeners.get(type);
        if (list) {
          for (const fn of list.slice()) fn.call(node, event);
        }
        if (event.bubbles === false) break;
        node = node.parentNode || null;
      }
      return !event.defaultPrevented;
    }
    click() { return this.dispatch("click", { bubbles: true }); }
    getBoundingClientRect() {
      const def = RECT_DEFAULTS[this._id] || [0, 0, 100, 30];
      const [left, top, width, height] = this._rect || def;
      return { left, top, width, height, right: left + width, bottom: top + height, x: left, y: top };
    }
    getContext() {
      if (!this._ctx) this._ctx = createContext(this);
      return this._ctx;
    }
    toDataURL() { return "data:image/png;base64,TUlDSw=="; }
    setPointerCapture() {}
    releasePointerCapture() {}
  }

  const document = {
    hidden: false,
    fullscreenElement: null,
    activeElement: null,
    _listeners: documentListeners,
    addEventListener(type, fn) {
      if (!documentListeners.has(type)) documentListeners.set(type, []);
      documentListeners.get(type).push(fn);
    },
    dispatch(type, init = {}) {
      const event = Object.assign(
        {
          type,
          bubbles: false,
          defaultPrevented: false,
          _stopped: false,
          target: document,
          preventDefault() { this.defaultPrevented = true; },
          stopPropagation() { this._stopped = true; },
        },
        init
      );
      if (!event.target) event.target = document;
      event.currentTarget = document;
      const list = documentListeners.get(type);
      if (list) {
        for (const fn of list.slice()) fn.call(document, event);
      }
      return !event.defaultPrevented;
    },
    getElementById(id) {
      if (!elements.has(id)) {
        const tag = ELEMENT_HINTS[id] || "div";
        const el = new MockElement(tag, id);
        el.parentNode = document.body;
        if (id === "epochSlider") {
          el.type = "range";
          el.setAttribute("type", "range");
          el.value = "45";
          el.min = "0";
          el.max = "45";
        }
        elements.set(id, el);
      }
      return elements.get(id);
    },
    createElement(tag) { return new MockElement(tag, ""); },
    fonts: { ready: { then() { return this; } } },
    exitFullscreen() {
      if (!this.fullscreenElement) return Promise.resolve();
      this.fullscreenElement = null;
      this.dispatch("fullscreenchange");
      return Promise.resolve();
    },
  };

  document.documentElement = new MockElement("html", "");
  document.documentElement.parentNode = document;
  document.body = new MockElement("body", "");
  document.body.parentNode = document.documentElement;
  document.activeElement = document.body;
  document.documentElement.requestFullscreen = function requestFullscreen() {
    document.fullscreenElement = document.documentElement;
    document.dispatch("fullscreenchange");
    return Promise.resolve();
  };

  const sandbox = {
    console: { log() {}, warn() {}, error() {} },
    document,
    devicePixelRatio: 1,
    innerWidth: 1440,
    innerHeight: 1000,
    performance: { now: () => now },
    requestAnimationFrame(cb) {
      const id = nextRafId++;
      rafQueue.set(id, cb);
      return id;
    },
    cancelAnimationFrame(id) { rafQueue.delete(id); },
    matchMedia() {
      return { matches: false, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {} };
    },
    addEventListener(type, fn) {
      if (!windowListeners.has(type)) windowListeners.set(type, []);
      windowListeners.get(type).push(fn);
    },
    removeEventListener() {},
    ResizeObserver: class ResizeObserver {
      constructor(cb) { this.cb = cb; }
      observe() {}
      unobserve() {}
      disconnect() {}
    },
    _rafQueue: rafQueue,
    _setNow(v) { now = v; },
  };
  sandbox.window = sandbox;
  sandbox.globalThis = sandbox;
  return { sandbox, document, elements };
}

/* ========================================================================== *
 *  Test harness
 * ========================================================================== */

const tests = [];
const notes = [];
function test(name, fn) { tests.push({ name, fn }); }
const plain = (value) => JSON.parse(JSON.stringify(value));
function approx(actual, expected, tol, msg) {
  assert.ok(
    Math.abs(actual - expected) <= tol,
    `${msg || "approx"}: expected ${expected} +/- ${tol}, got ${actual}`
  );
}
function parseSigned(text) {
  const cleaned = String(text)
    .trim()
    .replace(/^\u0394\s*/, "")
    .replace(/\u2212/g, "-")
    .replace(/^\+/, "");
  const n = Number(cleaned);
  assert.ok(!Number.isNaN(n), `Not a number: ${JSON.stringify(text)}`);
  return n;
}
function featuresCom(features, side = 12) {
  let total = 0, sx = 0, sy = 0, rows = 0, cols = 0;
  const rowHas = new Array(side).fill(false);
  const colHas = new Array(side).fill(false);
  for (let r = 0; r < side; r++) {
    for (let c = 0; c < side; c++) {
      const v = features[r * side + c];
      total += v;
      sx += v * (c + 0.5);
      sy += v * (r + 0.5);
      if (v > 0.08) { rowHas[r] = true; colHas[c] = true; }
    }
  }
  for (const b of rowHas) if (b) rows++;
  for (const b of colHas) if (b) cols++;
  return { total, cx: total ? sx / total : 0, cy: total ? sy / total : 0, rows, cols };
}

async function run() {
  const { sandbox, document, elements } = createMockDom();
  const context = vm.createContext(sandbox);
  vm.runInContext(viewerScript, context, { filename: "Digits.html" });

  const D = sandbox.__DIGITS__;
  assert.ok(D && D.app && D.MODEL, "viewer did not expose __DIGITS__");
  const A = D.app;
  const M = D.MODEL;
  const els = {
    padCanvas: document.getElementById("padCanvas"),
    epochSlider: document.getElementById("epochSlider"),
    epochCurrent: document.getElementById("epochCurrent"),
    trainLossStat: document.getElementById("trainLossStat"),
    trainAccStat: document.getElementById("trainAccStat"),
    testAccStat: document.getElementById("testAccStat"),
    lossValue: document.getElementById("lossValue"),
    accBadge: document.getElementById("accBadge"),
    weightName: document.getElementById("weightName"),
    weightValue: document.getElementById("weightValue"),
    weightDelta: document.getElementById("weightDelta"),
    epochTotal: document.getElementById("epochTotal"),
    replayBtn: document.getElementById("replayBtn"),
    replayLabel: document.getElementById("replayLabel"),
    undoBtn: document.getElementById("undoBtn"),
    clearBtn: document.getElementById("clearBtn"),
    nextBtn: document.getElementById("nextBtn"),
    mistakeBtn: document.getElementById("mistakeBtn"),
    demoBtn: document.getElementById("demoBtn"),
    demoLabel: document.getElementById("demoLabel"),
    fsBtn: document.getElementById("fsBtn"),
    fsLabel: document.getElementById("fsLabel"),
    shortcutsBtn: document.getElementById("shortcutsBtn"),
    shortcuts: document.getElementById("shortcuts"),
    heatmapGrid: document.getElementById("heatmapGrid"),
    probList: document.getElementById("probList"),
    testsStrip: document.getElementById("testsStrip"),
    myTestsCount: document.getElementById("myTestsCount"),
    livePrediction: document.getElementById("livePrediction"),
    trueTag: document.getElementById("trueTag"),
    trueTagValue: document.getElementById("trueTagValue"),
    callTag: document.getElementById("callTag"),
    callTagValue: document.getElementById("callTagValue"),
    predDigit: document.getElementById("predDigit"),
    confValue: document.getElementById("confValue"),
    predNote: document.getElementById("predNote"),
    padMode: document.getElementById("padMode"),
    inkMeta: document.getElementById("inkMeta"),
    weightSpark: document.getElementById("weightSpark"),
    lossSpark: document.getElementById("lossSpark"),
    scoreLine: document.getElementById("scoreLine"),
  };
  const heatCell = (h, d) => els.heatmapGrid.children[d * 16 + h];
  const cards = () => els.testsStrip.children.filter((c) => c.classList.contains("test-card"));
  const slots = () => els.testsStrip.children.filter((c) => c.classList.contains("test-slot"));
  const press = (key, init = {}) => document.dispatch("keydown", Object.assign({ key }, init));
  function stroke(points, pointerId = 1) {
    const first = points[0];
    els.padCanvas.dispatch("pointerdown", { pointerId, button: 0, clientX: first[0], clientY: first[1], pointerType: "mouse" });
    for (const p of points.slice(1)) {
      els.padCanvas.dispatch("pointermove", { pointerId, clientX: p[0], clientY: p[1], pointerType: "mouse" });
    }
    const last = points[points.length - 1];
    els.padCanvas.dispatch("pointerup", { pointerId, clientX: last[0], clientY: last[1], pointerType: "mouse" });
  }
  function drawThree() {
    stroke([[100, 90], [128, 68], [168, 60], [208, 68], [224, 96], [204, 128], [168, 146], [140, 150]]);
    stroke([[140, 150], [182, 158], [216, 180], [228, 210], [212, 240], [176, 256], [132, 254], [96, 238]]);
  }
  function scrub(value) {
    els.epochSlider.value = String(value);
    els.epochSlider.dispatch("input", { bubbles: true });
  }
  function circleMask(size, cx, cy, radius, value = 1) {
    const mask = new Float64Array(size * size);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        if (Math.hypot(x + 0.5 - cx, y + 0.5 - cy) <= radius) mask[y * size + x] = value;
      }
    }
    return mask;
  }
  function rectMask(size, x0, y0, x1, y1, value = 1) {
    const mask = new Float64Array(size * size);
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) mask[y * size + x] = value;
    return mask;
  }

  /* ---------------------------------------------------------------- tests */

  test("JS forward matches Python for all 360 held-out digits (writes pred.json)", () => {
    assert.strictEqual(M.test_images.length, 360);
    assert.strictEqual(M.test_labels.length, 360);
    assert.strictEqual(M.history.length, 46);
    assert.deepStrictEqual(plain(M.architecture), [144, 32, 16, 10]);
    assert.strictEqual(M.meta.input_side, 12);
    assert.strictEqual(M.meta.source_side, 8);
    assert.strictEqual(M.test_images[0].length, 144);
    let maxAbs = 0;
    let maxRowSumError = 0;
    let argmaxMismatches = 0;
    let correct = 0;
    const predictions = [];
    const misclassified = [];
    for (let i = 0; i < M.test_images.length; i++) {
      const res = D.forward(M.test_images[i]);
      assert.strictEqual(res.probs.length, 10);
      let rowDiff = 0;
      let sum = 0;
      for (let c = 0; c < 10; c++) {
        rowDiff = Math.max(rowDiff, Math.abs(res.probs[c] - M.test_probabilities[i][c]));
        sum += res.probs[c];
      }
      maxAbs = Math.max(maxAbs, rowDiff);
      maxRowSumError = Math.max(maxRowSumError, Math.abs(sum - 1));
      let pyArg = 0;
      for (let c = 1; c < 10; c++) if (M.test_probabilities[i][c] > M.test_probabilities[i][pyArg]) pyArg = c;
      if (pyArg !== res.pred) argmaxMismatches++;
      if (res.pred === M.test_labels[i]) correct++; else misclassified.push(i);
      predictions.push({
        index: i,
        true: M.test_labels[i],
        predicted: res.pred,
        max_abs_diff: Number(rowDiff.toExponential(3)),
        probabilities: Array.from(res.probs, (v) => Number(v.toFixed(12))),
      });
    }
    assert.ok(maxAbs < 1e-6, `max |p_js - p_python| = ${maxAbs} exceeds 1e-6`);
    assert.strictEqual(argmaxMismatches, 0);
    assert.ok(maxRowSumError < 1e-12);
    assert.deepStrictEqual(misclassified, plain(M.misclassified));
    const accuracy = correct / M.test_images.length;
    approx(accuracy, M.meta.final_test_accuracy, 1e-7, "exported accuracy matches JS accuracy");
    approx(accuracy, 354 / 360, 1e-12, "354 of 360 held-out digits");
    assert.deepStrictEqual(misclassified, [36, 51, 64, 127, 172, 325]);
    assert.strictEqual(misclassified.length, 6);
    const payload = {
      source: "test.cjs",
      model_version: M.meta.version,
      architecture: M.architecture,
      test_samples: M.test_images.length,
      tolerance: 1e-6,
      max_abs_diff_js_vs_python: Number(maxAbs.toExponential(3)),
      argmax_mismatches: argmaxMismatches,
      all_within_tolerance: maxAbs < 1e-6,
      correct,
      accuracy: Number(accuracy.toFixed(12)),
      misclassified,
      predictions,
    };
    fs.writeFileSync(PRED_PATH, JSON.stringify(payload, null, 2) + "\n", "utf8");
    notes.push(`JS vs Python max |dp| = ${maxAbs.toExponential(2)} over 360 samples; argmax mismatches = 0; accuracy = ${(accuracy * 100).toFixed(2)}%; wrote pred.json`);
  });

  test("probability formatting shows tiny values as <0.1%", () => {
    assert.strictEqual(D.formatProb(0), "<0.1%");
    assert.strictEqual(D.formatProb(0.0004), "<0.1%");
    assert.strictEqual(D.formatProb(0.001), "0.1%");
    assert.strictEqual(D.formatProb(0.1234), "12.3%");
    assert.strictEqual(D.formatProb(1), "100.0%");
    assert.strictEqual(D.formatConfidence(0.9998), "99.98%");
  });

  test("replay reads recorded weights, losses and accuracies in sync", () => {
    assert.strictEqual(els.epochTotal.textContent, "45");
    assert.strictEqual(els.heatmapGrid.children.length, 160);
    assert.strictEqual(els.probList.children.length, 10);
    assert.strictEqual(A.getState().selected.h, 8);
    assert.strictEqual(A.getState().selected.d, 1);
    assert.ok(heatCell(8, 1).classList.contains("is-selected"));
    assert.strictEqual(els.weightName.textContent, "H2[8] \u2192 1");
    approx(parseSigned(els.weightValue.textContent), M.history[45].W3[8][1], 1e-4);

    // Click another cell: the readout follows the selection.
    heatCell(2, 7).click();
    assert.deepStrictEqual(plain(A.getState().selected), { h: 2, d: 7 });
    assert.strictEqual(els.weightName.textContent, "H2[2] \u2192 7");
    assert.ok(heatCell(2, 7).classList.contains("is-selected"));
    assert.ok(!heatCell(8, 1).classList.contains("is-selected"));
    assert.strictEqual(heatCell(2, 7).getAttribute("aria-pressed"), "true");

    // Every epoch keeps all four panels in sync.
    for (const epoch of [0, 1, 10, 23, 45]) {
      scrub(epoch);
      const entry = M.history[epoch];
      const w = entry.W3[2][7];
      const prev = epoch > 0 ? M.history[epoch - 1].W3[2][7] : null;
      assert.strictEqual(A.getState().epoch, epoch);
      assert.strictEqual(els.epochCurrent.textContent, String(epoch));
      assert.strictEqual(els.epochSlider.value, String(epoch));
      approx(parseSigned(els.weightValue.textContent), w, 5.1e-5);
      if (prev === null) {
        assert.ok(els.weightDelta.textContent.includes("\u2014"));
      } else {
        approx(parseSigned(els.weightDelta.textContent), w - prev, 2e-4);
      }
      assert.strictEqual(els.lossValue.textContent, entry.train_loss.toFixed(4));
      assert.strictEqual(els.accBadge.textContent, (entry.test_acc * 100).toFixed(1) + "% TEST");
      assert.strictEqual(els.trainLossStat.textContent, entry.train_loss.toFixed(4));
      assert.strictEqual(els.testAccStat.textContent, (entry.test_acc * 100).toFixed(1) + "%");
      assert.strictEqual(els.trainAccStat.textContent, (entry.train_acc * 100).toFixed(1) + "%");
      assert.strictEqual(heatCell(2, 7).dataset.weight, String(w));
      assert.ok(els.epochSlider.getAttribute("aria-valuetext").includes(`Epoch ${epoch} of 45`));
      assert.ok(els.weightSpark.getAttribute("aria-label").includes(`epoch ${epoch}`));
      assert.ok(els.lossSpark.getAttribute("aria-label").includes(`epoch ${epoch}`));
    }

    // Colours encode sign and magnitude and match the recorded weights.
    scrub(45);
    let maxPos = -Infinity, maxNeg = Infinity, posCell = null, negCell = null;
    const colour = (cell) => cell.style.backgroundColor.match(/\d+/g).map(Number);
    for (const cell of els.heatmapGrid.children) {
      const w = Number(cell.dataset.weight);
      assert.strictEqual(cell.style.backgroundColor, D.app.heatColor(w, A.HEATMAP.maxAbs));
      const [r, , b] = colour(cell);
      if (w > 0.05) assert.ok(r > b, `positive weight ${w} should be amber-ish, got ${cell.style.backgroundColor}`);
      if (w < -0.05) assert.ok(b > r, `negative weight ${w} should be blue-ish, got ${cell.style.backgroundColor}`);
      if (w > maxPos) { maxPos = w; posCell = cell; }
      if (w < maxNeg) { maxNeg = w; negCell = cell; }
    }
    assert.ok(colour(posCell)[0] > colour(negCell)[0], "strongest positive cell is redder than strongest negative");
    assert.ok(colour(negCell)[2] > colour(posCell)[2], "strongest negative cell is bluer than strongest positive");

    // Magnitude is monotonic within each sign.
    const positives = [...els.heatmapGrid.children].map((c) => ({ w: Number(c.dataset.weight), c })).filter((o) => o.w > 0.08).sort((a, b) => a.w - b.w);
    const negatives = [...els.heatmapGrid.children].map((c) => ({ w: Number(c.dataset.weight), c })).filter((o) => o.w < -0.08).sort((a, b) => b.w - a.w);
    assert.ok(positives.length >= 3 && negatives.length >= 3);
    assert.ok(colour(positives[0].c)[0] < colour(positives[positives.length - 1].c)[0], "bigger positive weights are brighter amber");
    assert.ok(colour(negatives[0].c)[2] < colour(negatives[negatives.length - 1].c)[2], "more negative weights are brighter blue");

    // Auto replay: starts at epoch 0 from the final epoch and stops at 45.
    scrub(45);
    els.replayBtn.click();
    assert.strictEqual(els.replayBtn.getAttribute("aria-pressed"), "true");
    assert.strictEqual(els.replayLabel.textContent, "Pause");
    assert.strictEqual(A.getState().epoch, 0);
    A.advance(0.30);
    const mid = A.getState().epoch;
    assert.ok(mid >= 1 && mid <= 4, `replay should advance a few epochs, got ${mid}`);
    assert.strictEqual(A.getState().replaying, true);
    A.advance(8);
    assert.strictEqual(A.getState().epoch, 45);
    assert.strictEqual(A.getState().replaying, false);
    assert.strictEqual(els.replayLabel.textContent, "Replay");
    assert.strictEqual(els.replayBtn.getAttribute("aria-pressed"), "false");
  });

  test("undo/clear history and the memory-only My Tests strip", () => {
    assert.strictEqual(cards().length, 0);
    assert.strictEqual(slots().length, 6);
    assert.strictEqual(typeof sandbox.localStorage, "undefined", "viewer must not rely on localStorage");

    // Draw two strokes with pointer events (mouse, touch and pen share this path).
    drawThree();
    assert.strictEqual(A.getState().source, "drawing");
    assert.strictEqual(A.getState().strokes, 2);
    assert.strictEqual(A.getState().hasInk, true);
    assert.strictEqual(els.undoBtn.disabled, false);
    const predBefore = A.getState().pred;
    assert.ok(predBefore !== null);
    assert.strictEqual(els.predDigit.textContent, String(predBefore));

    // Live undo + Ctrl+Z shortcut.
    els.undoBtn.click();
    assert.strictEqual(A.getState().strokes, 1);
    assert.strictEqual(A.getState().hasInk, true);
    press("z", { ctrlKey: true });
    assert.strictEqual(A.getState().strokes, 0);
    assert.strictEqual(A.getState().hasInk, false);
    assert.strictEqual(els.undoBtn.disabled, true);
    assert.strictEqual(els.predDigit.textContent, "\u2013");

    // Draw two strokes again and press C: the finished drawing is archived.
    drawThree();
    press("C");
    assert.strictEqual(A.getState().source, "blank");
    assert.strictEqual(A.getState().hasInk, false);
    assert.strictEqual(A.getState().myTestsCount, 1);
    assert.strictEqual(cards().length, 1);
    assert.strictEqual(slots().length, 5);
    assert.strictEqual(els.myTestsCount.textContent, "1 / 6");
    assert.strictEqual(els.padMode.textContent, "Waiting for ink");
    assert.ok(els.livePrediction.textContent.includes("Saved drawing to My Tests"));
    const firstCard = cards()[0];
    assert.ok(firstCard.children[0].src.startsWith("data:image/png"));
    const firstRecord = A.getState().myTests[0];
    assert.strictEqual(firstRecord.pred, predBefore);
    assert.ok(firstCard.textContent.includes("\u2192"));
    assert.ok(firstCard.textContent.includes(String(predBefore)));

    // Clearing an empty canvas does not create a blank entry.
    els.clearBtn.click();
    assert.strictEqual(A.getState().myTestsCount, 1);

    // Keep only the latest six drawings.
    for (let i = 0; i < 6; i++) {
      drawThree();
      els.clearBtn.click();
    }
    assert.strictEqual(A.getState().myTestsCount, 6);
    assert.strictEqual(cards().length, 6);
    assert.strictEqual(slots().length, 0);
    assert.strictEqual(els.myTestsCount.textContent, "6 / 6");
    const ids = A.getState().myTests.map((r) => r.id);
    assert.deepStrictEqual(plain(ids), [7, 6, 5, 4, 3, 2]);

    // Clicking a saved card reloads it without creating a duplicate on Clear.
    cards()[1].click();
    const loaded = A.getState();
    assert.strictEqual(loaded.source, "mine");
    assert.strictEqual(loaded.activeRecordId, 6);
    assert.strictEqual(loaded.strokes, 2);
    assert.strictEqual(loaded.pred, firstRecord.pred);
    assert.ok(loaded.live.includes("Saved drawing loaded"));
    assert.strictEqual(cards().filter((c) => c.classList.contains("is-active")).length, 1);
    els.clearBtn.click();
    assert.strictEqual(A.getState().myTestsCount, 6);

    // Undo on a saved drawing turns it into an edited drawing.
    cards()[0].click();
    els.undoBtn.click();
    assert.strictEqual(A.getState().source, "drawing");
    assert.strictEqual(A.getState().strokes, 1);
    assert.strictEqual(A.getState().activeRecordId, null);
    assert.strictEqual(cards().filter((c) => c.classList.contains("is-active")).length, 0);
    els.clearBtn.click();
    assert.strictEqual(A.getState().myTestsCount, 6);

    // Samples cannot be undone.
    A.loadSample(14, "test", "boot");
    assert.strictEqual(els.undoBtn.disabled, true);
    assert.strictEqual(A.getState().source, "test");
  });

  test("keyboard controls drive samples, mistakes, replay, fullscreen and help", () => {
    A.loadSample(13, "test", "boot");
    assert.strictEqual(A.getState().sampleIndex, 13);
    assert.strictEqual(A.getState().testCursor, 13);

    press("n");
    let s = A.getState();
    assert.strictEqual(s.sampleIndex, 14);
    assert.strictEqual(s.trueLabel, M.test_labels[14]);
    assert.strictEqual(s.pred, 4);
    assert.strictEqual(els.trueTag.hidden, false);
    assert.strictEqual(els.trueTagValue.textContent, "4");
    assert.strictEqual(els.callTag.hidden, true);
    assert.ok(s.live.includes("Held-out sample 15 of 360"));

    // M cycles through every misclassified example.
    const seen = [];
    const mistakeCount = M.misclassified.length;
    assert.strictEqual(mistakeCount, 6);
    for (let i = 0; i < mistakeCount; i++) {
      press("m");
      s = A.getState();
      seen.push(s.sampleIndex);
      assert.strictEqual(s.source, "mistake");
      assert.strictEqual(s.mistakeCursor, i);
      assert.strictEqual(s.sampleIndex, M.misclassified[i]);
      assert.strictEqual(s.trueLabel, M.test_labels[s.sampleIndex]);
      assert.notStrictEqual(s.pred, s.trueLabel);
      assert.strictEqual(els.trueTagValue.textContent, String(s.trueLabel));
      assert.strictEqual(els.callTag.hidden, false);
      assert.strictEqual(els.callTagValue.textContent, String(s.pred));
      assert.ok(els.predNote.textContent.includes(`true label ${s.trueLabel}`));
    }
    assert.deepStrictEqual(plain(seen), plain(M.misclassified));
    press("m");
    assert.strictEqual(A.getState().mistakeCursor, 0);
    assert.strictEqual(A.getState().sampleIndex, M.misclassified[0]);

    // Space toggles replay; arrows scrub; values clamp at both ends.
    A.setReplayState(false);
    A.setEpoch(45);
    press(" ");
    assert.strictEqual(A.getState().replaying, true);
    assert.strictEqual(els.replayBtn.getAttribute("aria-pressed"), "true");
    assert.strictEqual(A.getState().epoch, 0);
    A.advance(0.30);
    const midEpoch = A.getState().epoch;
    assert.ok(midEpoch >= 1 && midEpoch <= 4);
    press(" ");
    assert.strictEqual(A.getState().replaying, false);
    assert.strictEqual(els.replayLabel.textContent, "Replay");
    const paused = A.getState().epoch;
    A.advance(0.5);
    assert.strictEqual(A.getState().epoch, paused, "paused replay must not advance");
    press("ArrowRight");
    assert.strictEqual(A.getState().epoch, paused + 1);
    press("ArrowLeft");
    assert.strictEqual(A.getState().epoch, paused);
    A.setEpoch(0);
    press("ArrowLeft");
    assert.strictEqual(A.getState().epoch, 0);
    A.setEpoch(45);
    press("ArrowRight");
    assert.strictEqual(A.getState().epoch, 45);

    // Full screen via the Fullscreen API.
    press("f");
    assert.strictEqual(A.getState().fullscreen, true);
    assert.strictEqual(els.fsLabel.textContent, "Exit full screen");
    assert.strictEqual(els.fsBtn.getAttribute("aria-pressed"), "true");
    press("f");
    assert.strictEqual(A.getState().fullscreen, false);
    assert.strictEqual(els.fsLabel.textContent, "Full screen");

    // Help tooltip opens with ? and closes with Escape.
    press("?");
    assert.strictEqual(A.getState().shortcutsOpen, true);
    assert.strictEqual(els.shortcutsBtn.getAttribute("aria-expanded"), "true");
    press("Escape");
    assert.strictEqual(A.getState().shortcutsOpen, false);
    assert.strictEqual(els.shortcutsBtn.getAttribute("aria-expanded"), "false");

    // N also leaves the demo: start it, then press N.
    press("n");
    A.startDemo();
    assert.strictEqual(A.getState().demoActive, true);
    assert.strictEqual(A.getState().source, "demo");
    press("n");
    assert.strictEqual(A.getState().demoActive, false);
    assert.strictEqual(A.getState().source, "test");
  });

  test("preprocessing of known strokes and masks is centred and 0-1", () => {
    const empty = D.preprocessMask(new Float64Array(64 * 64), 64);
    assert.strictEqual(empty.empty, true);
    assert.strictEqual(empty.features.length, 144);
    assert.ok(Array.from(empty.features).every((v) => v === 0));

    // A faint mask below the alpha floor is treated as empty.
    const faint = new Float64Array(64 * 64).fill(0.02);
    assert.strictEqual(D.preprocessMask(faint, 64).empty, true);

    // Vertical bar: 10 rows, 1 column patch, centred by mass on the 12x12 grid.
    const vertical = D.preprocessMask(rectMask(64, 30, 10, 34, 54), 64);
    assert.strictEqual(vertical.empty, false);
    assert.deepStrictEqual(plain(vertical.patch), [1, 10]);
    assert.strictEqual(vertical.features.length, 144);
    approx(Math.max(...vertical.features), 1, 1e-12);
    const vc = featuresCom(vertical.features);
    approx(vc.cx, 6.0, 0.25, "vertical COM x");
    approx(vc.cy, 6.0, 0.25, "vertical COM y");
    assert.ok(vc.rows >= 9 && vc.cols <= 2, `vertical bar should be tall, got rows=${vc.rows} cols=${vc.cols}`);
    assert.ok(Array.from(vertical.features).every((v) => v >= 0 && v <= 1));

    // Horizontal bar: transpose shape, COM still in the centre.
    const horizontal = D.preprocessMask(rectMask(64, 8, 28, 56, 32), 64);
    assert.deepStrictEqual(plain(horizontal.patch), [10, 1]);
    const hc = featuresCom(horizontal.features);
    approx(hc.cx, 6.0, 0.25, "horizontal COM x");
    approx(hc.cy, 6.0, 0.25, "horizontal COM y");
    assert.ok(hc.cols >= 9 && hc.rows <= 2, `horizontal bar should be wide, got rows=${hc.rows} cols=${hc.cols}`);

    // A square blob in the corner is cropped, scaled to 10x10 and centred.
    const corner = D.preprocessMask(rectMask(64, 1, 2, 13, 14), 64);
    assert.deepStrictEqual(plain(corner.patch), [10, 10]);
    const cc = featuresCom(corner.features);
    approx(cc.cx, 6.0, 0.2, "corner blob COM x");
    approx(cc.cy, 6.0, 0.2, "corner blob COM y");
    assert.ok(cc.rows >= 9 && cc.cols >= 9);

    // Normalising to 0-1 removes absolute brightness differences.
    const dim = D.preprocessMask(rectMask(64, 30, 10, 34, 54, 0.4), 64);
    let maxDelta = 0;
    for (let i = 0; i < 144; i++) maxDelta = Math.max(maxDelta, Math.abs(dim.features[i] - vertical.features[i]));
    assert.ok(maxDelta < 1e-9, "contrast scaling should normalise away");

    // Stroke -> raster -> 12x12 on a vertical stroke.
    const strokePrep = D.preprocessStrokes([[{ x: 160, y: 40 }, { x: 160, y: 280 }]]);
    assert.strictEqual(strokePrep.empty, false);
    assert.strictEqual(strokePrep.features.length, 144);
    const sc = featuresCom(strokePrep.features);
    approx(sc.cx, 6.0, 0.35, "stroke COM x");
    approx(sc.cy, 6.0, 0.35, "stroke COM y");
    assert.ok(sc.rows > sc.cols, "a vertical stroke should produce a vertical 12x12 shape");
    approx(Math.max(...strokePrep.features), 1, 1e-12);

    // The empty stroke list gives all zeros.
    const noStroke = D.preprocessStrokes([]);
    assert.strictEqual(noStroke.empty, true);
    assert.ok(Array.from(noStroke.features).every((v) => v === 0));
  });

  test("pre-recorded demo strokes classify as their intended digits", () => {
    assert.strictEqual(A.DEMO_DIGITS.length, 4);
    const labels = [];
    for (const digit of A.DEMO_DIGITS) {
      const pre = D.preprocessStrokes(digit.strokes);
      assert.strictEqual(pre.empty, false);
      const res = D.forward(pre.features);
      labels.push(res.pred);
      assert.strictEqual(res.pred, Number(digit.label), `demo digit ${digit.label} was classified as ${res.pred}`);
      assert.ok(res.confidence > 0.6, `demo digit ${digit.label} confidence too low: ${res.confidence}`);
    }
    notes.push(`demo digits ${A.DEMO_DIGITS.map((d) => d.label).join(", ")} classified as ${labels.join(", ")}`);

    // Animation state machine advances through drawing -> hold -> next digit.
    A.setEpoch(45);
    A.loadSample(13, "test", "boot");
    A.startDemo();
    let s = A.getState();
    assert.strictEqual(s.demoActive, true);
    assert.strictEqual(s.demoIndex, 0);
    assert.strictEqual(s.source, "demo");
    assert.strictEqual(els.undoBtn.disabled, true);
    A.advance(1.5);
    s = A.getState();
    assert.strictEqual(s.demoActive, true);
    assert.strictEqual(s.demoIndex, 0);
    assert.strictEqual(s.demoPhase, "hold");
    assert.strictEqual(s.pred, 0);
    assert.strictEqual(s.netParticles > 0, true);
    assert.strictEqual(s.netEdges > 0, true);
    A.advance(2.0);
    s = A.getState();
    assert.strictEqual(s.demoActive, true);
    assert.strictEqual(s.demoIndex, 1);
    press("Escape");
    s = A.getState();
    assert.strictEqual(s.demoActive, false);
    assert.strictEqual(els.demoLabel.textContent, "Play demo");
    assert.strictEqual(s.source, "demo");
    assert.strictEqual(els.undoBtn.disabled, true);
    assert.ok(els.padMode.textContent === "Demo drawing", `padMode after stopping demo: ${els.padMode.textContent}`);
    // Clearing a stopped demo never archives it.
    const before = A.getState().myTestsCount;
    els.clearBtn.click();
    assert.strictEqual(A.getState().myTestsCount, before);
    assert.strictEqual(A.getState().source, "blank");
  });

  /* ---------------------------------------------------------------- runner */

  let passed = 0;
  let failed = 0;
  for (const t of tests) {
    try {
      await t.fn();
      passed++;
      console.log(`PASS  ${t.name}`);
    } catch (err) {
      failed++;
      console.error(`FAIL  ${t.name}`);
      console.error(`      ${err && err.stack ? err.stack.split("\n").slice(0, 4).join("\n      ") : err}`);
    }
  }
  console.log("");
  for (const n of notes) console.log(`note  ${n}`);
  console.log("");
  console.log("Node tests use a mock DOM and a mock canvas; they do not exercise real browser rendering.");
  console.log(`${passed} passed, ${failed} failed`);
  if (failed > 0) process.exit(1);
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
