/* Small DOM/formatting helpers shared by the browser modules. */

export const $ = (id) => document.getElementById(id);
export const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));
export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
export const pad2 = (n) => String(n).padStart(2, "0");
export const pad3 = (n) => String(n).padStart(3, "0");
export const MINUS = "\u2212";

export function formatProb(p) {
  return p >= 0.001 ? (p * 100).toFixed(1) + "%" : "<0.1%";
}
export function formatConfidence(p) {
  return (p * 100).toFixed(2) + "%";
}
export function formatPercent(p, digits = 1) {
  return (p * 100).toFixed(digits) + "%";
}
export function formatSigned(v, digits = 4) {
  const sign = v < 0 ? MINUS : "+";
  return sign + Math.abs(v).toFixed(digits);
}
export function formatDelta(v, digits = 4) {
  if (v === null || v === undefined) return "\u0394 \u2014";
  return "\u0394 " + formatSigned(v, digits);
}
export function formatCount(n) {
  return Number(n).toLocaleString("en-US");
}
export function formatBytes(n) {
  if (!n) return "0 B";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}
export function rgba(rgb, alpha) {
  return `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${clamp(alpha, 0, 1).toFixed(3)})`;
}
export function mixRgbArrays(a, b, t) {
  const k = clamp(t, 0, 1);
  return [Math.round(a[0] + (b[0] - a[0]) * k), Math.round(a[1] + (b[1] - a[1]) * k), Math.round(a[2] + (b[2] - a[2]) * k)];
}
export function cssRgb(rgb) {
  return `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
}
export function setText(el, text) {
  if (el && el.textContent !== text) el.textContent = text;
}
export function setHidden(el, hidden) {
  if (el) el.hidden = !!hidden;
}
export function setClass(el, name, on) {
  if (el) el.classList.toggle(name, !!on);
}

export function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

/** Multiply class probabilities for single-case models by 100 for margin displays. */
export function formatMargin(gap) {
  const pts = gap * 100;
  return `${pts.toFixed(1)} pts`;
}

export function isLowercaseLabel(label) {
  return typeof label === "string" && label.length === 1 && label === label.toLowerCase() && label !== label.toUpperCase();
}

export function nowMs() {
  return typeof performance !== "undefined" && performance.now ? performance.now() : Date.now();
}

/** Simple rAF throttle for pointer-driven drawing updates. */
export function throttle(fn, ms) {
  let last = 0;
  return (...args) => {
    const t = nowMs();
    if (t - last >= ms) {
      last = t;
      fn(...args);
    }
  };
}
