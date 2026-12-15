/* Animated pre-recorded demo: draws smooth stroke paths for the active mode.
 * The controller only advances the animation; the app renders each partial
 * stroke set and runs live inference through the current epoch's parameters.
 */

import { clamp } from "./ui.js";

export const DEMO_SPEED = 580; // logical pixels per second
export const DEMO_HOLD = 1.7; // seconds per completed demo glyph
export const DEMO_LIVE_INTERVAL = 0.075;
const TAU = Math.PI * 2;

export function smoothPolyline(points, perSegment = 9) {
  if (!points || points.length === 0) return [];
  if (points.length === 1) return [{ x: points[0].x ?? points[0][0], y: points[0].y ?? points[0][1] }];
  const pts = points.map((p) => (Array.isArray(p) ? { x: p[0], y: p[1] } : { x: p.x, y: p.y }));
  if (pts.length === 2) {
    const a = pts[0], b = pts[1];
    const steps = Math.max(2, Math.ceil(Math.hypot(b.x - a.x, b.y - a.y) / 9));
    const out = [];
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      out.push({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });
    }
    return out;
  }
  const out = [];
  const n = pts.length;
  const at = (i) => pts[clamp(i, 0, n - 1)];
  for (let i = 0; i < n - 1; i++) {
    const p0 = at(i - 1), p1 = at(i), p2 = at(i + 1), p3 = at(i + 2);
    for (let k = 0; k < perSegment; k++) {
      const t = k / perSegment;
      const t2 = t * t;
      const t3 = t2 * t;
      const x = 0.5 * (2 * p1.x + (-p0.x + p2.x) * t + (2 * p0.x - 5 * p1.x + 4 * p2.x - p3.x) * t2 + (-p0.x + 3 * p1.x - 3 * p2.x + p3.x) * t3);
      const y = 0.5 * (2 * p1.y + (-p0.y + p2.y) * t + (2 * p0.y - 5 * p1.y + 4 * p2.y - p3.y) * t2 + (-p0.y + 3 * p1.y - 3 * p2.y + p3.y) * t3);
      out.push({ x: clamp(x, 4, 316), y: clamp(y, 4, 316) });
    }
  }
  const last = pts[n - 1];
  out.push({ x: last.x, y: last.y });
  return out;
}

export class DemoController {
  constructor({ getTracks, onStart, onUpdate, onStateChange, onNeedTick }) {
    this.getTracks = getTracks || (() => []);
    this.onStart = onStart || (() => {});
    this.onUpdate = onUpdate || (() => {});
    this.onStateChange = onStateChange || (() => {});
    this.onNeedTick = onNeedTick || (() => {});
    this.active = false;
    this.phase = "idle"; // idle | drawing | hold
    this.index = 0;
    this.strokes = [];
    this._rawStrokes = [];
    this.strokeIndex = 0;
    this.segIndex = 0;
    this.holdLeft = 0;
    this.liveTimer = 0;
  }

  get tracks() {
    return this.getTracks();
  }

  start() {
    if (this.active) return;
    const tracks = this.tracks;
    if (!tracks || !tracks.length) return;
    this.active = true;
    this.onStateChange(true);
    this._begin(0);
    this.onNeedTick();
  }

  stop() {
    if (!this.active) return;
    this.active = false;
    this.phase = "idle";
    this.onStateChange(false);
  }

  toggle() {
    if (this.active) this.stop();
    else this.start();
  }

  _begin(index) {
    const tracks = this.tracks;
    const track = tracks[index % tracks.length];
    this.index = index % tracks.length;
    this.phase = "drawing";
    this.strokeIndex = 0;
    this.segIndex = 0;
    this.liveTimer = 0;
    this.holdLeft = 0;
    this._rawStrokes = track.strokes;
    this.strokes = [[{ x: track.strokes[0][0].x, y: track.strokes[0][0].y }]];
    this.onStart(this.index, track);
    this.onUpdate(this.strokes, track, this.index, { live: false, complete: false, begin: true });
  }

  _finish() {
    this.phase = "hold";
    this.holdLeft = DEMO_HOLD;
    const track = this.tracks[this.index];
    this.onUpdate(this.strokes, track, this.index, { live: false, complete: true });
  }

  /** Advance the drawing/hold state machine; returns true while active. */
  onFrame(dt) {
    if (!this.active) return false;
    if (this.phase === "hold") {
      this.holdLeft -= dt;
      if (this.holdLeft <= 0) this._begin((this.index + 1) % Math.max(1, this.tracks.length));
      return true;
    }
    if (this.phase !== "drawing") return true;
    const track = this.tracks[this.index];
    if (!track) {
      this.stop();
      return false;
    }
    let move = DEMO_SPEED * dt;
    let changed = false;
    let guard = 0;
    while (move > 0 && this.phase === "drawing" && guard++ < 4000) {
      const pts = track.strokes[this.strokeIndex];
      const next = pts[this.segIndex + 1];
      if (!next) {
        this.strokeIndex++;
        if (this.strokeIndex >= track.strokes.length) {
          this._finish();
          break;
        }
        this.segIndex = 0;
        const start = track.strokes[this.strokeIndex][0];
        this.strokes.push([{ x: start.x, y: start.y }]);
        changed = true;
        continue;
      }
      const current = this.strokes[this.strokes.length - 1];
      const last = current[current.length - 1];
      const dx = next.x - last.x;
      const dy = next.y - last.y;
      const dist = Math.hypot(dx, dy);
      if (dist <= move + 1e-9) {
        current.push({ x: next.x, y: next.y });
        this.segIndex++;
        move -= dist;
      } else {
        const f = move / dist;
        current.push({ x: last.x + dx * f, y: last.y + dy * f });
        move = 0;
      }
      changed = true;
    }
    if (changed) {
      this.liveTimer -= dt;
      const live = this.liveTimer <= 0;
      if (live) this.liveTimer = DEMO_LIVE_INTERVAL;
      this.onUpdate(this.strokes, track, this.index, { live, complete: false, begin: false });
    }
    return true;
  }
}
