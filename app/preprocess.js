/* Drawing preprocessing and canvas rendering helpers.
 * Strokes live in a 320x320 logical space. Raster ink -> bbox crop -> area
 * average the longest side to the model's target extent -> centre of mass
 * (sub-pixel bilinear deposit) in the grid -> peak-normalize to [0, 1].
 */

import { clamp } from "./ui.js";

export const PAD_SPACE = 320;
export const PAD_STROKE_WIDTH = 20;
export const RASTER_SIZE = 64;
export const ALPHA_FLOOR = 0.04;
export const PAD_DPR_CAP = 2;

export function emptyFeatures(gridSide) {
  return new Float64Array(gridSide * gridSide);
}

function areaAverageCrop(mask, size, x0, y0, width, height, outW, outH) {
  const out = new Float64Array(outW * outH);
  const cellW = width / outW;
  const cellH = height / outH;
  for (let oy = 0; oy < outH; oy++) {
    const sy0 = y0 + oy * cellH;
    const sy1 = sy0 + cellH;
    const iy0 = Math.floor(sy0);
    const iy1 = Math.ceil(sy1);
    for (let ox = 0; ox < outW; ox++) {
      const sx0 = x0 + ox * cellW;
      const sx1 = sx0 + cellW;
      const ix0 = Math.floor(sx0);
      const ix1 = Math.ceil(sx1);
      let sum = 0;
      for (let iy = iy0; iy < iy1; iy++) {
        if (iy < 0 || iy >= size) continue;
        const wy = Math.min(iy + 1, sy1) - Math.max(iy, sy0);
        if (wy <= 0) continue;
        for (let ix = ix0; ix < ix1; ix++) {
          if (ix < 0 || ix >= size) continue;
          const wx = Math.min(ix + 1, sx1) - Math.max(ix, sx0);
          if (wx > 0) sum += mask[iy * size + ix] * wx * wy;
        }
      }
      out[oy * outW + ox] = sum / (cellW * cellH);
    }
  }
  return out;
}

export function preprocessMask(mask, size, gridSide, targetExtent) {
  const S = size || Math.round(Math.sqrt(mask.length));
  const cells = gridSide * gridSide;
  const center = gridSide / 2;
  const target = clamp(targetExtent || gridSide - 2, 1, gridSide);
  const empty = {
    features: new Float64Array(cells),
    empty: true,
    bbox: null,
    patch: [0, 0],
    com: [center, center],
    shift: [0, 0],
    gridSide,
  };
  if (!mask || mask.length !== S * S || S < 1) return empty;

  let minX = S, minY = S, maxX = -1, maxY = -1;
  for (let y = 0; y < S; y++) {
    const row = y * S;
    for (let x = 0; x < S; x++) {
      if (mask[row + x] > ALPHA_FLOOR) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < 0) return empty;

  const bw = maxX - minX + 1;
  const bh = maxY - minY + 1;
  const longest = Math.max(bw, bh);
  const pw = clamp(Math.round((bw * target) / longest), 1, target);
  const ph = clamp(Math.round((bh * target) / longest), 1, target);
  const patch = areaAverageCrop(mask, S, minX, minY, bw, bh, pw, ph);

  let total = 0, sumX = 0, sumY = 0;
  for (let py = 0; py < ph; py++) {
    for (let px = 0; px < pw; px++) {
      const v = patch[py * pw + px];
      total += v;
      sumX += v * (px + 0.5);
      sumY += v * (py + 0.5);
    }
  }
  if (total <= 0) return empty;
  const comX = sumX / total;
  const comY = sumY / total;
  const shiftX = center - comX;
  const shiftY = center - comY;
  const out = new Float64Array(cells);
  for (let py = 0; py < ph; py++) {
    for (let px = 0; px < pw; px++) {
      const v = patch[py * pw + px];
      if (v <= 0) continue;
      const tx = px + shiftX;
      const ty = py + shiftY;
      const ix = Math.floor(tx);
      const iy = Math.floor(ty);
      const fx = tx - ix;
      const fy = ty - iy;
      const deposits = [
        [ix, iy, (1 - fx) * (1 - fy)],
        [ix + 1, iy, fx * (1 - fy)],
        [ix, iy + 1, (1 - fx) * fy],
        [ix + 1, iy + 1, fx * fy],
      ];
      for (const [cx, cy, weight] of deposits) {
        if (cx >= 0 && cx < gridSide && cy >= 0 && cy < gridSide) {
          out[cy * gridSide + cx] += v * weight;
        }
      }
    }
  }
  let maxV = 0;
  for (let i = 0; i < cells; i++) if (out[i] > maxV) maxV = out[i];
  if (maxV > 0) {
    for (let i = 0; i < cells; i++) out[i] = clamp(out[i] / maxV, 0, 1);
  }
  return {
    features: out,
    empty: maxV <= 0,
    bbox: { minX, minY, maxX, maxY },
    patch: [pw, ph],
    com: [comX, comY],
    shift: [shiftX, shiftY],
    gridSide,
  };
}

let rasterCanvas = null;
let rasterCtx = null;

function getRasterContext(size) {
  if (!rasterCanvas) {
    rasterCanvas = document.createElement("canvas");
    rasterCtx = rasterCanvas.getContext("2d", { willReadFrequently: true });
  }
  if (rasterCanvas.width !== size || rasterCanvas.height !== size) {
    rasterCanvas.width = size;
    rasterCanvas.height = size;
  }
  return rasterCtx;
}

/** Draw strokes as white ink on a black size x size raster and return red channel [0,1]. */
export function rasterizeStrokes(strokes, size = RASTER_SIZE, strokeWidth = PAD_STROKE_WIDTH) {
  const ctx = getRasterContext(size);
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, size, size);
  ctx.strokeStyle = "#fff";
  ctx.fillStyle = "#fff";
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  const k = size / PAD_SPACE;
  ctx.lineWidth = strokeWidth * k;
  for (const stroke of strokes) {
    if (!stroke || stroke.length === 0) continue;
    if (stroke.length === 1) {
      ctx.beginPath();
      ctx.arc(stroke[0].x * k, stroke[0].y * k, ctx.lineWidth / 2, 0, Math.PI * 2);
      ctx.fill();
      continue;
    }
    ctx.beginPath();
    ctx.moveTo(stroke[0].x * k, stroke[0].y * k);
    for (let i = 1; i < stroke.length; i++) ctx.lineTo(stroke[i].x * k, stroke[i].y * k);
    ctx.stroke();
  }
  const image = ctx.getImageData(0, 0, size, size).data;
  const mask = new Float64Array(size * size);
  for (let i = 0; i < size * size; i++) mask[i] = image[i * 4] / 255;
  return mask;
}

export function preprocessStrokes(strokes, gridSide, targetExtent, opts = {}) {
  const rasterSize = opts.rasterSize || RASTER_SIZE;
  const strokeWidth = opts.strokeWidth || PAD_STROKE_WIDTH;
  if (!strokes || strokes.length === 0) {
    return preprocessMask(new Float64Array(rasterSize * rasterSize), rasterSize, gridSide, targetExtent);
  }
  const mask = rasterizeStrokes(strokes, rasterSize, strokeWidth);
  return preprocessMask(mask, rasterSize, gridSide, targetExtent);
}

/* ------------------------------------------------------------- rendering */

export function mixRgb(a, b, t) {
  const k = clamp(t, 0, 1);
  return `rgb(${Math.round(a[0] + (b[0] - a[0]) * k)},${Math.round(a[1] + (b[1] - a[1]) * k)},${Math.round(a[2] + (b[2] - a[2]) * k)})`;
}

export function roundRectPath(ctx, x, y, w, h, r) {
  const rr = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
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
}

export function drawStrokesOnContext(ctx, strokes, scaleX, scaleY, color, lineWidthLogical, glow) {
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = lineWidthLogical * ((Math.abs(scaleX) + Math.abs(scaleY)) / 2);
  if (glow) {
    ctx.shadowColor = "rgba(255, 154, 77, 0.30)";
    ctx.shadowBlur = 10 * Math.abs(scaleX);
  }
  for (const stroke of strokes) {
    if (!stroke || stroke.length === 0) continue;
    if (stroke.length === 1) {
      ctx.beginPath();
      ctx.arc(stroke[0].x * scaleX, stroke[0].y * scaleY, ctx.lineWidth / 2, 0, Math.PI * 2);
      ctx.fill();
      continue;
    }
    ctx.beginPath();
    ctx.moveTo(stroke[0].x * scaleX, stroke[0].y * scaleY);
    for (let i = 1; i < stroke.length; i++) ctx.lineTo(stroke[i].x * scaleX, stroke[i].y * scaleY);
    ctx.stroke();
  }
  ctx.restore();
}

/** Render a gridSide x gridSide feature vector as rounded warm pixel tiles. */
export function drawFeatureBlock(ctx, features, gridSide, width, height, opts = {}) {
  const fillRatio = opts.fill === undefined ? 0.88 : opts.fill;
  const cell = (Math.min(width, height) * fillRatio) / gridSide;
  const gap = cell * 0.1;
  const span = cell * gridSide;
  const x0 = (width - span) / 2;
  const y0 = (height - span) / 2;
  const base = opts.base || [10, 10, 9];
  const ink = opts.ink || [242, 239, 232];
  for (let r = 0; r < gridSide; r++) {
    for (let c = 0; c < gridSide; c++) {
      const v = clamp(features[r * gridSide + c] || 0, 0, 1);
      const radius = Math.max(0.5, cell * 0.18);
      roundRectPath(ctx, x0 + c * cell + gap / 2, y0 + r * cell + gap / 2, cell - gap, cell - gap, radius);
      ctx.fillStyle = v <= 0.015 ? "#0e0e0d" : mixRgb(base, ink, 0.14 + v * 0.86);
      ctx.fill();
    }
  }
}

/** Compact raw-pixel thumbnail on a 2D canvas (used by sample and My Tests cards). */
export function drawThumbnail(ctx, features, gridSide, width, height, opts = {}) {
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = opts.bg || "#060606";
  ctx.fillRect(0, 0, width, height);
  if (!features || features.length !== gridSide * gridSide) return;
  drawFeatureBlock(ctx, features, gridSide, width, height, { fill: 0.82, base: [8, 8, 7] });
}
