/* Neural-network inference, checkpoint decoding and sample feature helpers.
 * Pure functions, shared by the browser app and Node tests. No DOM access.
 */

export const ACTIVE_THRESHOLD = 0.01;

export function layerOffsets(layers) {
  const nLayers = layers.length;
  const nWeights = nLayers - 1;
  const wOff = new Array(nWeights);
  const bOff = new Array(nWeights);
  let cursor = 0;
  for (let l = 0; l < nWeights; l++) {
    wOff[l] = cursor;
    cursor += layers[l] * layers[l + 1];
    bOff[l] = cursor;
    cursor += layers[l + 1];
  }
  return { wOff, bOff, total: cursor };
}

export function flattenPackParams(weights, biases, layers) {
  const { wOff, bOff, total } = layerOffsets(layers);
  const flat = new Float64Array(total);
  for (let l = 0; l < layers.length - 1; l++) {
    const W = weights[`W${l + 1}`];
    const b = biases[`b${l + 1}`];
    const nIn = layers[l];
    const nOut = layers[l + 1];
    if (!W || W.length !== nIn || !b || b.length !== nOut) {
      throw new Error(`Parameter shape mismatch at layer ${l + 1}`);
    }
    for (let i = 0; i < nIn; i++) {
      const row = W[i];
      if (row.length !== nOut) throw new Error(`Weight row mismatch at layer ${l + 1}`);
      for (let j = 0; j < nOut; j++) flat[wOff[l] + i * nOut + j] = row[j];
    }
    for (let j = 0; j < nOut; j++) flat[bOff[l] + j] = b[j];
  }
  return flat;
}

export function base64ToBytes(b64) {
  const bin = globalThis.atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

export function decodeCheckpoint(b64, layers, scale) {
  const bytes = base64ToBytes(b64);
  const { total } = layerOffsets(layers);
  if (bytes.length !== total * 2) {
    throw new Error(`Checkpoint byte length ${bytes.length} does not match architecture (${total * 2})`);
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const flat = new Float64Array(total);
  const inv = 1 / scale;
  for (let i = 0; i < total; i++) flat[i] = view.getInt16(i * 2, true) * inv;
  return flat;
}

export function decodeImageFeatures(b64, side) {
  const bytes = base64ToBytes(b64);
  if (bytes.length !== side * side) {
    throw new Error(`Image byte length ${bytes.length} does not match ${side}x${side}`);
  }
  const out = new Float64Array(bytes.length);
  for (let i = 0; i < bytes.length; i++) out[i] = bytes[i] / 255;
  return out;
}

export function getWeight(flat, layers, layer, from, to) {
  const { wOff } = layerOffsets(layers);
  return flat[wOff[layer] + from * layers[layer + 1] + to];
}

export function getBias(flat, layers, targetLayer, index) {
  const { bOff } = layerOffsets(layers);
  return flat[bOff[targetLayer - 1] + index];
}

export function getLayerWeights(flat, layers, layer, from, to) {
  const { wOff } = layerOffsets(layers);
  return flat[wOff[layer] + from * layers[layer + 1] + to];
}

function softmax(logits) {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
  const out = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - max);
    out[i] = e;
    sum += e;
  }
  for (let i = 0; i < logits.length; i++) out[i] /= sum;
  return out;
}

export function argmax(values) {
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
  return best;
}

export function sortedIndices(values) {
  const idx = Array.from({ length: values.length }, (_, i) => i);
  idx.sort((a, b) => values[b] - values[a] || a - b);
  return idx;
}

/**
 * Run one input through the MLP using flat parameter storage.
 * Returns pre-activations and activations for every layer plus softmax diagnostics.
 */
export function forward(flat, input, layers) {
  const nInput = layers[0];
  if (!input || input.length !== nInput) throw new Error(`forward expects ${nInput} inputs`);
  const { wOff, bOff } = layerOffsets(layers);
  const acts = [input instanceof Float64Array ? input : Float64Array.from(input)];
  const pres = [];
  let a = acts[0];
  const nWeights = layers.length - 1;
  for (let l = 0; l < nWeights; l++) {
    const nIn = layers[l];
    const nOut = layers[l + 1];
    const z = new Float64Array(nOut);
    const wo = wOff[l];
    const bo = bOff[l];
    for (let j = 0; j < nOut; j++) {
      let s = flat[bo + j];
      for (let i = 0; i < nIn; i++) s += a[i] * flat[wo + i * nOut + j];
      z[j] = s;
    }
    pres.push(z);
    let next;
    if (l < nWeights - 1) {
      next = new Float64Array(nOut);
      for (let j = 0; j < nOut; j++) next[j] = z[j] > 0 ? z[j] : 0;
    } else {
      next = softmax(z);
    }
    acts.push(next);
    a = next;
  }
  const probs = acts[acts.length - 1];
  const sorted = sortedIndices(probs);
  const pred = sorted[0];
  const confidence = probs[pred];
  const top2Gap = probs.length > 1 ? confidence - probs[sorted[1]] : 1;
  const activeCounts = [];
  activeCounts.push(countActive(acts[0]));
  for (let l = 1; l < acts.length - 1; l++) activeCounts.push(countActive(acts[l]));
  activeCounts.push(1);
  return {
    input: acts[0],
    pres,
    acts,
    probs,
    sorted,
    pred,
    confidence,
    top2Gap,
    activeCounts,
  };
}

function countActive(values) {
  let n = 0;
  for (let i = 0; i < values.length; i++) if (values[i] > ACTIVE_THRESHOLD) n++;
  return n;
}

/** Top incoming weighted signals to a neuron: w * activation_source. */
export function topIncoming(flat, layers, acts, layer, index, k = 3) {
  if (layer === 0) return [];
  const sourceActs = acts[layer - 1];
  const nIn = layers[layer - 1];
  const list = [];
  for (let i = 0; i < nIn; i++) {
    const w = getWeight(flat, layers, layer - 1, i, index);
    list.push({ from: i, weight: w, activation: sourceActs[i], signal: w * sourceActs[i] });
  }
  list.sort((a, b) => Math.abs(b.signal) - Math.abs(a.signal) || Math.abs(b.weight) - Math.abs(a.weight));
  return list.slice(0, k);
}

/** Top outgoing weighted signals from a neuron: w * activation_here, grouped by target layer. */
export function topOutgoing(flat, layers, acts, layer, index, k = 3) {
  if (layer >= layers.length - 1) return [];
  const a = acts[layer][index];
  const nOut = layers[layer + 1];
  const list = [];
  for (let j = 0; j < nOut; j++) {
    const w = getWeight(flat, layers, layer, index, j);
    list.push({ to: j, weight: w, activation: a, signal: w * a, targetActivation: acts[layer + 1][j] });
  }
  list.sort((a, b) => Math.abs(b.signal) - Math.abs(a.signal) || Math.abs(b.weight) - Math.abs(a.weight));
  return list.slice(0, k);
}

/** Weight/bias accessors for a trajectory or heatmap. */
export function weightSeriesAtEpoch(pack, layers, getParams, layer, from, to) {
  const series = [];
  for (let e = 0; e < pack.history.length; e++) {
    series.push(getWeight(getParams(e), layers, layer, from, to));
  }
  return series;
}

export function biasSeriesAtEpoch(pack, layers, getParams, targetLayer, index) {
  const series = [];
  for (let e = 0; e < pack.history.length; e++) {
    series.push(getBias(getParams(e), layers, targetLayer, index));
  }
  return series;
}
