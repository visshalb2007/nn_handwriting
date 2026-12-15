/* Model registry and lazy loading with in-memory caching.
 * Only the registry and the active recognition model are fetched; other packs
 * load on first use and stay cached for subsequent mode switches.
 */

import {
  decodeCheckpoint,
  decodeImageFeatures,
  flattenPackParams,
  forward,
} from "./nn.js";

export class ModelStore {
  constructor(registryUrl) {
    this.registryUrl = registryUrl;
    this.registry = null;
    this.entries = new Map();
    this.sessions = new Map();
    this.loading = new Map();
    this.fetchLog = [];
  }

  async init() {
    if (this.registry) return this.registry;
    const response = await fetch(this.registryUrl, { cache: "no-cache" });
    if (!response.ok) throw new Error(`Could not load model registry (${response.status})`);
    this.registry = await response.json();
    for (const entry of this.registry.modes) this.entries.set(entry.id, entry);
    return this.registry;
  }

  getEntry(modeId) {
    const entry = this.entries.get(modeId);
    if (!entry) throw new Error(`Unknown recognition mode: ${modeId}`);
    return entry;
  }

  modeIds() {
    return Array.from(this.entries.keys());
  }

  isLoaded(modeId) {
    return this.sessions.has(modeId);
  }

  async loadSession(modeId) {
    if (this.sessions.has(modeId)) return this.sessions.get(modeId);
    if (this.loading.has(modeId)) return this.loading.get(modeId);
    const entry = this.getEntry(modeId);
    const url = new URL(entry.file, this.registryUrl).href;
    const promise = (async () => {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`Could not load ${modeId} model (${response.status})`);
      const pack = await response.json();
      const session = createSession(pack, entry);
      this.sessions.set(modeId, session);
      this.fetchLog.push({ modeId, url, bytes: Number(response.headers.get("content-length")) || 0 });
      return session;
    })();
    this.loading.set(modeId, promise);
    try {
      return await promise;
    } finally {
      this.loading.delete(modeId);
    }
  }
}

export function createSession(pack, entry) {
  const meta = pack.meta;
  const layers = meta.architecture.slice();
  const finalEpoch = meta.final_epoch;
  const side = meta.input_side;
  const classes = pack.classes.slice();
  const scale = Number(meta.checkpoint_scale) || 4096;
  const topParams = flattenPackParams(pack.weights, pack.biases, layers);
  const checkpointCache = new Map();
  checkpointCache.set(finalEpoch, topParams);
  const featureCache = new Map();
  const sampleById = new Map();
  for (const sample of pack.samples) sampleById.set(sample.id, sample);

  function getParams(epoch) {
    const e = Math.max(0, Math.min(finalEpoch, Math.round(Number(epoch) || 0)));
    if (checkpointCache.has(e)) return checkpointCache.get(e);
    const entry = pack.history[e];
    if (!entry || !entry.params_b64) {
      throw new Error(`Missing checkpoint for epoch ${e}`);
    }
    const flat = decodeCheckpoint(entry.params_b64, layers, scale);
    checkpointCache.set(e, flat);
    return flat;
  }

  function getFeatures(sample) {
    if (featureCache.has(sample.id)) return featureCache.get(sample.id);
    let features;
    if (sample.features) features = Float64Array.from(sample.features);
    else features = decodeImageFeatures(sample.image_b64, side);
    if (features.length !== layers[0]) throw new Error("Sample feature length does not match model input");
    featureCache.set(sample.id, features);
    return features;
  }

  function inferFeatures(features, epoch = finalEpoch) {
    return forward(getParams(epoch), features, layers);
  }

  function inferSample(sampleOrId, epoch = finalEpoch) {
    const sample = typeof sampleOrId === "number" ? sampleById.get(sampleOrId) : sampleOrId;
    if (!sample) throw new Error(`Unknown sample: ${sampleOrId}`);
    return forward(getParams(epoch), getFeatures(sample), layers);
  }

  return {
    id: meta.id,
    entry,
    pack,
    meta,
    layers,
    classes,
    classNames: meta.class_names || classes,
    classCount: classes.length,
    side,
    finalEpoch,
    history: pack.history,
    topParams,
    error: null,
    getParams,
    getFeatures,
    inferFeatures,
    inferSample,
    sampleById,
    samples: pack.samples,
    explorer: pack.explorer,
    evaluation: pack.evaluation,
    isFinalEpoch(epoch) {
      return Math.round(Number(epoch)) === finalEpoch;
    },
    epochLabel(epoch) {
      return Math.round(Number(epoch)) === finalEpoch ? "final weights" : `epoch ${Math.round(Number(epoch))} checkpoint`;
    },
  };
}
