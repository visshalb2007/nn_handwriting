#!/usr/bin/env node
"use strict";

/*
 * Node test suite for the character playground core (no browser/DOM needed).
 *
 * Covers:
 *  - registry/model-pack/config consistency for all four recognition modes,
 *  - label maps and output indices,
 *  - JS float64 inference vs Python reference probabilities for every embedded
 *    held-out sample (writes pred.json),
 *  - real per-epoch checkpoints: JS at each epoch vs Python probe probabilities,
 *  - preprocessing of synthetic masks on 12x12 and 20x20 grids,
 *  - forward/softmax/weight/bias helpers and quantized checkpoint decoding,
 *  - evaluation statistics and explorer metadata.
 *
 * Real CSS layout, Canvas2D rasterization, pointer drawing, replay UI, demo
 * playback and keyboard shortcuts are exercised in test_browser.py (Playwright).
 */

const fs = require("fs");
const path = require("path");
const assert = require("assert");
const { pathToFileURL } = require("url");

const ROOT = __dirname;
const MODELS_DIR = path.join(ROOT, "assets", "models");
const CONFIG_PATH = path.join(ROOT, "configs", "models.json");
const PRED_PATH = path.join(ROOT, "pred.json");
const TOL = 1e-6;
const plain = (v) => JSON.parse(JSON.stringify(v));
const approx = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, `${msg || "approx"}: expected ${b} +/- ${tol}, got ${a}`);

const tests = [];
const notes = [];
const test = (name, fn) => tests.push({ name, fn });

function readJson(p) {
  return JSON.parse(fs.readFileSync(p, "utf8"));
}

function makeRectMask(size, x0, y0, x1, y1, value = 1) {
  const mask = new Float64Array(size * size);
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) mask[y * size + x] = value;
  return mask;
}

function featureStats(features, gridSide) {
  let total = 0, sx = 0, sy = 0, rows = 0, cols = 0;
  const rowHas = new Array(gridSide).fill(false);
  const colHas = new Array(gridSide).fill(false);
  for (let r = 0; r < gridSide; r++) {
    for (let c = 0; c < gridSide; c++) {
      const v = features[r * gridSide + c];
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

async function main() {
  const nn = await import(pathToFileURL(path.join(ROOT, "app", "nn.js")).href);
  const pre = await import(pathToFileURL(path.join(ROOT, "app", "preprocess.js")).href);
  const reg = await import(pathToFileURL(path.join(ROOT, "app", "registry.js")).href);
  const weightsMod = await import(pathToFileURL(path.join(ROOT, "app", "weights.js")).href);

  const registry = readJson(path.join(MODELS_DIR, "registry.json"));
  const configs = readJson(CONFIG_PATH).models;
  const order = ["digits", "upper", "lower", "mixed"];
  const entryById = new Map(registry.modes.map((m) => [m.id, m]));
  const sessions = {};
  const packs = {};
  for (const id of order) {
    const entry = entryById.get(id);
    const pack = readJson(path.join(MODELS_DIR, `${id}.json`));
    packs[id] = pack;
    sessions[id] = reg.createSession(pack, entry);
  }

  /* ---------------------------------------------------------------- tests */

  test("registry, packs and configs agree for all four recognition modes", () => {
    assert.deepStrictEqual(registry.modes.map((m) => m.id), order);
    assert.strictEqual(registry.schema, 2);
    for (const id of order) {
      const entry = entryById.get(id);
      const pack = packs[id];
      const cfg = configs[id];
      assert.strictEqual(entry.file, `${id}.json`);
      assert.strictEqual(entry.accuracy, pack.meta.test_accuracy);
      assert.strictEqual(entry.class_count, cfg.classes.length);
      assert.strictEqual(entry.architecture.join(","), pack.meta.architecture.join(","));
      assert.strictEqual(entry.eval_name, pack.meta.eval_name);
      assert.deepStrictEqual(plain(pack.classes), cfg.classes);
      assert.deepStrictEqual(plain(pack.meta.classes), cfg.classes);
      assert.strictEqual(pack.id, id);
      assert.strictEqual(pack.schema, 2);
      assert.strictEqual(pack.meta.version, "2.0.0");
      assert.strictEqual(pack.meta.dtype, "float64");
      assert.strictEqual(pack.meta.class_count, cfg.classes.length);
      assert.strictEqual(pack.meta.input_side, cfg.input_side);
      assert.strictEqual(pack.meta.architecture[0], cfg.input_side * cfg.input_side);
      assert.strictEqual(sessions[id].classes.length, new Set(pack.classes).size, "classes must be unique");
    }
    assert.deepStrictEqual(plain(packs.digits.classes), ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]);
    assert.deepStrictEqual(plain(packs.upper.classes), "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split(""));
    assert.deepStrictEqual(plain(packs.lower.classes), "abcdefghijklmnopqrstuvwxyz".split(""));
    assert.deepStrictEqual(plain(packs.mixed.classes), ("ABCDEFGHIJKLMNOPQRSTUVWXYZ" + "abcdefghijklmnopqrstuvwxyz").split(""));
    assert.strictEqual(packs.digits.meta.input_side, 12);
    assert.strictEqual(packs.digits.meta.architecture[0], 144);
    for (const id of ["upper", "lower", "mixed"]) {
      assert.strictEqual(packs[id].meta.input_side, 20);
      assert.strictEqual(packs[id].meta.architecture[0], 400);
      assert.strictEqual(packs[id].meta.preprocess.target_extent, 16);
      assert.strictEqual(packs[id].meta.preprocess.grid_side, 20);
      assert.strictEqual(packs[id].meta.eval_metric_key, "val");
      assert.strictEqual(packs[id].meta.eval_name, "Val");
      assert.strictEqual(packs[id].meta.group, "alphabet");
    }
    assert.strictEqual(packs.digits.meta.group, "digits");
    assert.strictEqual(packs.digits.meta.eval_metric_key, "test");
    assert.strictEqual(packs.digits.meta.upsample_factor, 1.5);
    assert.strictEqual(packs.upper.meta.architecture.join(","), "400,96,48,26");
    assert.strictEqual(packs.lower.meta.architecture.join(","), "400,96,48,26");
    assert.strictEqual(packs.mixed.meta.architecture.join(","), "400,128,64,52");
  });

  test("JS inference matches Python reference probabilities for every embedded held-out sample (writes pred.json)", () => {
    const report = { source: "test.cjs", tolerance: TOL, modes: {} };
    let totalSamples = 0;
    for (const id of order) {
      const session = sessions[id];
      const pack = packs[id];
      let maxAbs = 0;
      let maxSumErr = 0;
      let argmaxMismatches = 0;
      let correct = 0;
      for (const sample of pack.samples) {
        const inf = session.inferSample(sample, session.finalEpoch);
        assert.strictEqual(inf.probs.length, session.classCount);
        let rowDiff = 0;
        let sum = 0;
        for (let c = 0; c < session.classCount; c++) {
          assert.ok(Number.isFinite(inf.probs[c]) && inf.probs[c] >= 0 && inf.probs[c] <= 1);
          rowDiff = Math.max(rowDiff, Math.abs(inf.probs[c] - sample.probs[c]));
          sum += inf.probs[c];
        }
        maxAbs = Math.max(maxAbs, rowDiff);
        maxSumErr = Math.max(maxSumErr, Math.abs(sum - 1));
        if (inf.pred !== sample.pred) argmaxMismatches++;
        assert.strictEqual(inf.pred, sample.pred, `${id} sample ${sample.id}: JS argmax differs from stored reference`);
        assert.strictEqual(session.classes[inf.pred], sample.pred_label);
        assert.strictEqual(inf.pred === sample.label_index, sample.correct, `${id} sample ${sample.id}: correctness flag`);
        if (sample.correct) correct++;
      }
      assert.ok(maxAbs < TOL, `${id}: JS vs Python max diff ${maxAbs} exceeds ${TOL}`);
      assert.ok(maxSumErr < 1e-12, `${id}: probability rows must sum to 1`);
      assert.strictEqual(argmaxMismatches, 0);
      const embeddedAcc = correct / pack.samples.length;
      report.modes[id] = {
        embedded_samples: pack.samples.length,
        embedded_accuracy: Number(embeddedAcc.toFixed(6)),
        max_abs_diff_vs_python: Number(maxAbs.toExponential(3)),
        max_row_sum_error: Number(maxSumErr.toExponential(3)),
        argmax_mismatches: argmaxMismatches,
        full_test_samples: pack.evaluation.samples,
        full_test_accuracy: pack.evaluation.accuracy,
        final_epoch: pack.meta.final_epoch,
      };
      totalSamples += pack.samples.length;
      notes.push(`${id}: ${pack.samples.length} embedded samples, JS vs Python max |dp| = ${maxAbs.toExponential(2)}, argmax mismatches 0, full test acc ${(pack.evaluation.accuracy * 100).toFixed(2)}%`);
    }
    report.digits_predictions = (() => {
      const p = readJson(path.join(MODELS_DIR, "digits.json"));
      const s = sessions.digits;
      return p.samples.map((sample) => {
        const inf = s.inferSample(sample, s.finalEpoch);
        return {
          id: sample.id,
          true: sample.label,
          predicted: sample.pred_label,
          max_abs_diff: Number(Math.max(...Array.from(inf.probs, (v, c) => Math.abs(v - sample.probs[c]))).toExponential(3)),
          probabilities: Array.from(inf.probs, (v) => Number(v.toFixed(10))),
        };
      });
    })();
    fs.writeFileSync(PRED_PATH, JSON.stringify(report, null, 2) + "\n", "utf8");
    notes.push(`wrote pred.json (${totalSamples} embedded samples checked across ${order.length} models)`);
  });

  test("every epoch checkpoint is real: JS replay matches Python probe probabilities at all epochs", () => {
    for (const id of order) {
      const session = sessions[id];
      const pack = packs[id];
      const probeId = pack.meta.checkpoint_probe_sample_id;
      assert.strictEqual(typeof probeId, "number");
      const sample = session.sampleById.get(probeId);
      assert.ok(sample, "probe sample must exist");
      const features = session.getFeatures(sample);
      const finalEpoch = session.finalEpoch;
      assert.strictEqual(pack.history.length, finalEpoch + 1);
      assert.strictEqual(pack.history[finalEpoch].params_b64, null);
      assert.strictEqual(pack.history[finalEpoch].epoch, finalEpoch);
      assert.strictEqual(session.getParams(finalEpoch), session.topParams);
      let maxDiff = 0;
      let changed = 0;
      let prevProbs = null;
      for (let e = 0; e <= finalEpoch; e++) {
        const entry = pack.history[e];
        assert.strictEqual(entry.epoch, e);
        assert.ok(Array.isArray(entry.probe_probs) && entry.probe_probs.length === session.classCount);
        if (e < finalEpoch) {
          assert.ok(typeof entry.params_b64 === "string" && entry.params_b64.length > 100);
        }
        const params = session.getParams(e);
        const inf = nn.forward(params, features, session.layers);
        for (let c = 0; c < session.classCount; c++) {
          maxDiff = Math.max(maxDiff, Math.abs(inf.probs[c] - entry.probe_probs[c]));
        }
        if (prevProbs) {
          let d = 0;
          for (let c = 0; c < session.classCount; c++) d = Math.max(d, Math.abs(inf.probs[c] - prevProbs[c]));
          if (d > 1e-5) changed++;
        }
        prevProbs = inf.probs;
      }
      assert.ok(maxDiff < TOL, `${id}: checkpoint replay vs Python probe max diff ${maxDiff}`);
      assert.ok(changed >= 2, `${id}: checkpoints must change across epochs (changed ${changed} times)`);
      // Epoch 0 checkpoint must differ from the final top-level weights.
      const p0 = session.getParams(0);
      let diffFinal = 0;
      for (let i = 0; i < p0.length; i++) diffFinal = Math.max(diffFinal, Math.abs(p0[i] - session.topParams[i]));
      assert.ok(diffFinal > 1e-3, `${id}: epoch 0 checkpoint should differ from final weights`);
      // Real metrics in history should not be constant placeholders.
      const accs = pack.history.map((h) => (id === "digits" ? h.test_acc : h.val_acc));
      assert.ok(Math.max(...accs) - Math.min(...accs) > 0.2, `${id}: history accuracy should evolve`);
      notes.push(`${id}: ${finalEpoch + 1} epochs (0..${finalEpoch}), JS replay vs Python probe max |dp| = ${maxDiff.toExponential(2)}`);
    }
  });

  test("checkpoint decoding validates length and reproduces quantized weights", () => {
    const session = sessions.digits;
    assert.throws(() => nn.decodeCheckpoint("AAAA", session.layers, 4096), /byte length|does not match/i);
    const pack = packs.upper;
    const flat = nn.decodeCheckpoint(pack.history[0].params_b64, pack.meta.architecture, pack.meta.checkpoint_scale);
    const { wOff, bOff, total } = nn.layerOffsets(pack.meta.architecture);
    assert.strictEqual(flat.length, total);
    const layers = pack.meta.architecture;
    // getWeight/getBias accessors must agree with the decoded flat layout.
    const w = nn.getWeight(flat, layers, 1, 3, 7);
    assert.strictEqual(w, flat[wOff[1] + 3 * layers[2] + 7]);
    const b = nn.getBias(flat, layers, 2, 5);
    assert.strictEqual(b, flat[bOff[1] + 5]);
    // 64x64 zero mask is empty on both grids.
    assert.strictEqual(nn.argmax([0.1, 0.7, 0.2]), 1);
  });

  test("preprocessing masks: 12x12 digits and 20x20 letters are normalised and centred", () => {
    for (const spec of [
      { side: 12, target: 10, barLen: 10, minSpan: 9, cornerPatch: [10, 10] },
      { side: 20, target: 16, barLen: 16, minSpan: 15, cornerPatch: [16, 16] },
    ]) {
      const { side, target, barLen, minSpan, cornerPatch } = spec;
      const center = side / 2;
      const cells = side * side;
      const empty = pre.preprocessMask(new Float64Array(64 * 64), 64, side, target);
      assert.strictEqual(empty.empty, true);
      assert.strictEqual(empty.features.length, cells);
      assert.ok(Array.from(empty.features).every((v) => v === 0));
      assert.deepStrictEqual(plain(empty.com), [center, center]);
      const faint = pre.preprocessMask(new Float64Array(64 * 64).fill(0.02), 64, side, target);
      assert.strictEqual(faint.empty, true);

      // Vertical bar: 4px wide, 44px tall -> 1 x target patch.
      const vertical = pre.preprocessMask(makeRectMask(64, 30, 10, 34, 54), 64, side, target);
      assert.strictEqual(vertical.empty, false);
      assert.deepStrictEqual(plain(vertical.patch), [1, barLen]);
      assert.strictEqual(vertical.features.length, cells);
      approx(Math.max(...vertical.features), 1, 1e-12, "peak normalised to 1");
      assert.ok(Array.from(vertical.features).every((v) => v >= 0 && v <= 1));
      const vc = featureStats(vertical.features, side);
      approx(vc.cx, center, 0.3, `vertical COM x on ${side} grid`);
      approx(vc.cy, center, 0.3, `vertical COM y on ${side} grid`);
      assert.ok(vc.rows >= minSpan && vc.cols <= 2, `vertical bar on ${side} grid should be tall: rows=${vc.rows}, cols=${vc.cols}`);

      // Horizontal bar: transpose.
      const horizontal = pre.preprocessMask(makeRectMask(64, 8, 28, 56, 32), 64, side, target);
      assert.deepStrictEqual(plain(horizontal.patch), [barLen, 1]);
      const hc = featureStats(horizontal.features, side);
      approx(hc.cx, center, 0.3, `horizontal COM x on ${side} grid`);
      approx(hc.cy, center, 0.3, `horizontal COM y on ${side} grid`);
      assert.ok(hc.cols >= minSpan && hc.rows <= 2, `horizontal bar on ${side} grid should be wide`);

      // Square blob in the corner: cropped, scaled to target x target, centred.
      const corner = pre.preprocessMask(makeRectMask(64, 1, 2, 13, 14), 64, side, target);
      assert.deepStrictEqual(plain(corner.patch), cornerPatch);
      const cc = featureStats(corner.features, side);
      approx(cc.cx, center, 0.25, `corner blob COM x on ${side} grid`);
      approx(cc.cy, center, 0.25, `corner blob COM y on ${side} grid`);
      assert.ok(cc.rows >= minSpan && cc.cols >= minSpan);

      // Aspect ratio is preserved: 36 x 4 blob -> long side target, short side rounded proportionally.
      const wide = pre.preprocessMask(makeRectMask(64, 10, 30, 46, 34), 64, side, target);
      assert.strictEqual(wide.patch[0], target);
      assert.strictEqual(wide.patch[1], Math.max(1, Math.min(target, Math.round((4 * target) / 36))));

      // Brightness scaling normalises away.
      const dim = pre.preprocessMask(makeRectMask(64, 30, 10, 34, 54, 0.4), 64, side, target);
      let maxDelta = 0;
      for (let i = 0; i < cells; i++) maxDelta = Math.max(maxDelta, Math.abs(dim.features[i] - vertical.features[i]));
      assert.ok(maxDelta < 1e-9, "contrast scaling should normalise away");

      // Aspect ratio extreme: 1px thin mask still yields a valid non-empty vector.
      const thin = pre.preprocessMask(makeRectMask(64, 32, 5, 33, 60), 64, side, target);
      assert.strictEqual(thin.patch[0], 1);
      assert.strictEqual(thin.patch[1], target);
    }
    // Weight color encoding: strongest cells use pure palette endpoints.
    assert.deepStrictEqual(plain(weightsMod.heatColor(3, 3)), [255, 154, 77]);
    assert.deepStrictEqual(plain(weightsMod.heatColor(-3, 3)), [79, 195, 247]);
    assert.deepStrictEqual(plain(weightsMod.heatColor(0, 3)), [41, 33, 25]);
  });

  test("evaluation metrics and explorer metadata are consistent with held-out test counts", () => {
    const expectedTestSamples = { digits: 360, upper: 31346, lower: 27059, mixed: 58405 };
    for (const id of order) {
      const pack = packs[id];
      const ev = pack.evaluation;
      const n = sessions[id].classCount;
      assert.strictEqual(ev.samples, expectedTestSamples[id]);
      assert.strictEqual(pack.meta.test_samples, expectedTestSamples[id]);
      assert.strictEqual(ev.samples, pack.meta.test_samples);
      assert.strictEqual(ev.confusion_matrix.length, n);
      let total = 0, trace = 0;
      const support = new Array(n).fill(0);
      for (let t = 0; t < n; t++) {
        assert.strictEqual(ev.confusion_matrix[t].length, n);
        let rowSupport = 0;
        for (let p = 0; p < n; p++) {
          const v = ev.confusion_matrix[t][p];
          assert.ok(Number.isInteger(v) && v >= 0);
          total += v;
          rowSupport += v;
          if (t === p) trace += v;
        }
        support[t] = rowSupport;
        assert.strictEqual(ev.per_class[t].support, rowSupport);
        assert.strictEqual(ev.per_class[t].index, t);
        assert.strictEqual(ev.per_class[t].label, pack.classes[t]);
        assert.strictEqual(ev.per_class[t].correct, ev.confusion_matrix[t][t]);
        assert.strictEqual(ev.per_class[t].errors, rowSupport - ev.confusion_matrix[t][t]);
      }
      assert.strictEqual(total, ev.samples);
      approx(trace / total, ev.accuracy, 1e-6, `${id} accuracy = trace/sum`);
      approx(ev.accuracy, pack.meta.test_accuracy, 1e-7, `${id} meta test_accuracy`);
      const f1s = ev.per_class.map((c) => c.f1);
      approx(f1s.reduce((a, b) => a + b, 0) / n, ev.macro_f1, 1e-5, `${id} macro F1`);
      // Official accuracy sanity: the models must be genuinely trained (not random).
      assert.ok(ev.accuracy > 0.8, `${id} test accuracy unexpectedly low: ${ev.accuracy}`);
      // Confused pairs sorted by count and consistent with matrix.
      let prevCount = Infinity;
      for (const pair of ev.confused_pairs) {
        assert.ok(pair.count <= prevCount);
        prevCount = pair.count;
        assert.notStrictEqual(pair.true, pair.pred);
        assert.strictEqual(ev.confusion_matrix[pair.true][pair.pred], pair.count);
      }
      // Embedded explorer samples.
      const ex = pack.explorer;
      const samples = pack.samples;
      assert.strictEqual(ex.sample_count, samples.length);
      assert.ok(samples.length >= Math.min(300, ev.samples));
      assert.ok(samples.length < ev.samples || id === "digits", "alphabet packs embed a subset, not the full test split");
      const ids = new Set(samples.map((s) => s.id));
      assert.strictEqual(ids.size, samples.length);
      let embeddedErrors = 0;
      for (const s of samples) {
        assert.strictEqual(s.label, pack.classes[s.label_index]);
        assert.strictEqual(s.pred_label, pack.classes[s.pred]);
        assert.strictEqual(s.correct, s.pred === s.label_index);
        if (!s.correct) embeddedErrors++;
        approx(s.confidence, s.probs[s.pred], 1e-6);
      }
      assert.strictEqual(embeddedErrors, ex.misclassified_ids.length);
      for (const key of ["misclassified_ids", "correct_ids", "low_confidence_ids", "high_confidence_error_ids"]) {
        for (const sid of ex[key]) assert.ok(ids.has(sid), `${id}: bad explorer id ${sid} in ${key}`);
      }
      assert.strictEqual(ex.misclassified_ids.length + ex.correct_ids.length, samples.length);
      const perClassTotal = ex.per_class.reduce((a, c) => a + c.all.length, 0);
      assert.strictEqual(perClassTotal, samples.length);
      for (let c = 0; c < n; c++) {
        assert.strictEqual(ex.per_class[c].label, pack.classes[c]);
        if (id !== "digits") {
          assert.ok(ex.per_class[c].incorrect.length >= 1, `${id}: every embedded alphabet class should include errors`);
        }
        assert.ok(ex.per_class[c].correct.length >= 1, `${id}: every embedded class should include correct samples`);
        assert.strictEqual(ex.per_class[c].all.length, ex.per_class[c].correct.length + ex.per_class[c].incorrect.length);
      }
      // Diagnostics thresholds.
      for (const s of samples) {
        assert.strictEqual(s.is_low_confidence, s.confidence < 0.6 || s.top2_gap < 0.15);
        assert.strictEqual(s.is_high_confidence_error, !s.correct && s.confidence >= 0.9);
      }
      assert.ok(ev.low_confidence.count > 0);
      assert.ok(ev.high_confidence_errors.count > 0);
      if (id === "mixed") {
        assert.ok(ev.case_insensitive_letters, "mixed model reports EMNIST Letters case-insensitive accuracy");
        assert.strictEqual(ev.case_insensitive_letters.samples, 20800);
        assert.ok(ev.case_insensitive_letters.accuracy > 0.8);
      }
    }
  });

  /* --------------------------------------------------------------- runner */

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
      console.error(`      ${err && err.stack ? err.stack.split("\n").slice(0, 5).join("\n      ") : err}`);
    }
  }
  console.log("");
  for (const n of notes) console.log(`note  ${n}`);
  console.log("");
  console.log("Node tests cover the framework-free core modules and exported model packs; browser rendering and UI interactions are covered by test_browser.py.");
  console.log(`${passed} passed, ${failed} failed`);
  if (failed > 0) process.exit(1);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
