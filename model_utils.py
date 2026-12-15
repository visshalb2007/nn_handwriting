"""Shared model-pack utilities: metrics, checkpoint encoding, explorer samples, registry.

A model pack (``assets/models/<id>.json``) is self-describing and shared by all
recognition modes. The final weights/biases are plain float arrays (rounded to
7 decimals); every history epoch except the last carries an int16-quantized
full-network checkpoint (base64) so the browser can genuinely run inference
with an earlier epoch's parameters during replay.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

PACK_SCHEMA = 2
LAYER_ORDER = ("W1", "b1", "W2", "b2", "W3", "b3")


def _round_list(values: np.ndarray, decimals: int) -> list:
    return [round(float(v), decimals) for v in values]


def round_nested(values: np.ndarray, decimals: int) -> list:
    if values.ndim == 1:
        return _round_list(values, decimals)
    return [round_nested(row, decimals) for row in values]


def layer_sizes(architecture: list[int]) -> list[int]:
    """Flat checkpoint size of each array in LAYER_ORDER for an MLP architecture."""
    n0, n1, n2, n3 = architecture
    return [n0 * n1, n1, n1 * n2, n2, n2 * n3, n3]


def param_count(architecture: list[int]) -> int:
    return sum(layer_sizes(architecture))


def choose_checkpoint_scale(param_sets: list[dict[str, np.ndarray]], max_scale: int = 4096) -> float:
    """Pick an int16 scale such that every checkpoint parameter stays in range."""
    max_abs = 0.0
    for params in param_sets:
        for name in LAYER_ORDER:
            arr = np.asarray(params[name], dtype=np.float64)
            if arr.size:
                max_abs = max(max_abs, float(np.max(np.abs(arr))))
    max_abs = max(max_abs, 1e-6)
    scale = float(max_scale)
    while scale > 1.0 and max_abs * scale > 32760.0:
        scale /= 2.0
    return int(scale) if scale >= 1.0 else scale


def encode_checkpoint(params: dict[str, np.ndarray], scale: int) -> str:
    """Encode all six parameter arrays as little-endian int16, then base64."""
    chunks = []
    for name in LAYER_ORDER:
        arr = np.asarray(params[name], dtype=np.float64).reshape(-1)
        q = np.rint(arr * scale)
        q = np.clip(q, -32767, 32767).astype("<i2")
        chunks.append(q.tobytes())
    return base64.b64encode(b"".join(chunks)).decode("ascii")


def decode_checkpoint(encoded: str, architecture: list[int], scale: float) -> dict[str, np.ndarray]:
    """Inverse of :func:`encode_checkpoint` (used by tests and Python tooling)."""
    raw = base64.b64decode(encoded)
    flat = np.frombuffer(raw, dtype="<i2").astype(np.float64) / float(scale)
    sizes = layer_sizes(architecture)
    if flat.size != sum(sizes):
        raise ValueError(f"checkpoint has {flat.size} values, expected {sum(sizes)}")
    n0, n1, n2, n3 = architecture
    shapes = [(n0, n1), (n1,), (n1, n2), (n2,), (n2, n3), (n3,)]
    out = {}
    offset = 0
    for name, size, shape in zip(LAYER_ORDER, sizes, shapes):
        out[name] = flat[offset : offset + size].reshape(shape).copy()
        offset += size
    return out


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def forward_pack_params(params: dict[str, np.ndarray], features: np.ndarray) -> np.ndarray:
    """Float64 reference forward pass in pack weight layout (W: in x out)."""
    x = np.asarray(features, dtype=np.float64)
    single = x.ndim == 1
    if single:
        x = x[None, :]
    h1 = np.maximum(0.0, x @ params["W1"] + params["b1"])
    h2 = np.maximum(0.0, h1 @ params["W2"] + params["b2"])
    probs = softmax_rows(h2 @ params["W3"] + params["b3"])
    return probs[0] if single else probs


def sample_feature_vector(pack: dict, sample: dict) -> np.ndarray:
    """Reconstruct the exact feature vector the browser feeds to the model."""
    if "features" in sample and sample["features"] is not None:
        return np.asarray(sample["features"], dtype=np.float64)
    side = int(pack["meta"]["input_side"])
    raw = np.frombuffer(base64.b64decode(sample["image_b64"]), dtype=np.uint8)
    if raw.size != side * side:
        raise ValueError("sample image size does not match input_side")
    return raw.astype(np.float64) / 255.0


def attach_checkpoint_probes(pack: dict, sample_id: int | None = None) -> dict:
    """Store reference probabilities for one embedded sample at every epoch.

    These ``probe_probs`` are computed from the exported quantized checkpoints
    with float64 NumPy. Node tests compare them with JS inference at each epoch
    to prove replay loads real historical parameters.
    """
    samples = pack.get("samples") or []
    if not samples:
        pack.setdefault("meta", {})["checkpoint_probe_sample_id"] = None
        return pack
    if sample_id is None:
        sample_id = 0
    sample = next((s for s in samples if int(s["id"]) == int(sample_id)), samples[0])
    sample_id = int(sample["id"])
    meta = pack["meta"]
    layers = [int(v) for v in meta["architecture"]]
    scale = float(meta["checkpoint_scale"])
    probe_x = sample_feature_vector(pack, sample)
    top_params = {
        **{k: np.asarray(v, dtype=np.float64) for k, v in pack["weights"].items()},
        **{k: np.asarray(v, dtype=np.float64) for k, v in pack["biases"].items()},
    }
    final_epoch = int(meta["final_epoch"])
    for entry in pack["history"]:
        e = int(entry["epoch"])
        if e == final_epoch:
            params = top_params
        else:
            params = decode_checkpoint(entry["params_b64"], layers, scale)
        probs = forward_pack_params(params, probe_x)
        entry["probe_probs"] = [round(float(v), 8) for v in probs]
    meta["checkpoint_probe_sample_id"] = sample_id
    return pack


def compute_classification_metrics(
    probs: np.ndarray,
    y_true: np.ndarray,
    classes: list[str],
    *,
    low_threshold: float = 0.6,
    high_threshold: float = 0.9,
) -> dict:
    """Full held-out evaluation: accuracy, P/R/F1, confusion matrix and diagnostics."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    n, c = probs.shape
    if c != len(classes):
        raise ValueError("class count mismatch")
    preds = np.argmax(probs, axis=1)
    conf = np.max(probs, axis=1)
    correct_mask = preds == y_true
    sorted_probs = np.sort(probs, axis=1)
    top2 = np.argmax(np.where(np.arange(c)[None, :] == preds[:, None], -1.0, probs), axis=1)
    top2_gap = sorted_probs[:, -1] - sorted_probs[:, -2] if c > 1 else np.ones(n)
    nll = float(-np.mean(np.log(np.clip(probs[np.arange(n), y_true], 1e-12, 1.0))))
    accuracy = float(np.mean(correct_mask))
    top2_accuracy = float(np.mean((preds == y_true) | (top2 == y_true)))

    cm = np.zeros((c, c), dtype=np.int64)
    np.add.at(cm, (y_true, preds), 1)
    support = cm.sum(axis=1)
    predicted_totals = cm.sum(axis=0)
    per_class = []
    precisions, recalls, f1s = [], [], []
    for i in range(c):
        tp = int(cm[i, i])
        prec = float(tp / predicted_totals[i]) if predicted_totals[i] else 0.0
        rec = float(tp / support[i]) if support[i] else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        mask_i = y_true == i
        per_class.append(
            {
                "index": i,
                "label": classes[i],
                "support": int(support[i]),
                "correct": tp,
                "errors": int(support[i] - tp),
                "accuracy": round(rec, 7),
                "precision": round(prec, 7),
                "recall": round(rec, 7),
                "f1": round(f1, 7),
                "mean_confidence": round(float(np.mean(conf[mask_i])), 7) if mask_i.any() else 0.0,
                "mean_confidence_errors": round(float(np.mean(conf[mask_i & ~correct_mask])), 7)
                if np.any(mask_i & ~correct_mask)
                else None,
            }
        )

    pairs = []
    for true_i in range(c):
        for pred_j in range(c):
            if true_i == pred_j:
                continue
            count = int(cm[true_i, pred_j])
            if count > 0:
                pairs.append(
                    {
                        "true": true_i,
                        "pred": pred_j,
                        "true_label": classes[true_i],
                        "pred_label": classes[pred_j],
                        "count": count,
                        "rate": round(float(count / support[true_i]), 7) if support[true_i] else 0.0,
                    }
                )
    pairs.sort(key=lambda p: (-p["count"], p["true"], p["pred"]))

    low_mask = conf < low_threshold
    high_wrong_mask = (conf >= high_threshold) & ~correct_mask
    high_mask = conf >= high_threshold
    bins = []
    edges = np.linspace(0.0, 1.0, 11)
    for b in range(10):
        lo, hi = float(edges[b]), float(edges[b + 1])
        m = (conf >= lo) & (conf < hi if b < 9 else conf <= hi)
        bins.append(
            {
                "lo": round(lo, 2),
                "hi": round(hi, 2),
                "count": int(np.sum(m)),
                "accuracy": round(float(np.mean(correct_mask[m])), 7) if np.any(m) else None,
            }
        )

    return {
        "split": "official test",
        "samples": int(n),
        "accuracy": round(accuracy, 7),
        "loss": round(nll, 7),
        "top2_accuracy": round(top2_accuracy, 7),
        "macro_precision": round(float(np.mean(precisions)), 7),
        "macro_recall": round(float(np.mean(recalls)), 7),
        "macro_f1": round(float(np.mean(f1s)), 7),
        "weighted_f1": round(float(np.sum(np.array(f1s) * support) / max(1, int(support.sum()))), 7),
        "mean_confidence": round(float(np.mean(conf)), 7),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confused_pairs": pairs[:30],
        "confidence_bins": bins,
        "low_confidence": {
            "threshold": low_threshold,
            "count": int(np.sum(low_mask)),
            "rate": round(float(np.mean(low_mask)), 7),
            "accuracy": round(float(np.mean(correct_mask[low_mask])), 7) if np.any(low_mask) else None,
        },
        "high_confidence_errors": {
            "threshold": high_threshold,
            "count": int(np.sum(high_wrong_mask)),
            "rate_of_errors": round(float(np.sum(high_wrong_mask) / max(1, int(np.sum(~correct_mask)))), 7),
            "rate_of_high_confidence": round(float(np.mean(~correct_mask[high_mask])), 7) if np.any(high_mask) else 0.0,
            "mean_confidence": round(float(np.mean(conf[high_wrong_mask])), 7) if np.any(high_wrong_mask) else None,
            "high_confidence_count": int(np.sum(high_mask)),
        },
        "low_confidence_errors": int(np.sum(low_mask & ~correct_mask)),
        "high_confidence_errors_count": int(np.sum(high_wrong_mask)),
    }


def _pick_error_indices(
    indices: np.ndarray, confidence: np.ndarray, pred: np.ndarray, target: int, rng: np.random.Generator
) -> list[int]:
    """Pick up to ``target`` errors: some high-confidence, some low-confidence, some diverse/random."""
    if indices.size == 0 or target <= 0:
        return []
    if indices.size <= target:
        return [int(i) for i in indices]
    order_conf = indices[np.argsort(-confidence[indices])]  # high confidence first
    order_low = indices[np.argsort(confidence[indices])]  # low confidence first
    chosen: list[int] = []
    seen = set()

    def add(idx: int) -> None:
        idx = int(idx)
        if idx not in seen and len(chosen) < target:
            seen.add(idx)
            chosen.append(idx)

    # Highest-confidence errors and lowest-confidence errors.
    n_hi = max(1, target // 4)
    for idx in order_conf[:n_hi]:
        add(idx)
    for idx in order_low[: max(1, target // 4)]:
        add(idx)

    # One error for each distinct predicted class (diversity in View a mistake).
    by_pred = {}
    for idx in indices:
        by_pred.setdefault(int(pred[idx]), []).append(int(idx))
    for pred_class in sorted(by_pred):
        bucket = by_pred[pred_class]
        rng.shuffle(bucket)
        add(bucket[0])

    # Fill the rest with a deterministic shuffle of the remaining errors.
    rest = np.array([int(i) for i in indices if int(i) not in seen])
    if rest.size:
        rng.shuffle(rest)
        for idx in rest:
            add(idx)
    return chosen


def _pick_correct_indices(
    indices: np.ndarray, confidence: np.ndarray, target: int, rng: np.random.Generator
) -> list[int]:
    if indices.size == 0 or target <= 0:
        return []
    if indices.size <= target:
        return [int(i) for i in indices]
    chosen: list[int] = []
    seen = set()
    order_low = indices[np.argsort(confidence[indices])]  # low-confidence correct examples
    for idx in order_low[: max(1, target // 4)]:
        idx = int(idx)
        if idx not in seen:
            seen.add(idx)
            chosen.append(idx)
    order_random = indices.copy()
    rng.shuffle(order_random)
    for idx in order_random:
        if len(chosen) >= target:
            break
        idx = int(idx)
        if idx not in seen:
            seen.add(idx)
            chosen.append(idx)
    return chosen


def select_explorer_indices(
    labels: np.ndarray,
    probs: np.ndarray,
    n_classes: int,
    correct_per_class: int,
    error_per_class: int,
    seed: int = 42,
) -> list[int]:
    """Deterministic stratified selection of held-out samples for the browser explorer."""
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    preds = np.argmax(probs, axis=1)
    conf = np.max(probs, axis=1)
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    for c in range(n_classes):
        idx_c = np.flatnonzero(labels == c)
        correct_idx = idx_c[preds[idx_c] == c]
        error_idx = idx_c[preds[idx_c] != c]
        picks_correct = _pick_correct_indices(correct_idx, conf, correct_per_class, rng)
        picks_error = _pick_error_indices(error_idx, conf, preds, error_per_class, rng)
        # Interleave errors and correct examples so browsing is varied.
        merged: list[int] = []
        i = j = 0
        while i < len(picks_error) or j < len(picks_correct):
            if i < len(picks_error):
                merged.append(picks_error[i])
                i += 1
            if j < len(picks_correct):
                merged.append(picks_correct[j])
                j += 1
        selected.extend(merged)
    return selected


def encode_uint8_image(flat: np.ndarray) -> str:
    return base64.b64encode(np.asarray(flat, dtype=np.uint8).tobytes()).decode("ascii")


def build_samples_and_explorer(
    images: np.ndarray,
    labels: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
    selected_indices: list[int],
    *,
    float_features: bool = False,
    features_decimals: int = 7,
    probs_decimals: int = 6,
) -> tuple[list[dict], dict]:
    """Create embedded held-out samples and explorer index lists for one model pack."""
    images = np.asarray(images)
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    n_classes = len(classes)
    samples: list[dict] = []
    per_class = [{"label": classes[c], "all": [], "correct": [], "incorrect": []} for c in range(n_classes)]
    misclassified_ids: list[int] = []
    correct_ids: list[int] = []
    low_ids: list[int] = []
    high_error_ids: list[int] = []
    source_order: dict[int, int] = {}

    for new_id, src_index in enumerate(int(i) for i in selected_indices):
        src_index = int(src_index)
        source_order[src_index] = new_id
        p = probs[src_index]
        order = np.argsort(-p)
        pred = int(order[0])
        conf = float(p[pred])
        top2_gap = float(p[order[0]] - p[order[1]]) if n_classes > 1 else 1.0
        true_label = int(labels[src_index])
        correct = pred == true_label
        tags = ["correct" if correct else "incorrect"]
        if not correct:
            tags.append("misclassified")
            misclassified_ids.append(new_id)
        else:
            correct_ids.append(new_id)
        if conf < 0.6 or top2_gap < 0.15:
            tags.append("low_confidence")
            low_ids.append(new_id)
        if (not correct) and conf >= 0.9:
            tags.append("high_confidence_error")
            high_error_ids.append(new_id)
        entry = {
            "id": new_id,
            "source_index": src_index,
            "split": "test",
            "label_index": true_label,
            "label": classes[true_label],
            "pred": pred,
            "pred_label": classes[pred],
            "confidence": round(conf, probs_decimals),
            "top2_gap": round(top2_gap, probs_decimals),
            "correct": bool(correct),
            "is_low_confidence": bool(conf < 0.6 or top2_gap < 0.15),
            "is_high_confidence_error": bool((not correct) and conf >= 0.9),
            "probs": _round_list(p, probs_decimals),
            "tags": tags,
        }
        if float_features:
            entry["features"] = _round_list(images[src_index].reshape(-1), features_decimals)
        else:
            entry["image_b64"] = encode_uint8_image(images[src_index].reshape(-1))
        samples.append(entry)
        pc = per_class[true_label]
        pc["all"].append(new_id)
        pc["correct" if correct else "incorrect"].append(new_id)

    explorer = {
        "misclassified_ids": misclassified_ids,
        "correct_ids": correct_ids,
        "low_confidence_ids": low_ids,
        "high_confidence_error_ids": high_error_ids,
        "per_class": per_class,
        "sample_count": len(samples),
        "note": "Explorer samples are a deterministic held-out subset; aggregate metrics use the full official test split.",
    }
    return samples, explorer


def write_pack(path: Path, pack: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(pack, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def build_registry(models_dir: Path, model_ids: list[str]) -> Path:
    """Write registry.json by reading only the small meta blocks of each pack."""
    modes = []
    for model_id in model_ids:
        pack_path = models_dir / f"{model_id}.json"
        if not pack_path.exists():
            continue
        with open(pack_path, "r", encoding="utf-8") as handle:
            pack = json.load(handle)
        meta = pack["meta"]
        modes.append(
            {
                "id": model_id,
                "file": f"{model_id}.json",
                "group": meta["group"],
                "mode_label": meta["mode_label"],
                "mode_range": meta["mode_range"],
                "case": meta.get("case"),
                "case_label": meta.get("case_label"),
                "case_range": meta.get("case_range"),
                "title": meta["title"],
                "subtitle": meta["subtitle"],
                "input_side": meta["input_side"],
                "class_count": len(meta["classes"]),
                "architecture": meta["architecture"],
                "dataset": meta["dataset"],
                "accuracy": meta["test_accuracy"],
                "macro_f1": meta.get("macro_f1"),
                "eval_name": meta.get("eval_name", "Test"),
                "summary": {
                    "requested_epochs": meta.get("requested_epochs"),
                    "recorded_epochs": meta.get("recorded_epochs"),
                    "best_epoch": meta.get("best_epoch"),
                    "checkpoint_scale": meta.get("checkpoint_scale"),
                    "kept_epochs": meta.get("kept_epochs"),
                },
            }
        )
    registry = {
        "schema": PACK_SCHEMA,
        "app": {"title": "Character playground", "version": "2.0.0"},
        "modes": modes,
    }
    path = models_dir / "registry.json"
    path.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return path
