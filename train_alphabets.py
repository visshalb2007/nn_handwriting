"""Train the EMNIST alphabet models (Uppercase A-Z, Lowercase a-z, Mixed case).

Pipeline per task (configs/models.json):
  * load 20x20 uint8 EMNIST ByClass subset (train + official test),
  * deterministic stratified 90/10 train/validation split (seed 42),
  * GPU/CPU PyTorch MLP with ReLU hidden layers and softmax loss,
  * on-the-fly random affine augmentation (small rotation/translation/scale),
  * AdamW + cosine learning-rate decay, early stopping, best-checkpoint restore,
  * record init + every epoch: metrics and full-network checkpoint,
  * truncate history at the best epoch, export final float64 weights (7 decimals)
    and int16/base64 checkpoints for every earlier epoch,
  * evaluate the exported float64 weights on the full official test split,
  * also report case-insensitive accuracy on the EMNIST Letters test split,
  * embed a deterministic held-out explorer sample subset for the browser,
  * write assets/models/<task>.json and refresh assets/models/registry.json.

Usage:
    python emnist_data.py                 # download/prepare EMNIST once
    python train_alphabets.py             # upper, lower, mixed
    python train_alphabets.py --tasks upper
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import emnist_data
import model_utils

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "configs" / "models.json"
MODELS_DIR = ROOT / "assets" / "models"
CACHE_DIR = emnist_data.CACHE_DIR
PACK_VERSION = "2.0.0"
WEIGHT_DECIMALS = 7
CHECKPOINT_MAX_SCALE = 4096

# Explorer sample targets per true class: (correct examples, error examples).
EXPLORER_TARGETS = {
    "upper": (22, 18),
    "lower": (22, 18),
    "mixed": (16, 14),
}


def load_configs(path: Path = CONFIG_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["models"]


class MLP(nn.Module):
    def __init__(self, dims: list[int]):
        super().__init__()
        self.dims = list(dims)
        self.linears = nn.ModuleList()
        for i in range(len(dims) - 1):
            layer = nn.Linear(dims[i], dims[i + 1])
            if i < len(dims) - 2:
                nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")
            else:
                nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
            self.linears.append(layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.linears):
            x = layer(x)
            if i < len(self.linears) - 1:
                x = F.relu(x)
        return x


def state_to_numpy(model: nn.Module) -> dict[str, np.ndarray]:
    """Return a float64 copy of the trained model in pack layout (W: in x out)."""
    sd = model.state_dict()
    return {
        "W1": sd["linears.0.weight"].detach().double().cpu().numpy().T.copy(),
        "b1": sd["linears.0.bias"].detach().double().cpu().numpy().copy(),
        "W2": sd["linears.1.weight"].detach().double().cpu().numpy().T.copy(),
        "b2": sd["linears.1.bias"].detach().double().cpu().numpy().copy(),
        "W3": sd["linears.2.weight"].detach().double().cpu().numpy().T.copy(),
        "b3": sd["linears.2.bias"].detach().double().cpu().numpy().copy(),
    }


def round_pack_params(params: dict[str, np.ndarray], decimals: int = WEIGHT_DECIMALS) -> dict[str, np.ndarray]:
    return {k: np.round(np.asarray(v, dtype=np.float64), decimals) for k, v in params.items()}


def make_val_split(labels: np.ndarray, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Stratified deterministic split of the official training set into train/val."""
    rng = np.random.default_rng(seed)
    train_parts, val_parts = [], []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        n_val = max(1, int(round(idx.size * val_fraction)))
        perm = rng.permutation(idx)
        val_parts.append(perm[:n_val])
        train_parts.append(perm[n_val:])
    train_idx = np.concatenate(train_parts)
    val_idx = np.concatenate(val_parts)
    train_idx = train_idx[rng.permutation(train_idx.size)]
    val_idx = np.sort(val_idx)
    return train_idx.astype(np.int64), val_idx.astype(np.int64)


def augment_batch(x: torch.Tensor, cfg: dict, side: int) -> torch.Tensor:
    """Random affine augmentation on a batch of flat [0, 1] images (GPU-friendly)."""
    b = x.shape[0]
    xb = x.view(b, 1, side, side)
    angles = (torch.rand(b, device=x.device) * 2.0 - 1.0) * math.radians(cfg["rotation_deg"])
    scales = 1.0 + (torch.rand(b, device=x.device) * 2.0 - 1.0) * cfg["scale_delta"]
    tx = (torch.rand(b, device=x.device) * 2.0 - 1.0) * (2.0 * cfg["translate_px"] / side)
    ty = (torch.rand(b, device=x.device) * 2.0 - 1.0) * (2.0 * cfg["translate_px"] / side)
    cos = torch.cos(angles) / scales
    sin = torch.sin(angles) / scales
    theta = torch.zeros(b, 2, 3, device=x.device, dtype=x.dtype)
    theta[:, 0, 0] = cos
    theta[:, 0, 1] = -sin
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin
    theta[:, 1, 1] = cos
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, list(xb.shape), align_corners=False)
    aug = F.grid_sample(xb, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return aug.view(b, side * side).clamp(0.0, 1.0)


@torch.no_grad()
def eval_torch(model: nn.Module, x_u8: torch.Tensor, y: torch.Tensor, batch: int = 8192) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    n = x_u8.shape[0]
    for start in range(0, n, batch):
        xb = x_u8[start : start + batch].float().div_(255.0)
        yb = y[start : start + batch]
        logits = model(xb)
        total_loss += float(F.cross_entropy(logits, yb, reduction="sum").item())
        correct += int((logits.argmax(dim=1) == yb).sum().item())
    return total_loss / n, correct / n


def forward_numpy_uint8(
    params: dict[str, np.ndarray], x_u8: np.ndarray, batch: int = 8192
) -> np.ndarray:
    """Exact float64 inference for exported weights on uint8 [N, features] images."""
    w1, b1, w2, b2, w3, b3 = (params[k] for k in ("W1", "b1", "W2", "b2", "W3", "b3"))
    n = x_u8.shape[0]
    out = np.empty((n, w3.shape[1]), dtype=np.float64)
    for start in range(0, n, batch):
        xb = x_u8[start : start + batch].astype(np.float64) / 255.0
        h1 = np.maximum(0.0, xb @ w1 + b1)
        h2 = np.maximum(0.0, h1 @ w2 + b2)
        z = h2 @ w3 + b3
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        out[start : start + batch] = e / e.sum(axis=1, keepdims=True)
    return out


def evaluate_letters_case_insensitive(
    task: str, params: dict[str, np.ndarray], cache_dir: Path = CACHE_DIR
) -> dict:
    """Case-insensitive accuracy on the official EMNIST Letters test split (20,800 images)."""
    images, labels = emnist_data.letters_test(cache_dir)  # labels 0..25 = A..Z
    probs = forward_numpy_uint8(params, images)
    if task == "mixed":
        # Mixed classes are A-Z (0..25) then a-z (26..51); merge both cases.
        merged = probs[:, :26] + probs[:, 26:52]
        pred = merged.argmax(axis=1)
    else:
        pred = probs.argmax(axis=1)
    return {
        "split": "EMNIST Letters test (case-insensitive, merged case)",
        "samples": int(images.shape[0]),
        "accuracy": round(float(np.mean(pred == labels)), 7),
    }


def train_task(task: str, cfg: dict, cache_dir: Path = CACHE_DIR, verbose: bool = True) -> dict:
    train_cfg = cfg["train"]
    side = cfg["input_side"]
    hidden = cfg["hidden"]
    classes = cfg["classes"]
    layers = [side * side, hidden[0], hidden[1], len(classes)]
    if task not in EXPLORER_TARGETS:
        raise ValueError(f"Unsupported task: {task}")
    if len(classes) != layers[-1]:
        raise ValueError("class count does not match output layer")
    if side != emnist_data.INPUT_SIDE:
        raise ValueError(f"Expected {emnist_data.INPUT_SIDE}x{emnist_data.INPUT_SIDE} cached inputs")

    emnist_data.prepare_cache(cache_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(train_cfg["seed"]))
    np.random.seed(int(train_cfg["seed"]))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(train_cfg["seed"]))

    xtr_u8, ytr_all, task_classes = emnist_data.task_data(task, "train", cache_dir)
    xte_u8, yte, test_classes = emnist_data.task_data(task, "test", cache_dir)
    if task_classes != classes or test_classes != classes:
        raise ValueError(f"Class mapping mismatch for {task}: {task_classes[:5]} vs {classes[:5]}")
    if verbose:
        print(f"[{task}] data: {xtr_u8.shape[0]:,} train pool, {xte_u8.shape[0]:,} official test, {len(classes)} classes", flush=True)

    train_idx, val_idx = make_val_split(ytr_all, float(train_cfg["val_fraction"]), int(train_cfg["seed"]))
    weight_power = float(train_cfg.get("class_weight_power", 0.0))
    class_weights = None
    if weight_power > 0.0:
        # Mild inverse-frequency class weighting helps rare letters and case pairs
        # without letting the smallest classes dominate the loss.
        counts = np.bincount(ytr_all[train_idx], minlength=len(classes)).astype(np.float64)
        weights_np = (counts.sum() / (len(classes) * np.maximum(counts, 1.0))) ** weight_power
        class_weights = torch.tensor(weights_np, dtype=torch.float32, device=device)
    # Copy only what the GPU needs; keep uint8 to minimise transfer and VRAM.
    x_train = torch.from_numpy(np.ascontiguousarray(xtr_u8[train_idx])).to(device)
    y_train = torch.from_numpy(ytr_all[train_idx].astype(np.int64)).to(device)
    x_val = torch.from_numpy(np.ascontiguousarray(xtr_u8[val_idx])).to(device)
    y_val = torch.from_numpy(ytr_all[val_idx].astype(np.int64)).to(device)
    del xtr_u8
    n_train, n_val = int(x_train.shape[0]), int(x_val.shape[0])
    if verbose:
        print(f"[{task}] device={device} train={n_train:,} val={n_val:,} architecture={layers}", flush=True)

    model = MLP(layers).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(train_cfg["learning_rate"]), weight_decay=float(train_cfg["weight_decay"])
    )
    requested_epochs = int(train_cfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=requested_epochs, eta_min=float(train_cfg["learning_rate"]) * 0.02)
    batch_size = int(train_cfg["batch_size"])
    patience = int(train_cfg["patience"])

    history: list[dict] = []

    def eval_history_point(epoch: int, train_loss: float, train_acc: float) -> dict:
        val_loss, val_acc = eval_torch(model, x_val, y_val)
        return {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "train_acc": float(train_acc),
            "val_loss": float(val_loss),
            "val_acc": float(val_acc),
            "params": state_to_numpy(model),
        }

    # Epoch 0 = initialization (real metrics + real checkpoint).
    init_loss = math.log(len(classes))
    _, init_train_acc = eval_torch(model, x_train[:10000], y_train[:10000])
    history.append(eval_history_point(0, init_loss, init_train_acc))

    best_epoch = 0
    best_val_acc = history[0]["val_acc"]
    best_val_loss = history[0]["val_loss"]
    best_state = copy.deepcopy(state_to_numpy(model))
    epochs_without_improvement = 0
    started = time.perf_counter()
    total_epochs_planned = requested_epochs
    if verbose:
        print(f"[{task}]  ep | train loss  train acc |  val loss   val acc |  lr       time", flush=True)

    for epoch in range(1, total_epochs_planned + 1):
        t_epoch = time.perf_counter()
        model.train()
        perm = torch.randperm(n_train, device=device)
        running_loss = 0.0
        running_correct = 0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_train[idx].float().div_(255.0)
            yb = y_train[idx]
            xb = augment_batch(xb, train_cfg, side)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, weight=class_weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            bs = int(yb.shape[0])
            running_loss += float(loss.item()) * bs
            running_correct += int((logits.argmax(dim=1) == yb).sum().item())
        scheduler.step()
        train_loss = running_loss / n_train
        train_acc = running_correct / n_train
        entry = eval_history_point(epoch, train_loss, train_acc)
        history.append(entry)
        improved = (entry["val_acc"] > best_val_acc + 1e-6) or (
            abs(entry["val_acc"] - best_val_acc) <= 1e-6 and entry["val_loss"] < best_val_loss - 1e-6
        )
        if improved:
            best_epoch = epoch
            best_val_acc = entry["val_acc"]
            best_val_loss = entry["val_loss"]
            best_state = copy.deepcopy(entry["params"])
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if verbose:
            print(
                f"[{task}] {epoch:>3} | {entry['train_loss']:>10.4f} {entry['train_acc'] * 100:>8.2f}% | "
                f"{entry['val_loss']:>9.4f} {entry['val_acc'] * 100:>8.2f}% | "
                f"{optimizer.param_groups[0]['lr']:.6f} {time.perf_counter() - t_epoch:>5.1f}s"
                + ("  *best" if improved else ""),
                flush=True,
            )
        if epochs_without_improvement >= patience:
            if verbose:
                print(f"[{task}] early stop at epoch {epoch}; best epoch {best_epoch}", flush=True)
            break

    stopped_at = len(history) - 1
    # Keep history 0..best_epoch so the exported final epoch is the restored best checkpoint.
    history = history[: best_epoch + 1]
    final_epoch = best_epoch
    final_params_np = round_pack_params(history[-1]["params"], WEIGHT_DECIMALS)

    # --- full official-test evaluation using the exported float64 weights --------------
    test_probs = forward_numpy_uint8(final_params_np, xte_u8)
    test_loss = float(-np.mean(np.log(np.clip(test_probs[np.arange(len(yte)), yte], 1e-12, 1.0))))
    eval_metrics = model_utils.compute_classification_metrics(test_probs, yte, classes)
    eval_metrics["loss"] = round(test_loss, 7)
    # EMNIST Letters merges uppercase and lowercase shapes, so its test split is a
    # fair case-insensitive benchmark only for the mixed-case model (merge both cases).
    # Single-case models are evaluated on their case-pure ByClass test subsets instead.
    letters_eval = None
    if task == "mixed":
        letters_eval = evaluate_letters_case_insensitive(task, final_params_np, cache_dir)
        eval_metrics["case_insensitive_letters"] = letters_eval

    # --- explorer subset and pack ------------------------------------------------------
    correct_target, error_target = EXPLORER_TARGETS[task]
    selected = model_utils.select_explorer_indices(
        yte, test_probs, len(classes), correct_target, error_target, seed=int(train_cfg["seed"])
    )
    samples, explorer = model_utils.build_samples_and_explorer(
        xte_u8, yte, test_probs, classes, selected, float_features=False
    )
    explorer["selection"] = {
        "strategy": "per true class: mix of low-confidence correct, random correct, high/low-confidence errors and one error per predicted class",
        "target_correct_per_class": correct_target,
        "target_errors_per_class": error_target,
        "seed": int(train_cfg["seed"]),
    }

    # Checkpoints for epochs 0..final_epoch-1 (the final epoch uses the top-level
    # 7-decimal weights, so it does not need a quantized duplicate).
    all_ckpt_params = [entry["params"] for entry in history]
    scale = model_utils.choose_checkpoint_scale(all_ckpt_params, CHECKPOINT_MAX_SCALE)
    for i, entry in enumerate(history):
        if i < final_epoch:
            entry["params_b64"] = model_utils.encode_checkpoint(entry["params"], scale)
        else:
            entry["params_b64"] = None
        del entry["params"]
        for key in ("train_loss", "train_acc", "val_loss", "val_acc"):
            entry[key] = round(float(entry[key]), 7)

    elapsed = time.perf_counter() - started
    final_entry = history[-1]
    param_count = model_utils.param_count(layers)
    meta = {
        "id": cfg["id"],
        "group": cfg["group"],
        "version": PACK_VERSION,
        "mode_label": cfg["mode_label"],
        "mode_range": cfg["mode_range"],
        "case": cfg["case"],
        "case_label": cfg["case_label"],
        "case_range": cfg["case_range"],
        "title": cfg["title"],
        "subtitle": cfg["subtitle"],
        "architecture": layers,
        "hidden": hidden,
        "input_side": side,
        "input_features": side * side,
        "source_side": cfg["source_side"],
        "class_count": len(classes),
        "classes": classes,
        "class_names": cfg["class_names"],
        "dataset": cfg["dataset"],
        "dtype": "float64",
        "weight_decimals": WEIGHT_DECIMALS,
        "checkpoint_scale": scale,
        "checkpoint_encoding": "int16-le-base64",
        "eval_name": "Val",
        "eval_metric_key": "val",
        "final_epoch": final_epoch,
        "recorded_epochs": len(history) - 1,
        "requested_epochs": requested_epochs,
        "best_epoch": final_epoch,
        "early_stopped_at": stopped_at,
        "kept_epochs": final_epoch,
        "batch_size": batch_size,
        "optimizer": train_cfg["optimizer"],
        "learning_rate": train_cfg["learning_rate"],
        "weight_decay": train_cfg["weight_decay"],
        "scheduler": "cosine",
        "patience": patience,
        "seed": int(train_cfg["seed"]),
        "val_fraction": float(train_cfg["val_fraction"]),
        "class_weight_power": weight_power,
        "augmentation": train_cfg["augmentation"],
        "train_samples": n_train,
        "val_samples": n_val,
        "test_samples": int(xte_u8.shape[0]),
        "param_count": int(param_count),
        "train_seconds": round(elapsed, 2),
        "final_train_loss": round(float(final_entry["train_loss"]), 7),
        "final_train_acc": round(float(final_entry["train_acc"]), 7),
        "final_val_loss": round(float(final_entry["val_loss"]), 7),
        "final_val_acc": round(float(final_entry["val_acc"]), 7),
        "final_test_loss": round(test_loss, 7),
        "test_accuracy": round(float(eval_metrics["accuracy"]), 7),
        "macro_f1": round(float(eval_metrics["macro_f1"]), 7),
        "explorer_samples": len(samples),
        "explorer_misclassified": len(explorer["misclassified_ids"]),
        "preprocess": {
            "name": "raster-64 -> bbox -> area-average longest side to 16 px -> centre of mass in 20x20 -> peak-normalize",
            "raster_size": 64,
            "target_extent": 16,
            "grid_side": side,
            "normalize": "peak-1",
        },
    }
    pack = {
        "schema": model_utils.PACK_SCHEMA,
        "id": task,
        "meta": meta,
        "classes": classes,
        "weights": {k: model_utils.round_nested(final_params_np[k], WEIGHT_DECIMALS) for k in ("W1", "W2", "W3")},
        "biases": {k: model_utils.round_nested(final_params_np[k], WEIGHT_DECIMALS) for k in ("b1", "b2", "b3")},
        "history": history,
        "evaluation": eval_metrics,
        "samples": samples,
        "explorer": explorer,
    }
    model_utils.attach_checkpoint_probes(pack)
    if verbose:
        letters_text = f" | letters(CI) {letters_eval['accuracy'] * 100:.2f}%" if letters_eval else ""
        print(
            f"[{task}] done in {elapsed:.1f}s | best epoch {final_epoch} (stopped {stopped_at}) | "
            f"val acc {final_entry['val_acc'] * 100:.2f}% | test acc {eval_metrics['accuracy'] * 100:.2f}% | "
            f"macro F1 {eval_metrics['macro_f1'] * 100:.2f}%{letters_text} | "
            f"explorer {len(samples)} samples ({len(explorer['misclassified_ids'])} errors)",
            flush=True,
        )
    return pack


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=["upper", "lower", "mixed"], choices=["upper", "lower", "mixed"])
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    args = parser.parse_args()
    configs = load_configs()
    args.models_dir.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        cfg = configs[task]
        pack = train_task(task, cfg, args.cache_dir, verbose=True)
        path = args.models_dir / f"{task}.json"
        model_utils.write_pack(path, pack)
        print(f"[{task}] wrote {path} ({path.stat().st_size / 1e6:.2f} MB)", flush=True)
    if (args.models_dir / "digits.json").exists():
        model_utils.build_registry(args.models_dir, ["digits", "upper", "lower", "mixed"])
        print("registry refreshed", flush=True)


if __name__ == "__main__":
    main()
