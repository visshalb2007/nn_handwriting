"""Handwritten digits model training and export (NumPy, float64).

Pipeline: load sklearn's 8x8 UCI digits, bicubically upsample them to 12x12,
split, train a small MLP from scratch (144 -> 32 -> 16 -> 10), record metrics
and full-network checkpoints per epoch, evaluate on the 360 held-out digits,
and write the unified model pack ``assets/models/digits.json`` plus the registry.

This preserves the v1.1.0 digits model configuration (init/shuffle seed 0/0,
45 epochs x 90 mini-batches of 80, four ±1-pixel shifted copies): the exported
final weights are identical; the pack adds quantized per-epoch checkpoints and
full evaluation diagnostics for the extended playground.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import shift as nd_shift
from scipy.ndimage import zoom as nd_zoom
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

import model_utils

SEED = 42
INIT_SEED = 0
SHUFFLE_SEED = 0
TEST_SIZE = 0.2
N_CLASSES = 10
SOURCE_SIDE = 8
INPUT_SIDE = 12
UPSAMPLE_ORDER = 3
INPUT_FEATURES = INPUT_SIDE * INPUT_SIDE
ARCHITECTURE = (INPUT_FEATURES, 32, 16, 10)
EPOCHS = 45
BATCH_SIZE = 80
MINI_BATCHES = 90
LEARNING_RATE = 0.003
BETA1 = 0.9
BETA2 = 0.999
ADAM_EPS = 1e-8
AUGMENT_SHIFTS = ((-1, 0), (1, 0), (0, -1), (0, 1))
WEIGHT_DECIMALS = 7
CHECKPOINT_MAX_SCALE = 4096
PACK_VERSION = "2.0.0"
ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "configs" / "models.json"
MODELS_DIR = ROOT / "assets" / "models"
DIGITS_PACK_PATH = MODELS_DIR / "digits.json"
DIGITS_CLASSES = [str(d) for d in range(N_CLASSES)]


def one_hot(y: np.ndarray, n_classes: int = N_CLASSES) -> np.ndarray:
    """Return a dense one-hot encoding of integer labels."""
    y = np.asarray(y, dtype=int)
    out = np.zeros((y.shape[0], n_classes), dtype=np.float64)
    out[np.arange(y.shape[0]), y] = 1.0
    return out


def upsample_digits(X_8x8: np.ndarray) -> np.ndarray:
    """Bicubically upsample flattened 8x8 digit images to 12x12 (144 features).

    ``sklearn.datasets.load_digits`` only ships 8x8 images. Scaling each image
    by 1.5 with cubic spline interpolation and clipping overshoot back to
    [0, 1] raises the input grid to 12x12 for the whole pipeline.
    """
    images = np.asarray(X_8x8, dtype=np.float64).reshape(-1, SOURCE_SIDE, SOURCE_SIDE)
    out = np.empty((images.shape[0], INPUT_FEATURES), dtype=np.float64)
    for i, image in enumerate(images):
        up = nd_zoom(
            image,
            INPUT_SIDE / SOURCE_SIDE,
            order=UPSAMPLE_ORDER,
            mode="constant",
            cval=0.0,
        )
        if up.shape != (INPUT_SIDE, INPUT_SIDE):
            raise ValueError(f"unexpected upsampled shape {up.shape}")
        out[i] = np.clip(up, 0.0, 1.0).reshape(-1)
    return out


def load_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load the 8x8 digits, scale to [0, 1], upsample to 12x12 and split 80/20.

    Returns ``X_train, X_test, y_train, y_test`` with flattened 144-feature rows.
    The split is stratified and deterministic (random_state=42).
    """
    digits = load_digits()
    X_8x8 = np.asarray(digits.data, dtype=np.float64) / 16.0
    X = upsample_digits(X_8x8)
    y = np.asarray(digits.target, dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    return X_train, X_test, y_train, y_test


def init_params(seed: int = INIT_SEED) -> dict[str, np.ndarray]:
    """He-normal initialization for the weights, zero biases (float64)."""
    rng = np.random.default_rng(seed)
    n_in, n_h1, n_h2, n_out = ARCHITECTURE
    return {
        "W1": rng.normal(0.0, np.sqrt(2.0 / n_in), (n_in, n_h1)),
        "b1": np.zeros(n_h1, dtype=np.float64),
        "W2": rng.normal(0.0, np.sqrt(2.0 / n_h1), (n_h1, n_h2)),
        "b2": np.zeros(n_h2, dtype=np.float64),
        "W3": rng.normal(0.0, np.sqrt(2.0 / n_h2), (n_h2, n_out)),
        "b3": np.zeros(n_out, dtype=np.float64),
    }


def softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax with max-logit subtraction for numerical stability."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def forward(
    params: dict[str, np.ndarray], X: np.ndarray
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Run the forward pass and return probabilities plus cached intermediates.

    Cache keys: ``X, z1, a1, z2, a2, z3``.
    """
    X = np.asarray(X, dtype=np.float64)
    z1 = X @ params["W1"] + params["b1"]
    a1 = np.maximum(0.0, z1)
    z2 = a1 @ params["W2"] + params["b2"]
    a2 = np.maximum(0.0, z2)
    z3 = a2 @ params["W3"] + params["b3"]
    probs = softmax(z3)
    cache = {"X": X, "z1": z1, "a1": a1, "z2": z2, "a2": a2, "z3": z3}
    return probs, cache


def cross_entropy(probs: np.ndarray, y: np.ndarray) -> float:
    """Mean cross-entropy loss for integer labels ``y``."""
    y = np.asarray(y, dtype=int)
    picked = probs[np.arange(y.shape[0]), y]
    return float(-np.mean(np.log(np.clip(picked, 1e-12, 1.0))))


def accuracy(probs: np.ndarray, y: np.ndarray) -> float:
    """Fraction of rows whose highest probability matches the label."""
    return float(np.mean(np.argmax(probs, axis=1) == np.asarray(y, dtype=int)))


def evaluate(
    params: dict[str, np.ndarray], X: np.ndarray, y: np.ndarray
) -> tuple[float, float]:
    probs, _ = forward(params, X)
    return cross_entropy(probs, y), accuracy(probs, y)


def backprop(
    params: dict[str, np.ndarray],
    cache: dict[str, np.ndarray],
    probs: np.ndarray,
    y: np.ndarray,
) -> dict[str, np.ndarray]:
    """Manual backpropagation for cross-entropy + softmax and two ReLU layers.

    The batch size is taken from ``probs.shape[0]`` so the output gradient is
    ``(P - Y) / B`` and every parameter gradient is already batch-averaged.
    """
    X, z1, a1, z2, a2 = cache["X"], cache["z1"], cache["a1"], cache["z2"], cache["a2"]
    batch = probs.shape[0]

    dz3 = (probs - one_hot(y)) / batch
    dW3 = a2.T @ dz3
    db3 = np.sum(dz3, axis=0)

    da2 = dz3 @ params["W3"].T
    dz2 = da2 * (z2 > 0.0)
    dW2 = a1.T @ dz2
    db2 = np.sum(dz2, axis=0)

    da1 = dz2 @ params["W2"].T
    dz1 = da1 * (z1 > 0.0)
    dW1 = X.T @ dz1
    db1 = np.sum(dz1, axis=0)

    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}


def loss_and_grads(
    params: dict[str, np.ndarray], X: np.ndarray, y: np.ndarray
) -> tuple[float, dict[str, np.ndarray]]:
    """Convenience wrapper returning loss and gradients for one batch."""
    probs, cache = forward(params, X)
    loss = cross_entropy(probs, y)
    grads = backprop(params, cache, probs, y)
    return loss, grads


class Adam:
    """Adam optimizer with bias-corrected first and second moments."""

    def __init__(
        self,
        params: dict[str, np.ndarray],
        lr: float = 0.003,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = {name: np.zeros_like(value) for name, value in params.items()}
        self.v = {name: np.zeros_like(value) for name, value in params.items()}

    def step(
        self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]
    ) -> None:
        """Apply one bias-corrected Adam update in place."""
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        for name in params:
            g = grads[name]
            self.m[name] = b1 * self.m[name] + (1.0 - b1) * g
            self.v[name] = b2 * self.v[name] + (1.0 - b2) * (g * g)
            m_hat = self.m[name] / (1.0 - b1**self.t)
            v_hat = self.v[name] / (1.0 - b2**self.t)
            params[name] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def numerical_gradient(
    params: dict[str, np.ndarray],
    X: np.ndarray,
    y: np.ndarray,
    name: str,
    index: tuple[int, ...],
    eps: float = 1e-5,
) -> float:
    """Central finite-difference estimate of d(loss)/d(params[name][index])."""
    original = params[name][index]
    params[name][index] = original + eps
    plus, _ = forward(params, X)
    loss_plus = cross_entropy(plus, y)
    params[name][index] = original - eps
    minus, _ = forward(params, X)
    loss_minus = cross_entropy(minus, y)
    params[name][index] = original
    return float((loss_plus - loss_minus) / (2.0 * eps))


def gradient_check(
    params: dict[str, np.ndarray] | None = None,
    X: np.ndarray | None = None,
    y: np.ndarray | None = None,
    eps: float = 1e-5,
) -> tuple[float, float]:
    """Compare analytic gradients with finite differences for every parameter.

    Returns ``(max_abs_error, max_rel_error)``. With a fixed fresh parameter set
    the check is deterministic.
    """
    if params is None:
        params = init_params()
    if X is None or y is None:
        X_train, _, y_train, _ = load_data()
        X, y = X_train[:16], y_train[:16]

    _, analytic = loss_and_grads(params, X, y)
    max_abs = 0.0
    max_rel = 0.0
    for name, value in params.items():
        for index in np.ndindex(value.shape):
            numeric = numerical_gradient(params, X, y, name, index, eps=eps)
            exact = float(analytic[name][index])
            abs_err = abs(numeric - exact)
            rel_err = abs_err / max(1.0, abs(numeric), abs(exact))
            max_abs = max(max_abs, abs_err)
            max_rel = max(max_rel, rel_err)
    return float(max_abs), float(max_rel)


def overfit_tiny(
    steps: int = 600, n_samples: int = 32, seed: int = INIT_SEED
) -> tuple[float, float]:
    """Overfit one small batch with Adam; used as a sanity check for backprop."""
    X_train, _, y_train, _ = load_data()
    X, y = X_train[:n_samples], y_train[:n_samples]
    params = init_params(seed)
    optimizer = Adam(params, lr=0.003)
    for _ in range(steps):
        _, grads = loss_and_grads(params, X, y)
        optimizer.step(params, grads)
    probs, _ = forward(params, X)
    return cross_entropy(probs, y), accuracy(probs, y)


def print_check_report() -> bool:
    max_abs, max_rel = gradient_check()
    loss, acc = overfit_tiny()
    n_params = sum(int(np.prod(value.shape)) for value in init_params().values())
    ok = max_abs < 1e-6 and loss < 0.01
    print(f"Gradient check (all {n_params:,} parameters, 16 samples, eps=1e-5)")
    print(f"  max absolute error: {max_abs:.3e}")
    print(f"  max relative error: {max_rel:.3e}")
    print(
        f"Tiny overfit (32 samples, 600 full-batch Adam steps): "
        f"loss {loss:.6f}, accuracy {acc * 100:.1f}%"
    )
    print(f"Checks {'PASSED' if ok else 'FAILED'}")
    return ok


def augment_training_data(
    X_train: np.ndarray, y_train: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Add four one-pixel shifted copies of every training image.

    Originals are kept first, followed by one block per shift. Shifted pixels
    are clipped back to [0, 1]. Only the training split is ever augmented.
    """
    images = X_train.reshape(-1, INPUT_SIDE, INPUT_SIDE)
    xs = [X_train]
    ys = [y_train]
    for shift in AUGMENT_SHIFTS:
        moved = np.stack(
            [
                nd_shift(
                    image,
                    shift,
                    order=1,
                    mode="constant",
                    cval=0.0,
                    prefilter=False,
                )
                for image in images
            ]
        ).reshape(-1, INPUT_FEATURES)
        xs.append(np.clip(moved, 0.0, 1.0))
        ys.append(y_train)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def _round_nested(values: np.ndarray, decimals: int) -> list:
    """Round an array recursively to plain Python lists."""
    if values.ndim == 1:
        return [round(float(v), decimals) for v in values]
    return [_round_nested(row, decimals) for row in values]


def _history_entry(
    epoch: int,
    params: dict[str, np.ndarray],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Metrics plus a full float64 parameter snapshot for one epoch."""
    train_loss, train_acc = evaluate(params, X_train, y_train)
    test_loss, test_acc = evaluate(params, X_test, y_test)
    return {
        "epoch": epoch,
        "train_loss": float(train_loss),
        "train_acc": float(train_acc),
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "params": {name: value.copy() for name, value in params.items()},
    }


def train_model(verbose: bool = True) -> tuple[dict, dict[str, np.ndarray], float]:
    """Train the digit MLP and return ``(model_pack, rounded_params, seconds)``."""
    X_train, X_test, y_train, y_test = load_data()
    X_aug, y_aug = augment_training_data(X_train, y_train)
    assert X_aug.shape[0] == 1437 * 5 == 7185

    params = init_params(INIT_SEED)
    optimizer = Adam(params, lr=LEARNING_RATE, beta1=BETA1, beta2=BETA2, eps=ADAM_EPS)
    shuffle_rng = np.random.default_rng(SHUFFLE_SEED)

    history = [_history_entry(0, params, X_aug, y_aug, X_test, y_test)]
    started = time.perf_counter()

    if verbose:
        print(
            f"Training {ARCHITECTURE[0]} -> {ARCHITECTURE[1]} -> {ARCHITECTURE[2]} -> {ARCHITECTURE[3]} "
            f"on {X_aug.shape[0]:,} samples "
            f"({EPOCHS} epochs x {MINI_BATCHES} mini-batches of {BATCH_SIZE}, Adam lr={LEARNING_RATE})"
        )
        print(" epoch  train loss  train acc  test loss  test acc")

    for epoch in range(1, EPOCHS + 1):
        order = shuffle_rng.permutation(X_aug.shape[0])
        batches = 0
        for start in range(0, X_aug.shape[0], BATCH_SIZE):
            batch = order[start : start + BATCH_SIZE]
            _, grads = loss_and_grads(params, X_aug[batch], y_aug[batch])
            optimizer.step(params, grads)
            batches += 1
        assert batches == MINI_BATCHES
        entry = _history_entry(epoch, params, X_aug, y_aug, X_test, y_test)
        history.append(entry)
        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS):
            print(
                f" {epoch:>5}  {entry['train_loss']:>10.4f}  {entry['train_acc'] * 100:>8.1f}%  "
                f"{entry['test_loss']:>8.4f}  {entry['test_acc'] * 100:>7.1f}%"
            )

    elapsed = time.perf_counter() - started

    # Round every exported parameter to 7 decimals, then evaluate with exactly
    # these numbers. The JS engine uses the same rounded float64 values.
    rounded_params = {
        name: np.array(_round_nested(value, WEIGHT_DECIMALS), dtype=np.float64)
        for name, value in params.items()
    }
    X_test_export = np.array(_round_nested(X_test, WEIGHT_DECIMALS), dtype=np.float64)
    probs_test, _ = forward(rounded_params, X_test_export)
    test_loss, test_acc = evaluate(rounded_params, X_test_export, y_test)
    train_loss, train_acc = evaluate(rounded_params, X_aug, y_aug)

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["models"]["digits"]
    classes = [str(d) for d in range(N_CLASSES)]
    if cfg["classes"] != classes:
        raise ValueError("digits config classes do not match 0-9")

    eval_metrics = model_utils.compute_classification_metrics(probs_test, y_test, classes)
    eval_metrics["loss"] = round(float(test_loss), 7)
    selected = list(range(int(X_test_export.shape[0])))
    samples, explorer = model_utils.build_samples_and_explorer(
        X_test_export,
        y_test,
        probs_test,
        classes,
        selected,
        float_features=True,
        features_decimals=7,
        probs_decimals=8,
    )
    explorer["selection"] = {
        "strategy": "all 360 official held-out test digits",
        "seed": SEED,
    }

    # Epoch 0..44 carry int16/base64 full-network checkpoints; the final epoch
    # (45) uses the top-level 7-decimal weights.
    all_params = [entry["params"] for entry in history]
    scale = model_utils.choose_checkpoint_scale(all_params, CHECKPOINT_MAX_SCALE)
    final_epoch = EPOCHS
    for i, entry in enumerate(history):
        if i < final_epoch:
            entry["params_b64"] = model_utils.encode_checkpoint(entry["params"], scale)
        else:
            entry["params_b64"] = None
        del entry["params"]
        for key in ("train_loss", "train_acc", "test_loss", "test_acc"):
            entry[key] = round(float(entry[key]), 7)
    history[-1] = {
        "epoch": EPOCHS,
        "train_loss": round(float(train_loss), 7),
        "train_acc": round(float(train_acc), 7),
        "test_loss": round(float(test_loss), 7),
        "test_acc": round(float(test_acc), 7),
        "params_b64": None,
    }

    param_count = int(sum(int(np.prod(v.shape)) for v in rounded_params.values()))
    meta = {
        "id": "digits",
        "group": cfg["group"],
        "version": PACK_VERSION,
        "mode_label": cfg["mode_label"],
        "mode_range": cfg["mode_range"],
        "case": cfg["case"],
        "case_label": cfg["case_label"],
        "case_range": cfg["case_range"],
        "title": cfg["title"],
        "subtitle": cfg["subtitle"],
        "architecture": list(ARCHITECTURE),
        "hidden": [ARCHITECTURE[1], ARCHITECTURE[2]],
        "input_side": INPUT_SIDE,
        "input_features": INPUT_FEATURES,
        "source_side": SOURCE_SIDE,
        "class_count": N_CLASSES,
        "classes": classes,
        "class_names": cfg["class_names"],
        "dataset": cfg["dataset"],
        "dtype": "float64",
        "weight_decimals": WEIGHT_DECIMALS,
        "checkpoint_scale": scale,
        "checkpoint_encoding": "int16-le-base64",
        "eval_name": "Test",
        "eval_metric_key": "test",
        "final_epoch": final_epoch,
        "recorded_epochs": EPOCHS,
        "requested_epochs": EPOCHS,
        "best_epoch": EPOCHS,
        "kept_epochs": EPOCHS,
        "early_stopped_at": None,
        "batch_size": BATCH_SIZE,
        "mini_batches": MINI_BATCHES,
        "optimizer": "adam",
        "learning_rate": LEARNING_RATE,
        "beta1": BETA1,
        "beta2": BETA2,
        "epsilon": ADAM_EPS,
        "scheduler": "constant",
        "init_seed": INIT_SEED,
        "shuffle_seed": SHUFFLE_SEED,
        "split_seed": SEED,
        "train_samples": int(X_train.shape[0]),
        "augmented_train_samples": int(X_aug.shape[0]),
        "val_samples": 0,
        "test_samples": int(X_test.shape[0]),
        "augment_shifts": [list(s) for s in AUGMENT_SHIFTS],
        "augmentation": "four ±1-pixel shifts (7,185 augmented training samples)",
        "upsample_order": UPSAMPLE_ORDER,
        "upsample_factor": INPUT_SIDE / SOURCE_SIDE,
        "param_count": param_count,
        "train_seconds": round(elapsed, 2),
        "final_train_loss": round(float(train_loss), 7),
        "final_train_acc": round(float(train_acc), 7),
        "final_test_loss": round(float(test_loss), 7),
        "final_test_acc": round(float(test_acc), 7),
        "test_accuracy": round(float(eval_metrics["accuracy"]), 7),
        "macro_f1": round(float(eval_metrics["macro_f1"]), 7),
        "explorer_samples": len(samples),
        "explorer_misclassified": len(explorer["misclassified_ids"]),
        "preprocess": {
            "name": "raster-64 -> bbox -> area-average longest side to 12 px -> centre of mass in 12x12 -> peak-normalize (digits fill the full 12x12 field, matching the bicubic-upsampled 8x8 training images)",
            "raster_size": 64,
            "target_extent": INPUT_SIDE,
            "grid_side": INPUT_SIDE,
            "normalize": "peak-1",
            "source_side": SOURCE_SIDE,
            "upsample_order": UPSAMPLE_ORDER,
        },
    }

    pack = {
        "schema": model_utils.PACK_SCHEMA,
        "id": "digits",
        "meta": meta,
        "classes": classes,
        "weights": {
            name: model_utils.round_nested(rounded_params[name], WEIGHT_DECIMALS)
            for name in ("W1", "W2", "W3")
        },
        "biases": {
            name: model_utils.round_nested(rounded_params[name], WEIGHT_DECIMALS)
            for name in ("b1", "b2", "b3")
        },
        "history": history,
        "evaluation": eval_metrics,
        "samples": samples,
        "explorer": explorer,
    }
    model_utils.attach_checkpoint_probes(pack)
    return pack, rounded_params, elapsed


def export_model(model: dict, path: Path = DIGITS_PACK_PATH) -> None:
    """Write the compact digits pack consumed by the playground and tests."""
    model_utils.write_pack(path, model)


def print_training_summary(model: dict, elapsed: float) -> None:
    meta = model["meta"]
    evaluation = model["evaluation"]
    correct = int(round(evaluation["accuracy"] * evaluation["samples"]))
    mis_ids = model["explorer"]["misclassified_ids"]
    print()
    print(f"Training finished in {elapsed:.2f}s")
    print(f"Final train loss: {meta['final_train_loss']:.4f}  accuracy: {meta['final_train_acc'] * 100:.2f}%")
    print(f"Final test loss:  {meta['final_test_loss']:.4f}  (rounded weights, 7 decimals)")
    print(
        f"Final test accuracy: {evaluation['accuracy'] * 100:.2f}% "
        f"({correct} / {evaluation['samples']} held-out digits)  macro F1: {evaluation['macro_f1'] * 100:.2f}%"
    )
    print(f"Misclassified held-out indices ({len(mis_ids)}): {[model['samples'][i]['source_index'] for i in mis_ids]}")
    print(f"Wrote {DIGITS_PACK_PATH} ({DIGITS_PACK_PATH.stat().st_size:,} bytes)")


def print_data_report() -> None:
    X_train, X_test, y_train, y_test = load_data()
    print("Dataset: UCI Optical Recognition of Handwritten Digits (source 8x8, 17 levels)")
    print(f"Inputs: 8x8 -> {INPUT_SIDE}x{INPUT_SIDE} bicubic upsample (order={UPSAMPLE_ORDER}), {INPUT_FEATURES} features")
    print(f"Total samples: {X_train.shape[0] + X_test.shape[0]}")
    print(f"Pixel range after scaling and upsampling: {X_train.min():.2f} .. {X_train.max():.2f}")
    print(f"X_train: {X_train.shape}  X_test: {X_test.shape}")
    print(f"y_train: {y_train.shape}  y_test: {y_test.shape}")
    print()
    print("Class balance")
    print("digit  train  test  total")
    for digit in range(N_CLASSES):
        n_train = int(np.sum(y_train == digit))
        n_test = int(np.sum(y_test == digit))
        print(f"{digit:>5}  {n_train:>5}  {n_test:>4}  {n_train + n_test:>5}")


def print_forward_report() -> None:
    X_train, _, y_train, _ = load_data()
    params = init_params()
    probs, cache = forward(params, X_train)
    loss = cross_entropy(probs, y_train)
    row_sums = probs.sum(axis=1)
    print("Forward pass")
    for name, arr in params.items():
        print(f"  {name}: {arr.shape}")
    print(f"  a1: {cache['a1'].shape}  a2: {cache['a2'].shape}  probs: {probs.shape}")
    print(f"Initial loss: {loss:.6f}  (ln 10 = {np.log(10):.6f})")
    print(f"Probability row sums: min {row_sums.min():.12f}  max {row_sums.max():.12f}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="run the gradient check and tiny overfit check, then exit",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="print the data, forward-pass and gradient reports, then exit",
    )
    parser.add_argument(
        "--registry",
        action="store_true",
        help="rebuild assets/models/registry.json from existing model packs, then exit",
    )
    args = parser.parse_args()

    if args.check:
        raise SystemExit(0 if print_check_report() else 1)
    if args.report:
        print_data_report()
        print()
        print_forward_report()
        print()
        print_check_report()
        return
    if args.registry:
        out = model_utils.build_registry(MODELS_DIR, ["digits", "upper", "lower", "mixed"])
        print(f"Wrote {out} ({out.stat().st_size:,} bytes)")
        return

    model, _, elapsed = train_model()
    export_model(model)
    print_training_summary(model, elapsed)
    out = model_utils.build_registry(MODELS_DIR, ["digits", "upper", "lower", "mixed"])
    print(f"Wrote {out.relative_to(ROOT)} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
