"""Handwritten digits neural network demo.

Pipeline: load and split the UCI digits dataset, train a small MLP from scratch,
export the model, and build the standalone offline viewer.

Stage 2: NumPy forward pass with stable softmax.
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SEED = 42
INIT_SEED = 42
TEST_SIZE = 0.2
N_CLASSES = 10
ARCHITECTURE = (64, 32, 16, 10)


def one_hot(y: np.ndarray, n_classes: int = N_CLASSES) -> np.ndarray:
    """Return a dense one-hot encoding of integer labels."""
    y = np.asarray(y, dtype=int)
    out = np.zeros((y.shape[0], n_classes), dtype=np.float64)
    out[np.arange(y.shape[0]), y] = 1.0
    return out


def load_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load sklearn's 8x8 digits, scale pixels to [0, 1] and split 80/20.

    Returns ``X_train, X_test, y_train, y_test`` with flattened 64-feature rows.
    The split is stratified and deterministic (random_state=42).
    """
    digits = load_digits()
    X = np.asarray(digits.data, dtype=np.float64) / 16.0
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


def print_data_report() -> None:
    X_train, X_test, y_train, y_test = load_data()
    print("Dataset: UCI Optical Recognition of Handwritten Digits (8x8, 17 levels)")
    print(f"Total samples: {X_train.shape[0] + X_test.shape[0]}")
    print(f"Pixel range after scaling: {X_train.min():.1f} .. {X_train.max():.1f}")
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
    print_data_report()
    print()
    print_forward_report()


if __name__ == "__main__":
    main()
