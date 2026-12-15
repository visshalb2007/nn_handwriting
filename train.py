"""Handwritten digits neural network demo.

Pipeline: load and split the UCI digits dataset, train a small MLP from scratch,
export the model, and build the standalone offline viewer.

Stage 3: manual backpropagation, Adam and numerical gradient checks.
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
    ok = max_abs < 1e-6 and loss < 0.01
    print("Gradient check (all 2,778 parameters, 16 samples, eps=1e-5)")
    print(f"  max absolute error: {max_abs:.3e}")
    print(f"  max relative error: {max_rel:.3e}")
    print(
        f"Tiny overfit (32 samples, 600 full-batch Adam steps): "
        f"loss {loss:.6f}, accuracy {acc * 100:.1f}%"
    )
    print(f"Checks {'PASSED' if ok else 'FAILED'}")
    return ok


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
    import sys

    if "--check" in sys.argv:
        raise SystemExit(0 if print_check_report() else 1)
    print_data_report()
    print()
    print_forward_report()
    print()
    print_check_report()


if __name__ == "__main__":
    main()
