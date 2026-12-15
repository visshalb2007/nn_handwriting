"""Handwritten digits neural network demo.

Pipeline: load and split the UCI digits dataset, train a small MLP from scratch,
export the model, and build the standalone offline viewer.

Stage 1: data pipeline.
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SEED = 42
TEST_SIZE = 0.2
N_CLASSES = 10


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


def main() -> None:
    print_data_report()


if __name__ == "__main__":
    main()
