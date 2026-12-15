"""Python checks for the NumPy training code and the exported model.

Run with:  pytest -q
The Node checks in test.cjs cover the standalone viewer; these tests cover the
data pipeline, forward pass, manual backprop, Adam, augmentation and export.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import train as t


def test_split_and_scaling() -> None:
    X_train, X_test, y_train, y_test = t.load_data()
    assert X_train.shape == (1437, 144)
    assert X_test.shape == (360, 144)
    assert y_train.shape == (1437,)
    assert y_test.shape == (360,)
    assert X_train.dtype == np.float64 and X_test.dtype == np.float64
    assert X_train.min() >= 0.0 and X_train.max() <= 1.0
    assert X_test.min() >= 0.0 and X_test.max() <= 1.0
    assert X_train.max() == 1.0
    # Stratified 80/20 split with random_state=42 (same split as the 8x8 version).
    assert np.bincount(y_train, minlength=10).tolist() == [142, 146, 142, 146, 145, 145, 145, 143, 139, 144]
    assert np.bincount(y_test, minlength=10).tolist() == [36, 36, 35, 37, 36, 37, 36, 36, 35, 36]
    assert len(np.unique(y_train)) == 10 and len(np.unique(y_test)) == 10


def test_upsample_from_8x8_to_12x12() -> None:
    from sklearn.datasets import load_digits

    raw = load_digits()
    X_8x8 = np.asarray(raw.data, dtype=np.float64) / 16.0
    assert X_8x8.shape == (1797, 64)
    X_12x12 = t.upsample_digits(X_8x8)
    assert X_12x12.shape == (1797, 144)
    assert X_12x12.dtype == np.float64
    assert X_12x12.min() >= 0.0 and X_12x12.max() <= 1.0
    assert X_12x12.max() == 1.0
    assert np.isfinite(X_12x12).all()
    # Bicubic interpolation adds in-between values, not only the 17 source levels.
    assert len(np.unique(np.round(X_12x12, 6))) > 17
    # Upsampling is deterministic and does not change labels.
    np.testing.assert_array_equal(X_12x12, t.upsample_digits(X_8x8))
    assert t.INPUT_SIDE == 12 and t.SOURCE_SIDE == 8 and t.UPSAMPLE_ORDER == 3
    assert t.ARCHITECTURE[0] == 144


def test_splits_are_deterministic() -> None:
    a = t.load_data()
    b = t.load_data()
    for left, right in zip(a, b):
        np.testing.assert_array_equal(left, right)


def test_one_hot() -> None:
    y = np.array([0, 3, 9, 3])
    encoded = t.one_hot(y)
    assert encoded.shape == (4, 10)
    np.testing.assert_array_equal(encoded.sum(axis=1), np.ones(4))
    np.testing.assert_array_equal(encoded.argmax(axis=1), y)
    np.testing.assert_array_equal(encoded[1], [0, 0, 0, 1, 0, 0, 0, 0, 0, 0])


def test_parameter_shapes() -> None:
    params = t.init_params()
    assert set(params) == {"W1", "b1", "W2", "b2", "W3", "b3"}
    assert params["W1"].shape == (144, 32)
    assert params["b1"].shape == (32,)
    assert params["W2"].shape == (32, 16)
    assert params["b2"].shape == (16,)
    assert params["W3"].shape == (16, 10)
    assert params["b3"].shape == (10,)
    assert all(p.dtype == np.float64 for p in params.values())
    assert np.all(params["b1"] == 0.0) and np.all(params["b2"] == 0.0) and np.all(params["b3"] == 0.0)
    assert sum(p.size for p in params.values()) == 5338
    # He init: standard deviation sqrt(2 / fan_in) for 12x12 inputs.
    assert np.std(params["W1"]) == pytest.approx(np.sqrt(2.0 / 144), rel=0.05)
    assert np.std(params["W2"]) == pytest.approx(np.sqrt(2.0 / 32), rel=0.08)
    assert np.std(params["W3"]) == pytest.approx(np.sqrt(2.0 / 16), rel=0.10)


def test_forward_shapes_and_softmax() -> None:
    X_train, _, y_train, _ = t.load_data()
    params = t.init_params()
    batch = X_train[:7]
    probs, cache = t.forward(params, batch)
    assert probs.shape == (7, 10)
    assert cache["z1"].shape == (7, 32) and cache["a1"].shape == (7, 32)
    assert cache["z2"].shape == (7, 16) and cache["a2"].shape == (7, 16)
    assert cache["z3"].shape == (7, 10)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(7), atol=1e-12, rtol=0)
    np.testing.assert_array_equal(cache["a1"] >= 0, np.ones((7, 32), dtype=bool))
    np.testing.assert_array_equal(cache["z1"][cache["z1"] > 0], cache["a1"][cache["z1"] > 0])
    np.testing.assert_array_equal(cache["a1"][cache["z1"] <= 0], 0.0)

    # Initial cross-entropy should sit close to ln(10).
    full_probs, _ = t.forward(params, X_train)
    initial_loss = t.cross_entropy(full_probs, y_train)
    assert abs(initial_loss - np.log(10.0)) < 0.15

    # Max-logit subtraction keeps huge logits finite.
    stable = t.softmax(np.array([[1000.0, 1000.0, 1000.0], [0.0, -1000.0, 0.0]]))
    assert np.all(np.isfinite(stable))
    np.testing.assert_allclose(stable[0], [1 / 3, 1 / 3, 1 / 3], atol=1e-12)
    np.testing.assert_allclose(stable.sum(axis=1), 1.0, atol=1e-12)


def test_loss_and_accuracy_helpers() -> None:
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    y = np.array([0, 2])
    expected = -(np.log(0.7) + np.log(0.1)) / 2
    assert t.cross_entropy(probs, y) == pytest.approx(expected, rel=1e-12)
    assert t.accuracy(probs, y) == pytest.approx(0.5)
    # Clipping keeps a zero probability finite.
    assert np.isfinite(t.cross_entropy(np.array([[0.0, 1.0]]), np.array([0])))


def test_backprop_matches_finite_differences() -> None:
    max_abs, max_rel = t.gradient_check()
    assert max_abs < 1e-6, f"max absolute gradient error {max_abs:.3e}"
    assert max_rel < 1e-6, f"max relative gradient error {max_rel:.3e}"


def test_backprop_gradient_shapes_and_single_sample() -> None:
    X_train, _, y_train, _ = t.load_data()
    params = t.init_params(seed=5)
    loss, grads = t.loss_and_grads(params, X_train[:4], y_train[:4])
    assert np.isfinite(loss)
    for name, value in params.items():
        assert grads[name].shape == value.shape
    # One-sample batch: gradient check on a handful of coordinates.
    max_abs, max_rel = t.gradient_check(params, X_train[:1], y_train[:1], eps=1e-5)
    assert max_abs < 1e-6 and max_rel < 1e-6


def test_adam_first_step_is_bias_corrected() -> None:
    params = {"w": np.array([1.0, -2.0]), "b": np.array([0.5])}
    grads = {"w": np.array([2.0, -4.0]), "b": np.array([0.0])}
    opt = t.Adam(params, lr=0.003)
    opt.step(params, grads)
    # With bias correction, |m_hat / sqrt(v_hat)| is 1 for non-zero gradients.
    np.testing.assert_allclose(params["w"], [1.0 - 0.003, -2.0 + 0.003], atol=1e-12)
    assert params["b"] == pytest.approx(0.5, abs=1e-15)
    assert opt.t == 1
    # Second step does not divide by 1 - beta**1 again.
    opt.step(params, grads)
    np.testing.assert_allclose(params["w"], [1.0 - 0.006, -2.0 + 0.006], atol=1e-3)


def test_tiny_overfit_reaches_near_zero() -> None:
    loss, acc = t.overfit_tiny(steps=600, n_samples=32)
    assert loss < 0.01, f"tiny overfit loss was {loss:.6f}"
    assert acc == 1.0


def test_augmentation_count_range_and_blocks() -> None:
    X_train, X_test, y_train, y_test = t.load_data()
    X_aug, y_aug = t.augment_training_data(X_train, y_train)
    assert X_aug.shape == (7185, 144)
    assert y_aug.shape == (7185,)
    assert X_aug.dtype == np.float64
    assert X_aug.shape[0] == X_train.shape[0] * 5
    assert X_test.shape[0] == 360 and X_test.shape[1] == 144  # test split is never augmented
    assert X_aug.min() >= 0.0 and X_aug.max() <= 1.0
    # Originals come first, followed by four shifted copies with the same labels.
    np.testing.assert_array_equal(X_aug[:1437], X_train)
    for block in range(5):
        np.testing.assert_array_equal(y_aug[block * 1437 : (block + 1) * 1437], y_train)
    for block in range(1, 5):
        shifted = X_aug[block * 1437 : (block + 1) * 1437]
        assert not np.allclose(shifted, X_train)  # shifts actually changed images
        assert np.count_nonzero(shifted) < np.count_nonzero(X_train)  # constant zero border
    # Deterministic.
    X_again, y_again = t.augment_training_data(X_train, y_train)
    np.testing.assert_array_equal(X_aug, X_again)
    np.testing.assert_array_equal(y_aug, y_again)


def test_exported_model_contract() -> None:
    model = json.loads(t.MODEL_PATH.read_text(encoding="utf-8"))
    assert model["architecture"] == [144, 32, 16, 10]
    assert model["meta"]["version"] == "1.1.0"
    assert model["meta"]["dtype"] == "float64"
    assert model["meta"]["source_side"] == 8
    assert model["meta"]["input_side"] == 12
    assert model["meta"]["input_features"] == 144
    assert model["meta"]["upsample_order"] == 3
    assert model["meta"]["epochs"] == 45
    assert model["meta"]["mini_batches"] == 90
    assert model["meta"]["init_seed"] == 0
    assert model["meta"]["shuffle_seed"] == 0
    assert model["meta"]["train_samples"] == 1437
    assert model["meta"]["augmented_train_samples"] == 7185
    assert model["meta"]["test_samples"] == 360
    assert model["meta"]["misclassified_count"] == 6

    history = model["history"]
    assert len(history) == 46
    assert [entry["epoch"] for entry in history] == list(range(46))
    for entry in history:
        W3 = np.asarray(entry["W3"], dtype=np.float64)
        assert W3.shape == (16, 10)
        assert np.allclose(W3, np.round(W3, 7))
    params = {
        **{name: np.asarray(value, dtype=np.float64) for name, value in model["weights"].items()},
        **{name: np.asarray(value, dtype=np.float64) for name, value in model["biases"].items()},
    }
    assert params["W1"].shape == (144, 32) and params["W2"].shape == (32, 16) and params["W3"].shape == (16, 10)
    for name, value in params.items():
        assert np.allclose(value, np.round(value, 7))
    np.testing.assert_array_equal(np.asarray(history[-1]["W3"]), params["W3"])

    X_test = np.asarray(model["test_images"], dtype=np.float64)
    y_test = np.asarray(model["test_labels"], dtype=int)
    assert X_test.shape == (360, 144) and y_test.shape == (360,)
    assert X_test.min() >= 0.0 and X_test.max() <= 1.0
    assert X_test.max() == 1.0
    probs, cache = t.forward(params, X_test)
    stored = np.asarray(model["test_probabilities"], dtype=np.float64)
    np.testing.assert_allclose(probs, stored, atol=5e-12, rtol=0)
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(360), atol=1e-12)
    predictions = probs.argmax(axis=1)
    misclassified = [int(i) for i in np.flatnonzero(predictions != y_test)]
    assert misclassified == model["misclassified"]
    assert misclassified == [36, 51, 64, 127, 172, 325]
    assert len(misclassified) == 6
    accuracy = float(np.mean(predictions == y_test))
    assert accuracy == pytest.approx(354 / 360)
    assert model["meta"]["final_test_accuracy"] == pytest.approx(354 / 360, abs=1e-7)
    assert len({int(y_test[i]) for i in misclassified}) >= 1


def test_build_outputs_a_single_self_contained_file(tmp_path) -> None:
    template = t.TEMPLATE_PATH.read_text(encoding="utf-8")
    assert "/*__MODEL__*/" in template and "/*__FONTS__*/" in template
    out = t.build_viewer(output_path=tmp_path / "Digits.html")
    html = out.read_text(encoding="utf-8")
    assert "/*__MODEL__*/" not in html
    assert "/*__FONTS__*/" not in html
    assert "data:font/woff2;base64," in html
    assert "http://" not in html and "https://" not in html
    assert '"final_test_accuracy":0.9833333' in html
    assert '"input_side":12' in html
    assert '"architecture":[144,32,16,10]' in html
    assert "https://fonts.googleapis.com" not in template  # fonts are embedded, not linked
