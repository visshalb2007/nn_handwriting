"""Python checks for the training code and exported model packs.

Run with:  pytest -q
Covers the digits NumPy pipeline (8x8 -> 12x12, forward, manual backprop, Adam,
gradient check, overfit, augmentation), EMNIST data preparation helpers, the
alphabet training helpers, and the exported packs/evaluation/checkpoints.
Browser rendering and UI interaction tests live in test_browser.py.
"""

from __future__ import annotations

import base64
import hashlib
import json

import numpy as np
import pytest

import emnist_data
import model_utils
import train as t

ROOT = t.ROOT
MODELS_DIR = ROOT / "assets" / "models"
CONFIG_PATH = ROOT / "configs" / "models.json"
ORDER = ["digits", "upper", "lower", "mixed"]
DIGITS_WEIGHT_SHA256 = "3127a0665155963c7bc5e566da47f4b2a72fe5e5a94489a157f85dbe0b7de8a9"


def _load_pack(model_id: str) -> dict:
    return json.loads((MODELS_DIR / f"{model_id}.json").read_text(encoding="utf-8"))


def _params_from_pack(pack: dict) -> dict[str, np.ndarray]:
    return {
        **{k: np.asarray(v, dtype=np.float64) for k, v in pack["weights"].items()},
        **{k: np.asarray(v, dtype=np.float64) for k, v in pack["biases"].items()},
    }


# ----------------------------------------------------------------- digits data


def test_split_and_scaling() -> None:
    X_train, X_test, y_train, y_test = t.load_data()
    assert X_train.shape == (1437, 144)
    assert X_test.shape == (360, 144)
    assert y_train.shape == (1437,) and y_test.shape == (360,)
    assert X_train.dtype == np.float64 and X_test.dtype == np.float64
    assert X_train.min() >= 0.0 and X_train.max() <= 1.0
    assert X_test.min() >= 0.0 and X_test.max() <= 1.0
    assert X_train.max() == 1.0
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
    assert len(np.unique(np.round(X_12x12, 6))) > 17
    np.testing.assert_array_equal(X_12x12, t.upsample_digits(X_8x8))
    assert t.INPUT_SIDE == 12 and t.SOURCE_SIDE == 8 and t.UPSAMPLE_ORDER == 3
    assert t.ARCHITECTURE == (144, 32, 16, 10)


def test_splits_and_upsample_are_deterministic() -> None:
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


# ------------------------------------------------------------- digits forward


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
    assert all(np.all(params[k] == 0.0) for k in ("b1", "b2", "b3"))
    assert sum(p.size for p in params.values()) == 5338
    # He init: standard deviation sqrt(2 / fan_in).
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
    full_probs, _ = t.forward(params, X_train)
    initial_loss = t.cross_entropy(full_probs, y_train)
    assert abs(initial_loss - np.log(10.0)) < 0.15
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
    assert np.isfinite(t.cross_entropy(np.array([[0.0, 1.0]]), np.array([0])))


# ------------------------------------------------------ backprop, Adam, checks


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
    max_abs, max_rel = t.gradient_check(params, X_train[:1], y_train[:1], eps=1e-5)
    assert max_abs < 1e-6 and max_rel < 1e-6


def test_adam_first_step_is_bias_corrected() -> None:
    params = {"w": np.array([1.0, -2.0]), "b": np.array([0.5])}
    grads = {"w": np.array([2.0, -4.0]), "b": np.array([0.0])}
    opt = t.Adam(params, lr=0.003)
    opt.step(params, grads)
    np.testing.assert_allclose(params["w"], [1.0 - 0.003, -2.0 + 0.003], atol=1e-12)
    assert params["b"] == pytest.approx(0.5, abs=1e-15)
    assert opt.t == 1
    opt.step(params, grads)
    np.testing.assert_allclose(params["w"], [1.0 - 0.006, -2.0 + 0.006], atol=1e-3)


def test_tiny_overfit_reaches_near_zero() -> None:
    loss, acc = t.overfit_tiny(steps=600, n_samples=32)
    assert loss < 0.01, f"tiny overfit loss was {loss:.6f}"
    assert acc == 1.0


def test_augmentation_count_range_and_blocks() -> None:
    X_train, X_test, y_train, _ = t.load_data()
    X_aug, y_aug = t.augment_training_data(X_train, y_train)
    assert X_aug.shape == (7185, 144) and y_aug.shape == (7185,)
    assert X_aug.dtype == np.float64
    assert X_test.shape == (360, 144)
    assert X_aug.min() >= 0.0 and X_aug.max() <= 1.0
    np.testing.assert_array_equal(X_aug[:1437], X_train)
    for block in range(5):
        np.testing.assert_array_equal(y_aug[block * 1437 : (block + 1) * 1437], y_train)
    for block in range(1, 5):
        shifted = X_aug[block * 1437 : (block + 1) * 1437]
        assert not np.allclose(shifted, X_train)
        assert np.count_nonzero(shifted) < np.count_nonzero(X_train)
    X_again, y_again = t.augment_training_data(X_train, y_train)
    np.testing.assert_array_equal(X_aug, X_again)
    np.testing.assert_array_equal(y_aug, y_again)


# ------------------------------------------------ EMNIST prep + alphabet helpers


def test_emnist_label_mappings_and_configs() -> None:
    configs = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["models"]
    assert configs["digits"]["classes"] == [str(d) for d in range(10)]
    assert configs["upper"]["classes"] == list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert configs["lower"]["classes"] == list("abcdefghijklmnopqrstuvwxyz")
    assert configs["mixed"]["classes"] == list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + list("abcdefghijklmnopqrstuvwxyz")
    assert "".join(emnist_data.BYCLASS_CLASSES) == "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    assert emnist_data.LETTERS_CLASSES == "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    assert emnist_data.INPUT_SIDE == 20 and emnist_data.SOURCE_SIDE == 28
    assert "biometrics.nist.gov" in emnist_data.URL and emnist_data.URL.endswith("gzip.zip")
    assert len(emnist_data.NEEDED_FILES) == 10
    for task in ("upper", "lower", "mixed"):
        cfg = configs[task]
        assert cfg["input_side"] == 20
        assert cfg["hidden"][0] > 0 and cfg["hidden"][1] > 0
        assert cfg["train"]["optimizer"] == "adamw"
        assert cfg["train"]["val_fraction"] > 0
        assert cfg["train"]["patience"] >= 1
        assert "augmentation" in cfg["train"]
        assert cfg["train"]["class_weight_power"] > 0
    assert configs["mixed"]["hidden"] == [128, 64]
    assert configs["upper"]["hidden"] == [96, 48] and configs["lower"]["hidden"] == [96, 48]


@pytest.mark.skipif(
    not (emnist_data.CACHE_DIR / "emnist_byclass_test_images_20.npy").exists(),
    reason="EMNIST cache not prepared (run `python emnist_data.py`; ~560 MB official download)",
)
def test_emnist_cache_counts_ranges_and_orientation_shape() -> None:
    from pathlib import Path

    info = emnist_data.verify_mappings()
    assert info["byclass"]["train_samples"] == 697932
    assert info["byclass"]["test_samples"] == 116323
    assert info["letters"]["train_samples"] == 124800
    assert info["letters"]["test_samples"] == 20800
    assert [chr(info["byclass"]["mapping"][i]) for i in (10, 35, 36, 61)] == ["A", "Z", "a", "z"]
    assert [chr(info["letters"]["mapping"][i]) for i in (1, 26)] == ["A", "Z"]
    expected = {"upper": (188958, 31346, 26), "lower": (163939, 27059, 26), "mixed": (352897, 58405, 52)}
    for task, (ntr, nte, nc) in expected.items():
        xtr, ytr, classes = emnist_data.task_data(task, "train")
        xte, yte, _ = emnist_data.task_data(task, "test")
        assert xtr.shape == (ntr, 400) and xte.shape == (nte, 400)
        assert len(classes) == nc
        assert ytr.min() == 0 and ytr.max() == nc - 1
        assert yte.min() == 0 and yte.max() == nc - 1
        assert xtr.dtype == np.uint8 and xte.dtype == np.uint8
        assert np.bincount(ytr, minlength=nc).min() > 100
        assert int(xtr.max()) > 200 and int(xtr.min()) == 0
    letters_x, letters_y = emnist_data.letters_test()
    assert letters_x.shape == (20800, 400)
    assert letters_y.min() == 0 and letters_y.max() == 25


def test_val_split_is_stratified_deterministic_and_disjoint() -> None:
    pytest.importorskip("torch")
    from train_alphabets import make_val_split

    y = np.repeat(np.arange(5), [100, 50, 200, 10, 3])
    tr, va = make_val_split(y, 0.1, 123)
    assert len(np.intersect1d(tr, va)) == 0
    assert len(tr) + len(va) == len(y)
    assert np.array_equal(np.sort(np.concatenate([tr, va])), np.arange(len(y)))
    for c in range(5):
        count = int(np.sum(y == c))
        n_val = max(1, int(round(count * 0.1)))
        assert int(np.sum(y[va] == c)) == n_val
    tr2, va2 = make_val_split(y, 0.1, 123)
    np.testing.assert_array_equal(tr, tr2)
    np.testing.assert_array_equal(va, va2)


def test_alphabet_mlp_and_augmentation_helpers() -> None:
    torch = pytest.importorskip("torch")
    from train_alphabets import MLP, augment_batch

    torch.manual_seed(0)
    model = MLP([400, 96, 48, 26])
    assert sum(p.numel() for p in model.parameters()) == model_utils.param_count([400, 96, 48, 26])
    x = torch.rand(5, 400)
    logits = model(x)
    assert logits.shape == (5, 26)
    assert torch.isfinite(logits).all()
    cfg = {"rotation_deg": 8.0, "translate_px": 1.4, "scale_delta": 0.07}
    aug = augment_batch(x.clamp(0, 1), cfg, 20)
    assert aug.shape == (5, 400)
    assert float(aug.min()) >= 0.0 and float(aug.max()) <= 1.0
    assert torch.isfinite(aug).all()
    # The same weights serialized to pack layout have the documented shapes.
    from train_alphabets import state_to_numpy

    pack_params = state_to_numpy(model)
    assert pack_params["W1"].shape == (400, 96)
    assert pack_params["W2"].shape == (96, 48)
    assert pack_params["W3"].shape == (48, 26)


# ------------------------------------------------------- exported model packs


def test_registry_and_configs_agree() -> None:
    registry = json.loads((MODELS_DIR / "registry.json").read_text(encoding="utf-8"))
    configs = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["models"]
    assert registry["schema"] == 2
    assert [m["id"] for m in registry["modes"]] == ORDER
    for m in registry["modes"]:
        pack = _load_pack(m["id"])
        cfg = configs[m["id"]]
        assert m["file"] == f"{m['id']}.json"
        assert m["class_count"] == len(cfg["classes"])
        assert m["architecture"] == pack["meta"]["architecture"]
        assert m["accuracy"] == pack["meta"]["test_accuracy"]
        assert pack["classes"] == cfg["classes"]
        assert pack["meta"]["dataset"] == cfg["dataset"]
        assert m["eval_name"] == pack["meta"]["eval_name"]


def test_all_packs_have_valid_parameters_and_checkpoint_encodings() -> None:
    for model_id in ORDER:
        pack = _load_pack(model_id)
        meta = pack["meta"]
        layers = meta["architecture"]
        classes = pack["classes"]
        params = _params_from_pack(pack)
        assert len(pack["weights"]["W1"]) == layers[0]
        assert len(pack["weights"]["W1"][0]) == layers[1]
        for name, shape in (
            ("W1", (layers[0], layers[1])), ("b1", (layers[1],)),
            ("W2", (layers[1], layers[2])), ("b2", (layers[2],)),
            ("W3", (layers[2], layers[3])), ("b3", (layers[3],)),
        ):
            assert params[name].shape == shape
            assert np.isfinite(params[name]).all()
            assert np.allclose(params[name], np.round(params[name], 7))
        assert meta["param_count"] == model_utils.param_count(layers)
        assert meta["param_count"] == sum(p.size for p in params.values())
        assert meta["weight_decimals"] == 7
        assert meta["checkpoint_encoding"] == "int16-le-base64"
        assert meta["checkpoint_scale"] > 0
        assert meta["class_count"] == len(classes) == layers[-1]
        assert int(meta["final_epoch"]) == len(pack["history"]) - 1
        assert meta["recorded_epochs"] == len(pack["history"]) - 1
        for e, entry in enumerate(pack["history"]):
            assert entry["epoch"] == e
            for key in (["train_loss", "train_acc", "test_loss", "test_acc"] if model_id == "digits" else ["train_loss", "train_acc", "val_loss", "val_acc"]):
                assert isinstance(entry[key], (int, float)) and np.isfinite(entry[key])
            if e < meta["final_epoch"]:
                assert isinstance(entry["params_b64"], str) and len(entry["params_b64"]) > 100
                raw = base64.b64decode(entry["params_b64"])
                assert len(raw) == 2 * model_utils.param_count(layers)
                decoded = model_utils.decode_checkpoint(entry["params_b64"], layers, meta["checkpoint_scale"])
                for name, shape in (("W1", (layers[0], layers[1])), ("W2", (layers[1], layers[2])), ("W3", (layers[2], layers[3]))):
                    assert decoded[name].shape == shape
                    assert np.isfinite(decoded[name]).all()
                # Quantization error is bounded by half a step.
                step = 1.0 / float(meta["checkpoint_scale"])
                assert np.max(np.abs(decoded["b3"])) <= 32767 * step
            else:
                assert entry["params_b64"] is None
        # Real checkpoints: stored probe probabilities match NumPy replay at every epoch.
        probe_id = meta["checkpoint_probe_sample_id"]
        sample = next(s for s in pack["samples"] if s["id"] == probe_id)
        probe_x = model_utils.sample_feature_vector(pack, sample)
        max_diff = 0.0
        for e, entry in enumerate(pack["history"]):
            if e == meta["final_epoch"]:
                epoch_params = params
            else:
                epoch_params = model_utils.decode_checkpoint(entry["params_b64"], layers, meta["checkpoint_scale"])
            probs = model_utils.forward_pack_params(epoch_params, probe_x)
            stored = np.asarray(entry["probe_probs"], dtype=np.float64)
            assert stored.shape == (len(classes),)
            assert abs(float(stored.sum()) - 1.0) < 1e-5
            max_diff = max(max_diff, float(np.max(np.abs(probs - stored))))
        assert max_diff < 1e-6, f"{model_id}: probe replay mismatch {max_diff}"
        # Final top-level weights reproduce the last epoch probe exactly (rounded).
        final_probs = model_utils.forward_pack_params(params, probe_x)
        np.testing.assert_allclose(final_probs, pack["history"][-1]["probe_probs"], atol=1e-6, rtol=0)


def test_pack_evaluation_metrics_and_explorer() -> None:
    expected = {
        "digits": (360, 0.9833333, 98.33),
        "upper": (31346, 0.9554329, 95.54),
        "lower": (27059, 0.9212462, 92.12),
        "mixed": (58405, 0.8185943, 81.86),
    }
    for model_id in ORDER:
        pack = _load_pack(model_id)
        ev = pack["evaluation"]
        n = len(pack["classes"])
        samples_expected, acc_expected, _ = expected[model_id]
        assert ev["samples"] == samples_expected
        assert ev["accuracy"] == pytest.approx(acc_expected, abs=1e-7)
        cm = np.asarray(ev["confusion_matrix"], dtype=np.int64)
        assert cm.shape == (n, n)
        assert int(cm.sum()) == samples_expected
        assert float(np.trace(cm) / cm.sum()) == pytest.approx(ev["accuracy"], abs=1e-6)
        assert pack["meta"]["test_accuracy"] == ev["accuracy"]
        assert 0.0 <= ev["macro_precision"] <= 1.0
        assert 0.0 <= ev["macro_recall"] <= 1.0
        assert 0.0 <= ev["macro_f1"] <= 1.0
        per_class = ev["per_class"]
        assert len(per_class) == n
        f1s = []
        for i, pc in enumerate(per_class):
            support = int(cm[i].sum())
            tp = int(cm[i, i])
            assert pc["index"] == i and pc["label"] == pack["classes"][i]
            assert pc["support"] == support and pc["correct"] == tp and pc["errors"] == support - tp
            assert pc["accuracy"] == pytest.approx(tp / support if support else 0.0, abs=1e-6)
            p, r = pc["precision"], pc["recall"]
            expected_f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
            assert pc["f1"] == pytest.approx(expected_f1, abs=1e-5)
            f1s.append(pc["f1"])
        assert ev["macro_f1"] == pytest.approx(float(np.mean(f1s)), abs=1e-5)
        # Confused pairs sorted by count and consistent with the matrix.
        counts = [p["count"] for p in ev["confused_pairs"]]
        assert counts == sorted(counts, reverse=True)
        for pair in ev["confused_pairs"][:10]:
            assert pair["true"] != pair["pred"]
            assert cm[pair["true"], pair["pred"]] == pair["count"]
            assert pair["true_label"] == pack["classes"][pair["true"]]
            assert pair["pred_label"] == pack["classes"][pair["pred"]]
        # Explorer subset and per-class ids.
        ex = pack["explorer"]
        ids = {s["id"] for s in pack["samples"]}
        assert ex["sample_count"] == len(pack["samples"])
        assert len(ids) == len(pack["samples"])
        if model_id == "digits":
            assert len(pack["samples"]) == 360
        else:
            assert 500 < len(pack["samples"]) < samples_expected
        assert len(ex["misclassified_ids"]) == sum(1 for s in pack["samples"] if not s["correct"])
        assert len(ex["misclassified_ids"]) > 0
        for key in ("misclassified_ids", "correct_ids", "low_confidence_ids", "high_confidence_error_ids"):
            assert set(ex[key]) <= ids
        assert set(ex["misclassified_ids"]).isdisjoint(ex["correct_ids"])
        assert set(ex["misclassified_ids"]) | set(ex["correct_ids"]) == ids
        for c in range(n):
            entry = ex["per_class"][c]
            assert entry["label"] == pack["classes"][c]
            assert len(entry["all"]) == len(entry["correct"]) + len(entry["incorrect"])
            assert set(entry["all"]) == set(entry["correct"]) | set(entry["incorrect"])
            if model_id != "digits":
                assert len(entry["incorrect"]) >= 1 and len(entry["correct"]) >= 1
        # Embedded sample metadata and probability validation.
        for s in pack["samples"]:
            probs = np.asarray(s["probs"], dtype=np.float64)
            assert probs.shape == (n,)
            assert probs.min() >= 0.0 and probs.max() <= 1.0
            assert abs(float(probs.sum()) - 1.0) < 1e-5
            assert int(probs.argmax()) == s["pred"] and s["pred_label"] == pack["classes"][s["pred"]]
            assert s["label"] == pack["classes"][s["label_index"]]
            assert s["confidence"] == pytest.approx(float(probs[s["pred"]]), abs=1e-6)
            assert s["correct"] == (s["pred"] == s["label_index"])
            assert s["is_low_confidence"] == (s["confidence"] < 0.6 or s["top2_gap"] < 0.15)
            assert s["is_high_confidence_error"] == ((not s["correct"]) and s["confidence"] >= 0.9)
            if s.get("image_b64"):
                assert len(base64.b64decode(s["image_b64"])) == pack["meta"]["input_features"]
            else:
                assert len(s["features"]) == pack["meta"]["input_features"]
        # Diagnostics summary thresholds.
        assert 0 < ev["low_confidence"]["count"] <= samples_expected
        assert 0 < ev["high_confidence_errors"]["count"] <= samples_expected
        if model_id == "mixed":
            ci = ev["case_insensitive_letters"]
            assert ci["samples"] == 20800
            assert ci["accuracy"] == pytest.approx(0.9116346, abs=1e-7)
            assert "Letters" in ci["split"]


def test_digits_model_is_preserved_from_v110() -> None:
    pack = _load_pack("digits")
    meta = pack["meta"]
    assert meta["architecture"] == [144, 32, 16, 10]
    assert meta["init_seed"] == 0 and meta["shuffle_seed"] == 0 and meta["split_seed"] == 42
    assert meta["requested_epochs"] == 45 and meta["final_epoch"] == 45
    assert meta["test_accuracy"] == pytest.approx(354 / 360, abs=1e-7)
    assert meta["param_count"] == 5338
    payload = json.dumps({"weights": pack["weights"], "biases": pack["biases"]}, separators=(",", ":"))
    digest = hashlib.sha256(payload.encode()).hexdigest()
    assert digest == DIGITS_WEIGHT_SHA256, "digits final model weights changed from the preserved v1.1.0 model"
    assert len(pack["explorer"]["misclassified_ids"]) == 6
    mis_source = [pack["samples"][i]["source_index"] for i in pack["explorer"]["misclassified_ids"]]
    assert mis_source == [36, 51, 64, 127, 172, 325]


def test_requirements_are_pinned() -> None:
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8").strip().splitlines()
    assert req == ["numpy==2.3.5", "scipy==1.17.1", "scikit-learn==1.9.0"]
    dev = (ROOT / "requirements-dev.txt").read_text(encoding="utf-8")
    assert "-r requirements.txt" in dev and "pytest==" in dev
