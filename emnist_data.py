"""EMNIST dataset preparation for the character playground.

Downloads the official NIST EMNIST ``gzip.zip`` archive (if needed), extracts
the ByClass and Letters IDX files, fixes the documented row/column orientation
(transpose each 28x28 bitmap), and caches 20x20 uint8 arrays plus label maps
under ``data/emnist/cache`` (gitignored).

Label mappings (verified against the mapping files shipped in the archive):

* EMNIST ByClass: 0-9 = digits, 10-35 = A-Z, 36-61 = a-z (62 classes).
* EMNIST Letters: 1-26 = A-Z, case-insensitive / merged case (26 classes).

ByClass gives case-pure subsets for the Uppercase (A-Z), Lowercase (a-z) and
Mixed-case (A-Z + a-z) tasks. EMNIST Letters is kept for the case-insensitive
letters evaluation reported alongside the mixed-case model.
"""

from __future__ import annotations

import gzip
import os
import struct
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "emnist"
ZIP_PATH = DATA_DIR / "gzip.zip"
EXTRACT_DIR = DATA_DIR / "extracted"
CACHE_DIR = DATA_DIR / "cache"
URL = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"

SOURCE_SIDE = 28
INPUT_SIDE = 20
INPUT_FEATURES = INPUT_SIDE * INPUT_SIDE

BYCLASS_CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
LETTERS_CLASSES = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
NEEDED_FILES = (
    "emnist-byclass-mapping.txt",
    "emnist-byclass-train-images-idx3-ubyte.gz",
    "emnist-byclass-train-labels-idx1-ubyte.gz",
    "emnist-byclass-test-images-idx3-ubyte.gz",
    "emnist-byclass-test-labels-idx1-ubyte.gz",
    "emnist-letters-mapping.txt",
    "emnist-letters-train-images-idx3-ubyte.gz",
    "emnist-letters-train-labels-idx1-ubyte.gz",
    "emnist-letters-test-images-idx3-ubyte.gz",
    "emnist-letters-test-labels-idx1-ubyte.gz",
)


def _say(message: str) -> None:
    print(message, flush=True)


def ensure_zip(path: Path = ZIP_PATH) -> Path:
    """Download the official EMNIST archive if it is not already on disk."""
    if path.exists() and path.stat().st_size > 500_000_000:
        return path
    import requests

    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".zip.part")
    _say(f"Downloading {URL} -> {path}")
    with requests.get(URL, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        done = 0
        last_report = 0
        with open(part, "wb") as handle:
            for chunk in response.iter_content(1024 * 512):
                if not chunk:
                    continue
                handle.write(chunk)
                done += len(chunk)
                if done - last_report >= 25_000_000:
                    last_report = done
                    _say(f"  {done / 1e6:.1f} / {total / 1e6:.1f} MB")
    os.replace(part, path)
    return path


def extract_gz_files(zip_path: Path = ZIP_PATH, out_dir: Path = EXTRACT_DIR) -> Path:
    """Extract only the ByClass and Letters IDX / mapping files from the zip."""
    gzip_dir = out_dir / "gzip"
    gzip_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        for name in NEEDED_FILES:
            member = f"gzip/{name}"
            destination = gzip_dir / name
            if not destination.exists():
                with archive.open(member) as src, open(destination, "wb") as dst:
                    while True:
                        block = src.read(1024 * 1024)
                        if not block:
                            break
                        dst.write(block)
    return gzip_dir


def _read_idx_images_gz(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        magic, count, rows, cols = struct.unpack(">IIII", handle.read(16))
        if magic != 2051 or rows != SOURCE_SIDE or cols != SOURCE_SIDE:
            raise ValueError(f"Unexpected IDX header in {path.name}: {magic}, {rows}x{cols}")
        raw = np.frombuffer(handle.read(), dtype=np.uint8)
    return raw.reshape(count, rows, cols)


def _read_idx_labels_gz(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        magic, count = struct.unpack(">II", handle.read(8))
        if magic != 2049:
            raise ValueError(f"Unexpected label magic in {path.name}: {magic}")
        labels = np.frombuffer(handle.read(), dtype=np.uint8)
    if labels.shape[0] != count:
        raise ValueError(f"Label count mismatch in {path.name}")
    return labels.copy()


def _downsample_batch(images_t: "object", side: int) -> np.ndarray:
    """Area-interpolate a (N, 28, 28) uint8 tensor to (N, side*side) uint8."""
    import torch
    import torch.nn.functional as F

    x = images_t.to(dtype=torch.float32).unsqueeze(1)  # N, 1, 28, 28
    y = F.interpolate(x, size=(side, side), mode="area")
    return y.squeeze(1).round().clamp(0, 255).to(torch.uint8).numpy().reshape(x.shape[0], -1)


def _convert_split(gzip_dir: Path, prefix: str, side: int, chunk: int = 50_000) -> tuple[np.ndarray, np.ndarray]:
    """Load 28x28 IDX gz, transpose to upright orientation, downsample to side x side."""
    import torch

    images = _read_idx_images_gz(gzip_dir / f"{prefix}-images-idx3-ubyte.gz")
    labels = _read_idx_labels_gz(gzip_dir / f"{prefix}-labels-idx1-ubyte.gz")
    n = images.shape[0]
    out = np.empty((n, side * side), dtype=np.uint8)
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        block = images[start:stop].transpose(0, 2, 1).copy()  # EMNIST files are transposed
        out[start:stop] = _downsample_batch(torch.from_numpy(block), side)
    return out, labels


def _cache_name(prefix: str, side: int) -> str:
    return f"{prefix.replace('-', '_')}_{side}.npy"


def prepare_cache(
    cache_dir: Path = CACHE_DIR,
    zip_path: Path = ZIP_PATH,
    force: bool = False,
    verbose: bool = True,
) -> dict[str, Path]:
    """Ensure 20x20 ByClass and Letters uint8 caches exist; return their paths."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    ensure_zip(zip_path)
    gzip_dir = extract_gz_files(zip_path, EXTRACT_DIR)
    prefixes = {
        "byclass_train": "emnist-byclass-train",
        "byclass_test": "emnist-byclass-test",
        "letters_train": "emnist-letters-train",
        "letters_test": "emnist-letters-test",
    }
    paths: dict[str, Path] = {}
    for key, prefix in prefixes.items():
        images_path = cache_dir / _cache_name(prefix + "-images", INPUT_SIDE)
        labels_path = cache_dir / _cache_name(prefix + "-labels", INPUT_SIDE)
        if force or not images_path.exists() or not labels_path.exists():
            if verbose:
                _say(f"Preparing {key} ({INPUT_SIDE}x{INPUT_SIDE} uint8)...")
            images, labels = _convert_split(gzip_dir, prefix, INPUT_SIDE)
            np.save(images_path, images)
            np.save(labels_path, labels)
            if verbose:
                _say(f"  {images.shape[0]:,} samples -> {images_path.name}, {labels_path.name}")
        paths[key + "_images"] = images_path
        paths[key + "_labels"] = labels_path
    return paths


def load_split(split: str, cache_dir: Path = CACHE_DIR) -> tuple[np.ndarray, np.ndarray]:
    """Memory-map cached 20x20 uint8 images and labels for byclass/letters train/test."""
    prepare_cache(cache_dir)
    base = "byclass" if split.startswith("byclass") else "letters"
    part = "train" if split.endswith("train") else "test"
    images_path = cache_dir / _cache_name(f"emnist-{base}-{part}-images", INPUT_SIDE)
    labels_path = cache_dir / _cache_name(f"emnist-{base}-{part}-labels", INPUT_SIDE)
    return np.load(images_path, mmap_mode="r"), np.load(labels_path)


def task_data(
    task: str, split: str = "train", cache_dir: Path = CACHE_DIR
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return (20x20 uint8 images, remapped labels, class names) for upper/lower/mixed.

    ``upper``: ByClass labels 10-35 -> A-Z.
    ``lower``: ByClass labels 36-61 -> a-z.
    ``mixed``: ByClass labels 10-61 -> A-Z then a-z (52 classes).
    """
    if task not in {"upper", "lower", "mixed"}:
        raise ValueError(f"Unknown alphabet task: {task}")
    images, raw_labels = load_split(f"byclass_{split}", cache_dir)
    if task == "upper":
        mask = (raw_labels >= 10) & (raw_labels <= 35)
        labels = raw_labels[mask].astype(np.int64) - 10
        classes = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    elif task == "lower":
        mask = (raw_labels >= 36) & (raw_labels <= 61)
        labels = raw_labels[mask].astype(np.int64) - 36
        classes = list("abcdefghijklmnopqrstuvwxyz")
    else:
        mask = (raw_labels >= 10) & (raw_labels <= 61)
        labels = raw_labels[mask].astype(np.int64) - 10
        classes = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + list("abcdefghijklmnopqrstuvwxyz")
    return np.ascontiguousarray(images[mask]), labels, classes


def letters_test(cache_dir: Path = CACHE_DIR) -> tuple[np.ndarray, np.ndarray]:
    """EMNIST Letters test split: 1-26 -> 0-25 (merged case, case-insensitive)."""
    images, labels = load_split("letters_test", cache_dir)
    if int(labels.min()) != 1 or int(labels.max()) != 26:
        raise ValueError("Unexpected EMNIST Letters label range")
    return np.asarray(images), np.asarray(labels, dtype=np.int64) - 1


def verify_mappings(cache_dir: Path = CACHE_DIR) -> dict:
    """Sanity-check counts, label ranges and mapping files; returns a small report."""
    prepare_cache(cache_dir)
    gzip_dir = extract_gz_files(ZIP_PATH, EXTRACT_DIR)
    report: dict = {}
    for base, expected in (("byclass", 62), ("letters", 26)):
        mapping_lines = (gzip_dir / f"emnist-{base}-mapping.txt").read_text().strip().splitlines()
        mapping = {int(line.split()[0]): int(line.split()[1]) for line in mapping_lines}
        assert len(mapping) == expected
        if base == "byclass":
            assert [chr(mapping[i]) for i in range(62)] == list(BYCLASS_CLASSES)
        else:
            assert [chr(mapping[i]) for i in range(1, 27)] == list(LETTERS_CLASSES)
        train_labels = np.load(cache_dir / _cache_name(f"emnist-{base}-train-labels", INPUT_SIDE))
        test_labels = np.load(cache_dir / _cache_name(f"emnist-{base}-test-labels", INPUT_SIDE))
        report[base] = {
            "mapping": mapping,
            "train_samples": int(train_labels.shape[0]),
            "test_samples": int(test_labels.shape[0]),
            "train_counts": np.bincount(train_labels).tolist(),
            "test_counts": np.bincount(test_labels).tolist(),
        }
    return report


if __name__ == "__main__":
    info = verify_mappings()
    for name, r in info.items():
        _say(f"{name}: train={r['train_samples']:,} test={r['test_samples']:,}")
    for task in ("upper", "lower", "mixed"):
        xtr, ytr, classes = task_data(task, "train")
        xte, yte, _ = task_data(task, "test")
        _say(
            f"{task}: {xtr.shape[0]:,} train / {xte.shape[0]:,} test, "
            f"{len(classes)} classes, labels {ytr.min()}..{ytr.max()}, "
            f"top-5 train counts {np.bincount(ytr).tolist()[:5]}"
        )
