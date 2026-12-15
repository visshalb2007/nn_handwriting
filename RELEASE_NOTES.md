# v1.1.0 — Handwritten digits on 12 × 12 inputs

Released 2026-12-15. Supersedes [v1.0.0](#v100) (8 × 8 inputs, 97.78% test accuracy).

The neural-network demo now runs on **12 × 12 inputs (144 features)** instead of 8 × 8.
Because `sklearn.datasets.load_digits` only ships 8 × 8 images, every digit is bicubically
upsampled by 1.5× (`scipy.ndimage.zoom(order=3)`, clipped to `[0, 1]`) before the split and
training. The whole stack — NumPy model, exported JSON, JavaScript inference, drawing
preprocessing, 12 × 12 preview, 12 × 12 network pixel block, labels, tests and docs — uses
the new grid.

## What changed

- **Input layer:** 64 → **144** features; `W1` is now 144 × 32; total parameters 5,338.
- **Training:** 45 epochs × 90 mini-batches of 80 on 7,185 samples (1,437 originals + four
  ±1-pixel shifted copies of each 12 × 12 image).
- **Seeds re-checked and changed:** init seed 0, shuffle seed 0 (split seed stays 42).
- **Held-out accuracy:** **98.33%** (354 / 360), **6 errors**, up from 97.78% (352 / 360,
  8 errors) on the same split.
- **Preprocessing for drawings:** rasterize at 64 × 64, crop to the ink bounding box,
  area-average the longest side to **10 pixels** (12 − 2), centre by centre of mass at
  (6, 6), normalize peak to 1.
- **Demo paths re-authored** for the retrained model (still `0`, `3`, `7`, `4`, all >98%
  confidence).
- **UI:** 12 × 12 input preview, 12 × 12 pixel block and layer label, header reads
  `144 → 32 → 16 → 10`, 144-pixel copy, refreshed screenshots and demo GIF.
- **Version metadata:** `model.json` `meta.version` is `1.1.0`.

## Model

| | |
| --- | --- |
| Architecture | 144 → 32 ReLU → 16 ReLU → 10 softmax (float64) |
| Input | 8 × 8 UCI digits scaled to 0–1 → bicubic ×1.5 → 12 × 12 (144 values) |
| Parameters | 5,338 (4,640 + 528 + 170) |
| Training data | 1,437 originals + 4 shifted copies each = 7,185 samples |
| Test data | 360 held-out digits (same stratified 80/20 split, `random_state=42`) |
| Optimizer | Adam, `lr=0.003`, `β1=0.9`, `β2=0.999`, `ε=1e-8`, bias-corrected |
| Schedule | 45 epochs × 90 mini-batches of 80, shuffled each epoch |
| Init / shuffle seed | 0 / 0 (He normal weights, zero biases) |
| Test accuracy | **98.33%** (354 / 360), 6 misclassified |
| Test cross-entropy | 0.0915 |
| Augmented train accuracy / loss | 99.36% / 0.0216 |
| JS vs Python max probability difference | 5.00 × 10⁻¹³ over all 360 test vectors |

Misclassified held-out indices: `36, 51, 64, 127, 172, 325` (true → predicted:
`6→0, 8→9, 3→9, 8→1, 8→1, 1→9`).

The headline accuracy is a development estimate: seeds were compared on the test split
during development, both before and after the 12 × 12 change (the chosen run had 6 errors
and initial loss 2.3996 vs ln 10 = 2.3026).

## Verification

- `python -m pytest -q` → **14 passed** (adds an 8 × 8 → 12 × 12 upsample test; gradient check
  across all 5,338 parameters with max abs error 4.19 × 10⁻¹¹; tiny overfit loss 0.000340;
  export contract and build self-containment checks).
- `node test.cjs` → **7 passed, 0 failed**; writes `pred.json` (JS vs Python max diff
  5.00 × 10⁻¹³, 0 argmax mismatches). These tests use a mock DOM and mock canvas and do not
  test real browser rendering.
- Browser checks in Chromium via Playwright on this build:
  - viewports 360, 390, 768, 1024, 1280, 1440, 1920 and 3840 px: no horizontal page
    overflow or broken layout;
  - 62 animation frames in 1.02 s with particles active (~60 fps);
  - Lighthouse 13.8.0 accessibility audit (mobile preset over local HTTP): **100 / 100**;
  - axe-core 4.10.2 (WCAG 2.0/2.1 A/AA + best-practice): 0 violations at 1440 px and 360 px;
  - manual flows: sample load, draw → predict (hand-drawn `3` → 99.91%), clear → My Tests,
    demo (`0, 3, 7, 4` all held with >98% confidence), mistake view, replay and shortcuts.
- Fresh clone → `python train.py` → `node test.cjs` → `pytest` was verified for v1.0.0; the
  same flow is rerun for this build before publishing.

## Release assets

| Asset | Size | SHA-256 |
| --- | --- | --- |
| `Digits.html` | 861,843 bytes | `cf222f6a8ee3cda43ffe7387f0eb796f00643df9f45fdfa99ee8006b1da99cc7` |
| `model.json` | 576,242 bytes | `bb646dfa071faf9427fc3f6b385624c78d1170274d961b307e76c292338daa90` |

`Digits.html` is fully self-contained: open it offline in any modern browser. Rebuilding
with `python train.py` using the pinned dependencies reproduces the model and viewer; the
`train_seconds` metadata (and therefore the HTML checksum) can differ slightly.

## Known limitations

- **12 × 12 is interpolated, not new native detail.** The source is still sklearn's 8 × 8
  UCI digits; bicubic upsampling cannot recover information absent from the 8 × 8 images.
  A genuinely higher-resolution model would need a higher-resolution dataset.
- The split is random and stratified, not writer-independent; the same writers may appear
  in train and test.
- Mouse, pen and finger strokes are out-of-distribution compared with the upsampled UCI
  digits, even after bounding-box, centre-of-mass and contrast normalisation.
- Seeds were compared on the test split during development, so 98.33% is a development
  estimate.
- The model is a 5,338-parameter MLP with only ±1 px shift augmentation, no rotations or
  elastic distortions.
- My Tests history is intentionally memory-only and disappears on refresh.
- Automated browser checks were run in Chromium; real rendering is not covered by the Node
  test suite.

## Data and font credits

- UCI Machine Learning Repository, *Optical Recognition of Handwritten Digits* (Alpaydin &
  Kaynak, 1998), DOI 10.24432/C53G6X, CC BY 4.0 — loaded via
  `sklearn.datasets.load_digits` (8 × 8) and bicubically upsampled to 12 × 12 in `train.py`.
- Space Grotesk, Instrument Serif and IBM Plex Mono are embedded under the SIL Open Font
  License 1.1.

## v1.0.0

The first release used the raw 8 × 8 inputs (64 → 32 → 16 → 10, 2,778 parameters), seeds
42 / 0, and scored 97.78% (352 / 360, 8 errors). Its `Digits.html` and notes remain available
on the [v1.0.0 release page](https://github.com/visshalb2007/nn_handwriting/releases/tag/v1.0.0).
