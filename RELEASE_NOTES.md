# v1.0.0 — Handwritten digits

Released 2026-12-15.

A complete, offline, single-file neural-network demo: a 64 → 32 → 16 → 10 MLP trained
from scratch in NumPy on UCI handwritten digits, exported to float64 JSON, and reimplemented
in JavaScript for the browser.

## Highlights

- **Live drawing pad** with mouse, pen and finger support, live predictions, undo, clear,
  an 8 × 8 preview and centre-of-mass preprocessing.
- **Animated network diagram** showing the strongest 28 / 24 / 18 edges per layer as cubic
  Béziers (amber = positive, blue = negative) with particles whose speed and brightness
  follow `|w × activation|`. Hover any neuron to trace its edges.
- **Prediction panel** with a large predicted digit, confidence, and ten probability bars
  that format tiny values as `<0.1%`.
- **Training replay** over epochs 0–45 with a 16 × 10 output-weight heatmap, selectable
  weights, a signed weight-trajectory sparkline, a loss sparkline and a followed accuracy
  badge.
- **Held-out samples and mistakes**: browse all 360 test digits or cycle the 8
  misclassifications with `true: X` / `called Y` tags.
- **My Tests**: the latest six of your own drawings are saved in memory when you press Clear;
  click a thumbnail to reload it. Nothing is written to `localStorage`.
- **Demo, full screen and shortcuts**: animated pre-recorded `0`, `3`, `7`, `4`; Fullscreen
  API; `C`, `F`, `N`, `M`, `Space`, `←`/`→`, `Ctrl+Z`, `Esc`, `?`.
- **Responsive and accessible**: 3 columns ≥1100 px, stacked below, horizontally scrollable
  network on small screens, reduced-motion support, visible focus rings, screen-reader
  announcements, and offscreen caching of the static edge layer.

## Model

| | |
| --- | --- |
| Architecture | 64 → 32 ReLU → 16 ReLU → 10 softmax (float64) |
| Parameters | 2,778 |
| Training data | 1,437 digits + 4 one-pixel shifted copies each = 7,185 samples |
| Test data | 360 held-out digits (stratified 80/20 split, `random_state=42`) |
| Optimizer | Adam, `lr=0.003`, `β1=0.9`, `β2=0.999`, `ε=1e-8`, bias-corrected |
| Schedule | 45 epochs × 90 mini-batches of 80, shuffled each epoch |
| Init / shuffle seed | 42 / 0 (He normal weights, zero biases) |
| Test accuracy | **97.78%** (352 / 360), 8 misclassified |
| Test cross-entropy | 0.0733 |
| Augmented train accuracy / loss | 99.03% / 0.0368 |
| JS vs Python max probability difference | 5.00 × 10⁻¹³ over all 360 test vectors |

Misclassified held-out indices: `36, 93, 128, 140, 161, 178, 228, 319` (true → predicted:
`6→4, 9→7, 3→2, 0→6, 8→1, 8→3, 1→5, 8→6`).

## Verification

- `python -m pytest -q` → **13 passed** (gradient check max abs error 4.37 × 10⁻¹¹; tiny
  overfit loss 0.000554; export contract and build self-containment checks).
- `node test.cjs` → **7 passed, 0 failed**; writes `pred.json` (JS vs Python max diff
  5.00 × 10⁻¹³, 0 argmax mismatches). These tests use a mock DOM and mock canvas and do not
  test real browser rendering.
- Browser checks in Chromium via Playwright:
  - viewports 360, 390, 720, 768, 1024, 1100, 1280, 1440, 1920, 2560 and 3840 px: no page
    horizontal overflow or broken layout;
  - 61 animation frames in 1.0 s with particles active (~60 fps);
  - Lighthouse 13.8.0 accessibility audit (mobile preset over local HTTP): **100 / 100**;
  - axe-core 4.10.2 (WCAG 2.0/2.1 A/AA + best-practice): 0 violations at 1440 px and 360 px;
  - reduced-motion media emulation: CSS transitions disabled and particles not drawn;
  - manual flows: draw → predict, clear → My Tests, mistake viewer, demo, replay, shortcuts,
    full screen.
- Training time on the development machine: about 1.3–2 seconds. `meta.train_seconds` is
  the only field that varies between identical runs.

## Release assets

| Asset | Size | SHA-256 |
| --- | --- | --- |
| `Digits.html` | 550,233 bytes | `b46b38b215141f83dc17151a8021e6309c195df9a81723b2a69ed2ebb56e6767` |
| `model.json` | 265,345 bytes | `68f53cf35ea305eea73843b3b1dbda01ab20e9a53d17d9b9b1365920f225fa4f` |

`Digits.html` is fully self-contained: open it offline in any modern browser. Rebuilding with
`python train.py` using the pinned dependencies reproduces the model and viewer; the
`train_seconds` metadata (and therefore the HTML checksum) can differ slightly.

## Known limitations

- The split is random and stratified, not writer-independent; the same writers may appear
  in train and test.
- Mouse, pen and finger strokes are out-of-distribution compared with the NIST-derived 8 × 8
  digits, even after bounding-box, centre-of-mass and contrast normalisation.
- Seeds were compared on the test split during development (the shipped pair was chosen for
  8 errors at 97.78%), so the headline accuracy is a development estimate.
- The model is a 2,778-parameter MLP with only ±1 px shift augmentation, no rotations or
  elastic distortions.
- My Tests history is intentionally memory-only and disappears on refresh.
- Automated browser checks were run in Chromium; real rendering is not covered by the Node
  test suite.

## Data and font credits

- UCI Machine Learning Repository, *Optical Recognition of Handwritten Digits* (Alpaydin &
  Kaynak, 1998), DOI 10.24432/C53G6X, CC BY 4.0 — loaded via
  `sklearn.datasets.load_digits`.
- Space Grotesk, Instrument Serif and IBM Plex Mono are embedded under the SIL Open Font
  License 1.1.

## Thank-you notes

Built stage by stage in 19 commits, from empty scaffold to a tested, offline release.
