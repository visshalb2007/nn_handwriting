# Handwritten digits

A tiny neural network (**64 → 32 → 16 → 10**) trained from scratch with NumPy on the UCI
handwritten digits dataset, then shipped as a **single offline HTML file** you can draw on.

Draw a digit and watch every layer think. The page runs the network in JavaScript, animates
the strongest positive (amber) and negative (blue) connections with particles, lets you
inspect the learned output weights, replay all 45 training epochs, browse held-out samples
and the eight misclassified ones, and keeps the latest six of your own drawings in a
memory-only **My Tests** strip.

![Animated demo: play demo draws 0 and 3 while the network and prediction update live](docs/demo.gif)

## Try it / download

**Download:** [**Digits.html**](https://github.com/visshalb2007/nn_handwriting/releases/latest/download/Digits.html)
— one self-contained file (~550 KB), no network requests, no build step, no server. The same
file is committed here as [`Digits.html`](./Digits.html) and attached to the
[v1.0.0 release](https://github.com/visshalb2007/nn_handwriting/releases/tag/v1.0.0).

Source: [github.com/visshalb2007/nn_handwriting](https://github.com/visshalb2007/nn_handwriting).

Open it in Chrome, Edge, Firefox, or Safari. Everything (fonts, model, CSS, JS) is inlined.
For a local checkout, double-click `Digits.html` or:

```bash
python -m http.server 8000
# then open http://localhost:8000/Digits.html
```

The same file is the `v1.0.0` release artifact (`Digits.html`), with checksums in
[RELEASE_NOTES.md](RELEASE_NOTES.md).

| Desktop (1440 px) | Mobile (390 px) |
| --- | --- |
| ![Desktop screenshot](docs/screenshots/desktop.png) | <img src="docs/screenshots/mobile.png" width="270" alt="Mobile layout: input canvas first, horizontally scrollable network diagram, prediction, stacked analytics"> |

More screenshots: [misclassified example](docs/screenshots/mistake.png).

### What you can do

- **Draw** with a mouse, pen, or finger. Live predictions update while you draw and settle
  when you lift the pointer. `Ctrl+Z` / Undo removes the last stroke.
- **Clear** (`C`) archives the drawing in My Tests, then resets the pad.
- **View a mistake** (`M`) cycles through all 8 held-out misclassifications with `true: X` and
  `called Y` tags; **Next sample** (`N`) walks through the 360 held-out digits.
- **Play demo** animates pre-recorded strokes for `0`, `3`, `7`, `4` without any input.
- **Training replay** scrubs epochs 0–45 (`←` / `→`, `Space` to play/pause). The 16 × 10
  output-weight heatmap, the selected-weight sparkline, the loss curve, the accuracy badge
  and the three stat readouts all follow the same epoch.
- Click any heatmap cell to change the selected weight (`H2[8] → 1` by default).
- Hover a neuron in the network diagram to trace its incoming and outgoing edges.
- **Full screen** (`F`) uses the Fullscreen API. `?` opens the shortcut tooltip.

## Experiments

The architecture, optimizer and augmentation were kept fixed; the table below records the
actual development runs that led to the shipped model. All rows use He initialization, Adam
(`lr=0.003`, `β1=0.9`, `β2=0.999`, `ε=1e-8`), 45 epochs × 90 mini-batches of 80, and four
±1-pixel shifted copies of each training image (7,185 samples).

| Init seed | Shuffle seed | Shift interpolation | Test accuracy | Errors / 360 | Test loss |
| --- | --- | --- | --- | --- | --- |
| 42 | 42 | clean 1 px shifts | 96.94% | 11 | 0.0975 |
| **42** | **0** | **clean 1 px shifts** | **97.78%** | **8** | **0.0733** |
| 42 | 7 | clean 1 px shifts | 98.06% | 7 | 0.0745 |
| 42 | 11 | clean 1 px shifts | 98.61% | 5 | 0.0453 |
| 42 | 14 | clean 1 px shifts | 98.61% | 5 | 0.0623 |
| 42 | 21 | clean 1 px shifts | 98.06% | 7 | 0.0687 |
| 123 | 123 | clean 1 px shifts | 97.78% | 8 | 0.0767 |

Observations:

- **Seed sensitivity is real.** With only 360 test digits, one held-out digit is worth
  0.28 percentage points, so shuffle seed noise moves accuracy by 1–2 points.
- **Seed selection is a caveat.** The `(init=42, shuffle=0)` pair was picked because it
  produced 8 errors at 97.78% and an initial loss of 2.2875 (close to ln 10 ≈ 2.3026). That
  is a light use of the test set during model selection; treat 97.78% as a development
  estimate, not an unbiased benchmark.
- **Integer shifts beat cubic interpolation.** Shifting 8 × 8 images with `order=1` (no
  prefilter) behaves like clean one-pixel translations and was more consistent across seed
  checks than default cubic interpolation, which blurred the already tiny inputs.
- **Training is quick.** A full run on the development machine takes roughly 1.3–2 seconds
  for 4,050 Adam steps. The exact time is recorded in `model.json` (`meta.train_seconds`)
  and is the only non-deterministic field in a fresh rebuild.

## Architecture

A fully connected multilayer perceptron: **64 → 32 ReLU → 16 ReLU → 10 softmax**.
Everything is float64 in both NumPy and JavaScript.

| Layer | Computation | Output shape | Parameters | Activation |
| --- | --- | --- | --- | --- |
| Input | 8 × 8 pixels flattened, scaled 0–16 → 0–1 | 64 | 0 | — |
| Hidden 1 | `Z1 = X·W1 + b1` | 32 | `64×32 + 32 = 2,080` | ReLU |
| Hidden 2 | `Z2 = A1·W2 + b2` | 16 | `32×16 + 16 = 528` | ReLU |
| Output | `Z3 = A2·W3 + b3` → softmax | 10 | `16×10 + 10 = 170` | Softmax, max-logit subtraction |
| **Total** | | | **2,778** | |

- Weights use He normal initialization (`σ = sqrt(2 / fan_in)`), biases start at zero.
- Softmax subtracts the row maximum before `exp`, so logits of any size stay finite and
  every probability row sums to 1.
- Backpropagation is written by hand: `dZ3 = (P − Y) / B`, `dW = Aᵀ·dZ`, `dA = dZ·Wᵀ`, and
  ReLU gradients use the pre-activation mask `Z > 0`.
- Adam keeps bias-corrected first and second moments (`m̂ = m / (1 − β1ᵗ)`,
  `v̂ = v / (1 − β2ᵗ)`).
- Exported weights and biases are rounded to 7 decimals. All reported test metrics, the
  Python probabilities and the JavaScript engine use those exact rounded values.

## Evaluation

| Check | Result |
| --- | --- |
| Held-out test accuracy | **97.78%** (352 / 360), 8 misclassified |
| Held-out test cross-entropy | 0.0733 |
| Augmented training accuracy | 99.03% (7,185 samples), loss 0.0368 |
| Initial loss, original training set | 2.2875 vs ln 10 = 2.3026 |
| Initial loss, augmented training set (epoch 0) | 2.3295 |
| Gradient check, all 2,778 params, 16 samples | max abs error 4.37 × 10⁻¹¹ |
| Tiny overfit, 32 samples, 600 full-batch Adam steps | loss 0.000554, 100% accuracy |
| JS vs NumPy probabilities, all 360 test vectors | max abs diff 5.00 × 10⁻¹³; 0 argmax mismatches |
| Browser frame rate with particles active | ~60 fps (61 rAF frames in 1.0 s, headless Chromium) |
| Lighthouse 13.8.0 accessibility (mobile preset, local HTTP) | **100 / 100** |
| axe-core 4.10 (WCAG 2.0/2.1 A/AA + best-practice tags) | 0 violations at 1440 px and 360 px |

### Misclassified held-out digits

| Test index | True label | Predicted |
| --- | --- | --- |
| 36 | 6 | 4 |
| 93 | 9 | 7 |
| 128 | 3 | 2 |
| 140 | 0 | 6 |
| 161 | 8 | 1 |
| 178 | 8 | 3 |
| 228 | 1 | 5 |
| 319 | 8 | 6 |

`model.json` also stores every epoch's train loss, train accuracy, test loss, test accuracy
and full 16 × 10 output-weight matrix, the 360 test images and labels, Python probabilities
for every test digit, and the misclassified index list. `pred.json` (ignored by git) is
written by `node test.cjs` with the JavaScript probabilities and parity summary.

## How the page works

| Region | Implementation |
| --- | --- |
| Input | Pointer Events on a DPR-scaled canvas; strokes live in a 320 × 320 logical space. The pad renders an 8 × 8 preview and shows loaded samples as pixel tiles. |
| Preprocessing | Rasterize strokes at 64 × 64 → crop to ink bounding box → scale the longest side to 6 pixels with exact area averaging → centre the patch by centre of mass (sub-pixel bilinear deposit into 8 × 8) → normalize peak to 1. |
| Inference | `forward(x64)` returns pre-activations, ReLU activations, softmax probabilities, active unit counts (`activation > 0.01`) and the predicted digit. |
| Prediction | Big amber readout, two-decimal confidence, ten animated probability bars, `<0.1%` formatting for tiny values, and a polite `aria-live` announcement on stroke/load events. |
| Network diagram | `<canvas>` with devicePixelRatio scaling. Static guides, layer labels and background edges are cached in an offscreen canvas. Live edges are the top 28 / 24 / 18 by `|w × activation|` per layer, drawn as cubic Béziers (amber positive, blue negative). Particles follow the strongest signals with speed and brightness scaled by edge strength. |
| Analytics | Epoch slider 0–45; 16 × 10 diverging blue ↔ amber output-weight heatmap (fixed colour scale across all epochs); selected-weight sparkline with current value and Δ from the previous epoch; loss sparkline with a moving marker and accuracy badge. |
| My Tests | Finished drawings are archived on Clear (maximum 6, newest first), with an image thumbnail, predicted digit and confidence. Clicking a card reloads it. Memory only — no `localStorage`. |
| Demo & shortcuts | Smooth Catmull-Rom redrawing of four pre-recorded digits. `C` clear/save, `F` full screen, `N` next sample, `M` mistake, `Space` play/pause replay, `←`/`→` scrub, `Z`/`Ctrl+Z` undo, `Esc` closes help/stops demo, `?` toggles the shortcut tooltip. |

Accessibility and performance details:

- Design tokens: `#050505` background, `#1c1c1c` hairlines, `#f2efe8` primary text,
  `#8a8a85` muted text, `#ff9a4d` amber (positive/active), `#4fc3f7` blue (negative).
- Labels are uppercase IBM Plex Mono at 11 px with 0.12em tracking; headings use Space
  Grotesk, with Instrument Serif italic for “digits”. Fonts are embedded base64 WOFF2
  subsets, so the file makes no network requests.
- Positive/negative meaning is never carried by colour alone: the network and heatmap have
  `+`/`−` legends with words, weight readouts include signs, and the sparkline value is
  printed with its sign.
- Visible amber focus rings, semantic landmarks/headings, labelled sliders, `aria-pressed`
  toggles, roving-tabindex arrow navigation inside the heatmap, a skip link and an
  `aria-live` prediction region.
- `prefers-reduced-motion` removes CSS transitions/animations and turns particles off.
- The animation loop is shared by particles, replay and demo; `visibilitychange` cancels
  the pending animation frame while the tab is hidden and resumes cleanly when it returns.
- Layout: three columns at ≥1100 px; stacked below that, with the input canvas first. Below
  720 px the network canvas keeps a 680 px minimum width inside a horizontally scrollable
  region with a “scroll →” hint. Checked at 360, 390, 720, 768, 1024, 1100, 1280, 1440,
  1920, 2560 and 3840 px with no horizontal page overflow.

## Reproduction

Requires Python 3.11+ and Node 18+ (developed on Python 3.11.2 and Node 24.16.0).

```bash
git clone https://github.com/visshalb2007/nn_handwriting.git
cd nn_handwriting

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
python train.py          # trains, writes model.json, builds Digits.html
```

Open `Digits.html` in a browser. A fresh clone → `python train.py` → `node test.cjs` → open
`Digits.html` is the intended release flow.

Pinned runtime dependencies (`requirements.txt`): `numpy==2.3.5`, `scipy==1.17.1`,
`scikit-learn==1.9.0`. Development tests add `pytest==9.1.1` (`requirements-dev.txt`).
`train.py` is deterministic given those versions: weights, probabilities, test predictions
and the built HTML are identical; only `meta.train_seconds` changes.

Useful commands:

```bash
python train.py --check       # gradient check + tiny overfit check
python train.py --report      # data balance, forward-pass and gradient reports
python train.py --build-only  # rebuild Digits.html from the existing model.json

pip install -r requirements-dev.txt
python -m pytest -q           # Python suite: 13 tests
node test.cjs                 # Node suite: 7 tests, writes pred.json
```

### Automated tests

`python -m pytest -q` covers:

- stratified split sizes, class balance, 0–1 scaling and determinism;
- one-hot encoding, He initialization shapes/statistics, forward-pass shapes, ReLU
  non-negativity, stable softmax with extreme logits, initial loss near ln 10;
- manual backprop shapes, finite-difference gradient check for all 2,778 parameters,
  bias-corrected Adam first step, and the 32-sample overfit check;
- augmentation count (7,185), label blocks, zero borders and determinism;
- exported `model.json` contract: 46 history entries, 7-decimal rounding, stored test
  probabilities matching recomputation, 352/360 accuracy and the eight misclassifications;
- the build pipeline: injected model, embedded fonts, no placeholders and no external URLs.

`node test.cjs` loads `Digits.html` into a `vm` context with a **mock DOM and mock canvas
2D context** (including a small software rasterizer for stroke ink). It checks:

- JavaScript probabilities match the stored Python probabilities for all 360 test digits
  within `1e-6` (observed max diff `5.00e-13`), writes `pred.json`, and checks accuracy,
  argmax agreement and the misclassified list;
- replay weights, loss, accuracies, heatmap colours and sparkline readouts stay in sync
  while scrubbing and auto-playing;
- pointer drawing, undo, `Ctrl+Z`, clear-to-archive, the six-entry My Tests limit, reload,
  no duplicate on clearing a reloaded card, and no `localStorage`;
- keyboard shortcuts `C`, `F`, `N`, `M`, `Space`, `←`, `→`, `?`, `Esc` and `Ctrl+Z`;
- preprocessing of synthetic masks and known strokes: 6-pixel longest side, area-average
  downsampling, centre-of-mass centring, orientation preservation and 0–1 normalisation;
- demo stroke paths classify as `0, 3, 7, 4` and the demo state machine draws, holds, cycles
  and never archives demo drawings.

> **Scope of the automated tests:** both suites are headless and deterministic. `test.cjs`
> uses a mock DOM/canvas; **they do not test browser rendering**, including real Canvas2D
> anti-aliasing, pointer capture, font loading, CSS layout, Fullscreen behavior or animation
> smoothness. Those were checked manually in Chromium via Playwright at the viewport sizes
> listed above; rerun that visual check after changing CSS or canvas code.

## Limitations

- **Random stratified split, not writer-independent.** The 80/20 split is random over all
  digits, so the same writers can appear in train and test. UCI's 43 writers are not
  separated; accuracy on unseen writers will likely be lower than 97.78%.
- **Mouse/pen/finger strokes differ from the dataset.** UCI digits are normalized 8 × 8
  rasters from NIST forms. A finger-drawn stroke has different thickness, aspect ratio,
  slant and stroke order; preprocessing rescales and recentres it, but it is still
  out-of-distribution. Expect lower confidence, and occasional errors, on unusual
  handwriting.
- **Seed selection.** Initialization/shuffle seeds were compared on the 360-digit test
  split during development. The reported 97.78% is therefore a development estimate.
- **Tiny model and tiny inputs.** 2,778 parameters, an MLP with no translation invariance,
  and 8 × 8 inputs lose fine detail. Augmentation is limited to four one-pixel shifts;
  there are no rotations, elastic distortions, or noise.
- **The remaining error is not uniform.** Eight held-out digits are misclassified,
  concentrated in the true labels `0`, `1`, `3`, `6`, `8` and `9` (three of them are `8`s
  called `1`, `3` or `6`), the shapes most easily confused at 8 × 8.
- **My Tests is memory-only.** Saved drawings disappear on refresh by design; there is no
  backend or persistent storage.
- **No cross-browser rendering suite.** Automated browser checks were run in Chromium.
  Firefox and Safari rely on standard Pointer Events, Canvas2D and Fullscreen APIs.
- **Very large displays.** The shell is capped at 1720 CSS pixels and centred, so 4K screens
  show wide side margins; there is no overflow or layout break.

## Data credits

- **Dataset:** UCI Machine Learning Repository, *Optical Recognition of Handwritten Digits*
  (E. Alpaydin and C. Kaynak, 1998), DOI
  [10.24432/C53G6X](https://doi.org/10.24432/C53G6X), licensed **CC BY 4.0**. It is loaded
  through `sklearn.datasets.load_digits` (1,797 samples, 8 × 8 pixels, 17 grey levels,
  10 classes). The dataset is bundled into `model.json`/`Digits.html` only as the 360
  held-out test digits used by the viewer.
- **Fonts:** Space Grotesk (Florian Karsten), Instrument Serif (Instrument) and IBM Plex
  Mono (IBM), all under the SIL Open Font License 1.1. Latin WOFF2 subsets are embedded as
  base64 data URIs in `vendor/fonts.css` and inlined into `Digits.html`.
- **Implementation:** NumPy forward pass, manual backpropagation, Adam, training loop,
  export, viewer, tests and docs were written for this project. No neural-network or
  charting library is used in the page.

## Repository layout

```text
.
├── Digits.html            # generated single-file demo (committed, offline)
├── viewer.html            # viewer template with /*__MODEL__*/ and /*__FONTS__*/ placeholders
├── train.py               # data, model, training, export, build pipeline
├── model.json             # exported weights, history, test set, Python probabilities
├── test.cjs               # Node tests with mock DOM + mock canvas
├── test_train.py          # pytest: gradient check, shapes, augmentation, export
├── requirements.txt       # pinned runtime dependencies
├── requirements-dev.txt   # runtime + pinned pytest
├── vendor/fonts.css       # embedded base64 WOFF2 font faces
├── docs/
│   ├── demo.gif
│   └── screenshots/       # desktop, mobile, mistake views
├── RELEASE_NOTES.md
└── README.md
```

## Release

[**v1.0.0**](https://github.com/visshalb2007/nn_handwriting/releases/tag/v1.0.0) is tagged on
`main`; the release has `Digits.html` attached as a downloadable asset. Checksums,
verification output and known limitations are in [RELEASE_NOTES.md](RELEASE_NOTES.md).

```text
Release:  https://github.com/visshalb2007/nn_handwriting/releases/tag/v1.0.0
Download: https://github.com/visshalb2007/nn_handwriting/releases/latest/download/Digits.html
```
