# Handwritten Character Playground

An interactive, research-style neural-network playground for **handwritten digits (0–9)** and
**handwritten alphabet letters (A–Z / a–z)**. Four real models are trained, evaluated and
served with a shared float64 inference and visualization engine:

| Mode | Task | Input | Architecture | Parameters | Test set | Test accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| **Digits** | 0–9 | 12 × 12 (8 × 8 UCI digits, bicubic ×1.5) | 144 → 32 → 16 → 10 | 5,338 | 360 | **98.33%** (354 / 360) |
| **Uppercase** | A–Z | 20 × 20 (EMNIST ByClass uppercase) | 400 → 96 → 48 → 26 | 44,426 | 31,346 | **95.54%** (29,949 / 31,346) |
| **Lowercase** | a–z | 20 × 20 (EMNIST ByClass lowercase) | 400 → 96 → 48 → 26 | 44,426 | 27,059 | **92.12%** (24,928 / 27,059) |
| **Mixed case** | A–Z + a–z | 20 × 20 (EMNIST ByClass letters) | 400 → 128 → 64 → 52 | 62,964 | 58,405 | **81.86%** (47,810 / 58,405) |

The digit model is the preserved v1.1.0 NumPy model (same final weights, digest checked in
tests). The alphabet models are newly trained on EMNIST ByClass; every number on this page
comes from an actual exported model pack and its full held-out test evaluation.

![Animated demo: switching from digits to alphabets and playing the pre-recorded demo](docs/demo.gif)

| Digits workspace | Alphabet workspace |
| --- | --- |
| ![Digits workspace](docs/screenshots/desktop.png) | ![Uppercase alphabet workspace](docs/screenshots/alphabets.png) |

More: [evaluation & mistake explorer](docs/screenshots/evaluation.png) ·
[mixed-case workspace](docs/screenshots/mixed.png) ·
[mobile top](docs/screenshots/mobile.png).

## Run it locally

The playground is a static site that **lazy-loads model packs with `fetch()`**, so serve the
folder over HTTP (Python's built-in server is enough; nothing is sent to the internet):

```bash
git clone https://github.com/visshalb2007/handwriting-playground.git
cd handwriting-playground
python -m http.server 8000
# open http://127.0.0.1:8000/  (or /index.html)
```

No build step is needed to view the app. `Digits.html` is kept only as a redirect for the old
URL. Opening `index.html` directly from `file://` cannot fetch the model registry; the page
shows an explicit “serve over HTTP” message in that case. The earlier single-file 8×8 / 12×12
digit-only demo is still available at the [v1.1.0 release](https://github.com/visshalb2007/handwriting-playground/releases/tag/v1.1.0).

**Latest release:** [v2.0.0](https://github.com/visshalb2007/handwriting-playground/releases/tag/v2.0.0)
attaches `character-playground-2.0.0.zip`, a ready-to-serve copy of the site and source.
Release notes and model-pack checksums are in [RELEASE_NOTES.md](RELEASE_NOTES.md).

## What you can do

- **Switch modes in the header.** The segmented control toggles **Digits 0–9** and
  **Alphabets A–Z**; the secondary case selector switches **Uppercase A–Z**, **Lowercase a–z**
  and **Mixed case A–Z + a–z**. The page title, italic-serif accent, architecture line,
  subtitle, drawing prompt, class count, network, heatmap, replay, evaluation and footer all
  change dynamically — no page reload.
- **Explicit drawing reuse.** Switching modes clears stale predictions/activations and loads a
  fresh held-out sample for the new model, while offering **Reuse drawing** to run your
  previous strokes through the newly selected model. The button disappears once you draw or
  reuse.
- **Draw** with mouse, pen or finger. Live inference updates during strokes and commits on
  pointer-up. Undo, `Ctrl+Z`, Clear (`C`) and auto-centring work for every mode.
- **Play demo** animates pre-recorded, smoothed stroke paths tuned for the active mode:
  `0, 3, 7, 4, 6` (digits), `A, E, T, X` (uppercase), `a, c, e, t` (lowercase), `A, E, a, n`
  (mixed case). Demo drawings are never saved to My Tests.
- **Digit drawing scale matches training:** the digits pack normalises drawn strokes to a
  **12-cell** target extent so they fill the same 12×12 field as the bicubic-upsampled 8×8
  training digits (letter packs keep their 16-cell extent inside the 20×20 grid).
- **Prediction panel:** predicted character, confidence, **top-2 gap**, an **Ambiguous** badge
  when softmax confidence < 60% or the top-2 margin < 15 points, the **top five predictions**
  by default, and **View all classes** for the complete 10 / 26 / 52-class distribution.
  Dataset samples show `true: X`, a correct/incorrect note and a `called Y` tag when wrong.
- **Forward pass:** Focused view (all hidden units + the 8 most probable outputs, or all 10
  digits) and Full network view (all neurons, zoom/pan with wheel, buttons, Fit and drag).
  Edges are cubic Béziers coloured amber (positive) / blue (negative), opacity and width by
  `|w × activation|`, with particles on the strongest signals. Hover any neuron for a live
  inspector showing its **activation, pre-activation, bias, top incoming weighted signals and
  top outgoing connections**.
- **Training replay:** epoch slider, Play/Pause, 0.5× / 1× / 2× speed, scrub with `←`/`→`, and
  genuine live inference with the **selected epoch's checkpoint** — prediction, activations,
  network, heatmap, trajectory and bias all follow the chosen epoch. The final epoch uses the
  top-level 7-decimal weights.
- **Weights & analysis:** canvas heatmap for **W3 / W2 / W1** with independent dimensions,
  scrolling, cell-size zoom, exact-weight hover tooltips, mouse and arrow-key selection;
  selected-weight trajectory, Δ from previous epoch and target-neuron bias; bias trajectory,
  current-input activation-distribution chart, training + validation/test loss curves and
  accuracy curves.
- **Evaluation & sample explorer:** full-split metrics, interactive confusion matrix (hover
  counts/rates, click a cell to filter examples), per-class precision/recall/F1/accuracy,
  frequently confused pairs, low-confidence and high-confidence-error diagnostics, filter
  chips (all / correct / misclassified / low confidence / high-conf errors), class chips,
  paged sample cards and Random. Clicking a card loads it into the pad and network.
- **Header sample controls:** **Next sample** (`N`) follows the active explorer filter;
  **View a mistake** (`M`) cycles the active model's embedded misclassified samples;
  **Random** picks from the current filter.
- **My Tests:** latest six user drawings per mode, saved in memory when you press Clear, with
  thumbnail, predicted character, confidence and ID. Click to reload; no `localStorage`.
- **Shortcuts:** `C` clear/save, `F` full screen, `N` next sample, `M` mistake, `Space`
  play/pause replay, `←`/`→` scrub epochs, `Z`/`Ctrl+Z` undo, `Esc` close help/stop demo, `?`
  help tooltip. Full-screen uses the Fullscreen API.

## Real models & datasets

### Dataset preparation (`emnist_data.py`)

| Dataset | Official split | Samples |
| --- | --- | --- |
| UCI Optical Recognition of Handwritten Digits (via `sklearn.datasets.load_digits`) | source 8×8, total 1,797 | 1,437 train / 360 test (stratified 80/20, seed 42) |
| EMNIST ByClass (NIST official `gzip.zip`) | official train / test | 697,932 / 116,323 (62 classes: 0–9, A–Z, a–z) |
| EMNIST Letters | official train / test | 124,800 / 20,800 (26 merged-case classes) |

`emnist_data.py` downloads the official archive from
`https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip` (~562 MB), extracts the ByClass and
Letters files, **transposes every 28×28 bitmap** to upright orientation (the IDX files are
stored column-major), and caches **20×20** area-interpolated uint8 arrays plus labels under
`data/emnist/cache` (gitignored). The mapping files shipped in the archive are parsed and
asserted: ByClass `10–35 → A–Z`, `36–61 → a–z`; Letters `1–26 → A–Z`.

| Task | ByClass subset | Train pool | Train / Val (stratified 90/10 over train pool) | Official test |
| --- | --- | --- | --- | --- |
| Uppercase | 10–35 → 0–25 | 188,958 | 170,063 / 18,895 | 31,346 |
| Lowercase | 36–61 → 0–25 | 163,939 | 147,547 / 16,392 | 27,059 |
| Mixed | 10–61 → 0–51 (A–Z, a–z) | 352,897 | 317,610 / 35,287 | 58,405 |

**Why not train Uppercase/Lowercase on EMNIST Letters?** EMNIST Letters deliberately merges
uppercase and lowercase forms into 26 classes. Since this playground exposes separate
case-specific models, all three alphabet models use **case-pure EMNIST ByClass subsets**.
EMNIST Letters is still used as a real **case-insensitive** benchmark: for the mixed-case
model we merge the A–Z and a–z probabilities and evaluate on the 20,800-image EMNIST Letters
test split — **91.16%** case-insensitive accuracy. (It is not a fair benchmark for the
single-case models because Letters contains both cases.)

### Models & training

| | Digits | Uppercase | Lowercase | Mixed |
| --- | --- | --- | --- | --- |
| Architecture | 144 → 32 → 16 → 10 | 400 → 96 → 48 → 26 | 400 → 96 → 48 → 26 | 400 → 128 → 64 → 52 |
| Hidden activation / output | ReLU / Softmax | ReLU / Softmax | ReLU / Softmax | ReLU / Softmax |
| Parameters | 5,338 | 44,426 | 44,426 | 62,964 |
| Framework | NumPy float64 | PyTorch (GPU-trained, exported float64) | same | same |
| Optimizer | Adam, lr 0.003 | AdamW, lr 0.001, weight decay 1e-4, cosine decay | same | same |
| Batch size | 80 × 90 mini-batches | 512 | 512 | 512 |
| Epochs (planned / recorded) | 45 / 45 | 28 / 28 | 28 / 21 | 32 / 16 |
| Early stopping | n/a (fixed schedule) | ran all 28; best 28 (last) | stopped at 26; restored best 21 | stopped at 22; restored best 16 |
| Augmentation | 4 shifted copies (7,185 samples) | random affine: rotation ±8°, translation ±1.4 px, scale ±7% | same | same |
| Class weighting | none | inverse-frequency power 0.3 | power 0.4 | power 0.6 |
| Seed | init 0 / shuffle 0 / split 42 | 42 | 42 | 42 |
| Final train loss / acc | 0.0216 / 99.36% | 0.2266 / 94.20% | 0.3783 / 90.32% | 0.6740 / 79.67% |
| Validation loss / acc (at restored best) | — (fixed model uses test curve) | 0.1648 / 95.47% | 0.2796 / 91.92% | 0.5242 / 82.39% |
| **Official test loss** | **0.0915** | **0.1622** | **0.2777** | **0.5334** |
| **Official test accuracy** | **98.33%** | **95.54%** | **92.12%** | **81.86%** |
| Macro precision / recall / F1 | 98.42 / 98.32 / **98.33%** | 94.46 / 94.25 / **94.34%** | 88.17 / 88.24 / **88.17%** | 72.53 / 71.65 / **70.95%** |
| Weighted F1 | 98.34% | 95.54% | 92.08% | 80.77% |
| Top-2 accuracy | 99.44% | 98.64% | 97.29% | 95.65% |
| Errors | 6 | 1,397 | 2,131 | 10,595 |

Per-epoch checkpoints are stored for **every recorded epoch**. Epoch 0 is the initialization
itself (real metrics and weights), and the history is truncated at the best validation epoch
so the exported final weights equal the last recorded epoch. During replay, choosing an
earlier epoch decodes that epoch's real quantized parameters and runs the network with them.
Each pack stores `probe_probs` computed in Python from every checkpoint for one embedded
sample; Node tests assert JS replay at every epoch matches those probabilities
(max difference ≈ 5 × 10⁻⁹).

`train.py` still exports the v1.1.0 digit weights exactly (SHA-256 of the final
weights/biases JSON `3127a066…b7de8a9` asserted in `test_train.py`); the pack adds epoch
checkpoints, full evaluation diagnostics and the explorer subset.

### Misclassifications, confusions and weak classes

- **Digits** (6 errors, full confusion table in the pack): pairs `8→1` (2), `1→9`, `3→9`,
  `6→0`, `8→9`; weakest F1 is `8` (95.5%).
- **Uppercase:** D (F1 0.887), V (0.903), G (0.912), Q (0.917), J (0.920); most confused
  `D→O` (66), `O→D` (62), `V→U` (48), `U→V` (35), `F→P` (34), `W→N` (30).
- **Lowercase:** i (F1 0.597), g (0.676), q (0.705), j (0.795), y (0.858); most confused
  `i→l` (160), `g→q` (119), `l→i` (103), `q→g` (82), `e→c` (60).
- **Mixed case (52 classes):** accuracy is 81.86% but macro F1 is 70.95% because several
  glyphs collapse across cases into the visually identical form: `I→l` 796, `l→I` 440,
  `m→M` 433, `o→O` 412, `c→C` 393, `s→S` 351, `u→U` 323, `F→f` 266. In a single-glyph image,
  `C/c`, `O/o`, `S/s`, `U/u`, `V/v`, `X/x`, `P/p`, `W/w`, `Z/z` have no reliable visual cue —
  the app says so explicitly and does not claim those cases are distinguishable without
  context. The confidence/uncertainty indicator is a softmax score, **not** proof of
  correctness.
- **Confusion and confidence diagnostics:** in the explorer, a sample is tagged
  `is_low_confidence` when softmax confidence < 60% **or** the top-2 gap < 15 points. In the
  aggregate full-split `evaluation`, the low-confidence rule is confidence < 60%: **digits**
  has 4 low-confidence predictions with 1 error (and 2 high-confidence errors at ≥ 90%);
  **uppercase** 1,145 low-confidence predictions with 558 errors (211 high-confidence errors);
  **lowercase** 1,930 / 991 (267); **mixed** 12,209 / 5,548 (478). Full confidence bins, rates
  and accuracies are stored in each pack's `evaluation`.

## Architecture of the code

```text
index.html                 static playground shell (links fonts + CSS, loads app/main.js)
Digits.html                redirect to ./index.html#digits for the old bookmark
app/
  main.js                  orchestration: mode/case switching, lazy loading, input state,
                           inference with selected epoch, prediction, My Tests, demo glue,
                           fullscreen, shortcuts, reduced-motion, visibility/RAF loop
  registry.js              ModelStore (fetch/cache registry + packs) and checkpoint/session API
  nn.js                    framework-free float64 MLP forward, int16/base64 checkpoint decode,
                           top incoming/outgoing weighted signals, weight/bias accessors
  preprocess.js            bbox crop, area-average downsample, COM-centred deposit, peak
                           normalisation, Canvas2D stroke/pixel/thumbnail rendering
  drawing-pad.js           reusable pointer drawing pad, live throttled ink callbacks, undo
  network-view.js          dynamic layer layout, focused/full modes, cubic Bezier edges,
                           particles, zoom/pan, hover inspector with activation/bias/signals
  replay.js                epoch slider, play/pause, speed, stats, checkpoint broadcast
  weights.js               adaptive canvas heatmap (W1/W2/W3), tooltips, selection, weight &
                           bias trajectories, loss sparkline, loss/accuracy curves, activation
                           distribution
  evaluation.js            full-split metrics, confusion matrix, per-class metrics, pairs,
                           diagnostics, filters, paged sample explorer
  demo.js / demo-tracks.js demo state machine and smoothed pre-recorded paths per mode
  ui.js                    formatting and DOM helpers
  styles.css               original design tokens/layout (copied from the digit viewer)
  extended.css             mode rail, new panels, responsive/a11y additions
assets/models/
  registry.json            app registry: modes, file names, metadata summaries
  digits.json              1.23 MB — weights, 46 epochs, checkpoints, evaluation, 360 samples
  upper.json               4.84 MB — weights, 29 epochs, checkpoints, evaluation, 1,039 samples
  lower.json               4.03 MB — weights, 22 epochs, checkpoints, evaluation, 1,040 samples
  mixed.json               5.20 MB — weights, 17 epochs, checkpoints, evaluation, 1,557 samples
configs/models.json        model/training configuration for all four modes
emnist_data.py             dataset download / extraction / transpose / 20x20 cache / mapping checks
model_utils.py             metrics, checkpoint codec, explorer sampling, probes, registry writer
train.py                   digits NumPy pipeline + unified digits pack export
train_alphabets.py         EMNIST uppercase / lowercase / mixed PyTorch training + export
package.json               ESM marker + npm test script
requirements.txt           pinned runtime (numpy, scipy, scikit-learn)
requirements-dev.txt       runtime + pytest (core tests)
requirements-train.txt     runtime + torch/requests for retraining alphabet models
requirements-browser.txt   runtime + pytest + playwright for browser tests
test.cjs                   Node core tests (6 tests)
test_train.py              Python core/training/pack tests (21 tests)
test_browser.py            Playwright Chromium UI tests (16 tests, incl. 6 responsive sizes)
docs/                      demo.gif + screenshots
RELEASE_NOTES.md           v2.0.0 notes, checksums, limitations
```

The prediction rows, top-2 margin and uncertainty badge are intentionally kept compact inside
`main.js`; the other responsibilities above are separate modules.

### Lazy loading & caching

`ModelStore` fetches `assets/models/registry.json`, then only the active pack (digits at
startup). Switching to a new mode fetches that pack once and keeps the decoded session,
checkpoint cache and sample-feature cache in memory. Returning to a loaded mode does not
re-fetch or re-decode. The browser test asserts each pack is requested exactly once. Only one
shared `requestAnimationFrame` loop exists (particles, replay, demo); switching modes does not
attach duplicate listeners.

### Embedding for the sample explorer

Full official test splits contain up to 58,405 images, so the packs embed a deterministic
held-out subset for interactive browsing while **every aggregate metric is computed on the
full split**:

- digits: all 360 test digits;
- upper/lower: 22 correct + 18 error targets per true class (1,039 / 1,040 embedded);
- mixed: 16 correct + 14 error targets per class (1,557 embedded).

Error picks include high-confidence errors, low-confidence errors and one error per predicted
class, so class chips, confusion cells and filters have real examples. The explorer UI states
the embedded count versus the full split. Each sample stores its 20×20 uint8 image (base64) or
12×12 float features, final-model probabilities and tags.

## Retraining locally

Tested with Python 3.11.2, Node 24.16.0, NumPy 2.3.5, SciPy 1.17.1, scikit-learn 1.9.0,
PyTorch 2.13.0 (CUDA GPU used here; CPU works too, just slower).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 1) Digits (NumPy, preserved v1.1.0 configuration, ~2 s)
python train.py                         # writes assets/models/digits.json + registry.json
python train.py --check                 # gradient check (5,338 params) + 32-sample overfit
python train.py --registry              # rebuild registry.json from existing packs

# 2) Alphabet models (PyTorch)
pip install -r requirements-train.txt
python emnist_data.py                   # verify cache; downloads ~562 MB official EMNIST zip on first run
python train_alphabets.py               # upper + lower + mixed (about 2 min on the dev GPU)
python train_alphabets.py --tasks mixed # or one task
```

Retraining changes `train_seconds` and may change weights/metrics; pinned-version outputs in
this repository are deterministic for the digits pipeline and seeded for the PyTorch runs
(minor GPU nondeterminism is possible across hardware).

### Tests

```bash
# core (no browser needed)
pip install -r requirements-dev.txt
node test.cjs                 # 6 passed; writes pred.json
pytest -q test_train.py       # 21 passed with PyTorch + EMNIST cache

# browser (real rendering / pointer / UI)
pip install -r requirements-browser.txt
playwright install chromium
pytest -q test_browser.py     # 16 passed
# or everything:
pytest -q                     # 37 passed with Chromium + PyTorch + EMNIST cache
```

- **`node test.cjs`** checks registry/config/pack consistency; JS vs Python reference
  probabilities for all **3,996 embedded held-out samples** across the 4 modes (max |Δp|:
  5.0 × 10⁻⁹ digits, 5.0 × 10⁻⁷ alphabet models — reference probs are rounded to 6 decimals);
  argmax agreement; probability sums; that every epoch's checkpoint reproduces Python probe
  probabilities; checkpoint byte lengths/decoder; preprocessing on 12×12 and 20×20 synthetic
  masks; evaluation/confusion/per-class/explorer metadata. It uses the framework-free ES
  modules and does **not** need a DOM.
- **`test_train.py`** checks the digit split/upsampling/forward/stable softmax/Adam/gradient
  check/tiny-overfit/augmentation, EMNIST mapping constants and cache counts/ranges, stratified
  validation split, MLP + augmentation helpers, all pack shapes/rounded 7-decimal parameters,
  checkpoint encodings, probe replay for every epoch, per-class metric invariants, confusion
  pairs, explorer IDs/tags, mixed-case EMNIST Letters score, the preserved digits weight hash,
  and pinned requirements. Three checks skip cleanly on a bare `requirements-dev.txt` install:
  one reads the optional EMNIST cache and two import `train_alphabets` (which needs PyTorch).
- **`test_browser.py`** launches headless Chromium against a local HTTP server and checks real
  rendering and interaction: dynamic identity, mode/case switching, lazy loading/caching,
  pointer drawing/undo/clear/My Tests/reuse, live replay using checkpoints, focused/full
  network + zoom/pan + hover inspector, heatmap layers/tooltips/selection/trajectory/analysis,
  top-5/all-classes/uncertainty/sample status, evaluation chips/pairs/confusion/filters/Next/
  Random/Mistake, shortcuts/fullscreen/help/demo + demo-track classification, reduced motion,
  and zero horizontal overflow at 360, 390, 768, 1440, 1920 and 3840 px. It skips cleanly if
  Playwright/Chromium is unavailable.

**Scope caveat:** `test.cjs` and `test_train.py` do not simulate browser rendering;
`test_browser.py` is the rendering/UI suite and is Chromium-only (Firefox/Safari rely on
standard APIs). Manual checks also confirmed axe-core 0 violations on digits/mixed desktop and
mobile, Lighthouse 13.8.0 mobile accessibility **100 / 100**, and ~60 fps (59.7 fps over
1.5 s) for both digits and mixed with particles active.

## Limitations and honest notes

- **Case-ambiguous glyphs.** The mixed 52-class model is real and evaluated on 58,405
  held-out images, but accuracy is 81.86% and macro F1 70.95%. Lowercase `c/m/o/s` are often
  classified as uppercase `C/M/O/S`; `I`/`l` are confused in both directions. Distinct case
  cannot be recovered from an identical bitmap — treat mixed-case mode as a probabilistic
  model with visible uncertainty, not a reliable case oracle.
- **Character-level performance is uneven.** Lowercase `i` (F1 0.597), `g`/`q` (~0.68–0.71)
  and uppercase `D`/`V` (~0.89–0.90) are weak spots visible in the per-class panel. Macro
  metrics are shown alongside accuracy for this reason.
- **Model family.** All models are 2-hidden-layer MLPs, not CNNs; they have no built-in
  translation invariance. Augmentation (shifts / affine) and input normalisation help, but
  unusual sizes, slants, stroke thicknesses, or multi-stroke handwriting differ from the
  datasets. User drawings are out-of-distribution and may be confidently wrong; the top-2
  gap/Ambiguous badge is a signal, not a guarantee.
- **Digits exception.** The digit model is the preserved v1.1.0 12×12 model (8×8 UCI digits
  bicubically upsampled ×1.5) with its original train/test schedule and no separate
  validation split, so its replay curve/stat is labelled **Test**; alphabet models use a
  stratified 10% validation split and label their curves **Val**. Digits accuracy is still
  the measured 354/360 on the official held-out test split.
- **EMNIST Letters is merged-case.** Uppercase/lowercase models use ByClass case-pure subsets.
  The 91.16% merged-case Letters number applies only to the mixed model's merged probabilities
  and is not directly comparable to the 52-class accuracy.
- **Development selection.** The EMNIST models were trained and lightly tuned (architecture
  and hyperparameters in `configs/models.json`) in this session on the official splits. The
  reported test numbers are real evaluations of the shipped weights, but no independent
  third-party validation set was used; treat them as development estimates.
- **Explorer subset.** Interactive sample cards are a deterministic subset; aggregate metrics
  and confusion counts are from the full official test split, so a clicked pair may have zero
  embedded cards even though the matrix reports errors.
- **Static site, not single-file.** Lazy loading model packs replaces the old one-file
  `Digits.html`; a local HTTP server is required. `Digits.html` redirects to `index.html`.
- **4K layout.** The shell is capped at 1720 CSS pixels and centred, so ultra-wide/4K screens
  show wide side margins but no overflow or broken layout.

## Data credits & references

- **EMNIST:** G. Cohen, S. Afshar, J. Tapson, A. van Schaik, *EMNIST: an extension of MNIST
  to handwritten letters*, arXiv:1702.05373 (2017); data derived from NIST Special Database 19.
  Official archive: `https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip` (ByClass and
  Letters mapping/IDX files parsed by `emnist_data.py`).
- **UCI Optical Recognition of Handwritten Digits:** E. Alpaydin, C. Kaynak (1998), UCI
  Machine Learning Repository, DOI 10.24432/C53G6X, CC BY 4.0, loaded through
  `sklearn.datasets.load_digits` (8×8, 1,797 samples).
- **Software:** NumPy, SciPy, scikit-learn, PyTorch, Playwright, Lighthouse/axe-core for
  verification. Space Grotesk, Instrument Serif and IBM Plex Mono are embedded under the SIL
  Open Font License 1.1 (`vendor/fonts.css`).
- **Training references:** He et al. (2015) initialization; Kingma & Ba (2015) Adam; Loshchilov
  & Hutter (2019) AdamW / cosine schedule; EMNIST ByClass label map.

## Release

[**v2.0.0**](https://github.com/visshalb2007/handwriting-playground/releases/tag/v2.0.0) is the
character-playground release. The release page carries `character-playground-2.0.0.zip`
(static site + source + docs); model-pack checksums are in
[RELEASE_NOTES.md](RELEASE_NOTES.md). Older releases: v1.1.0 (single-file 12×12 digits) and
v1.0.0 (8×8 digits).

---

## License

Released under the MIT License. See [LICENSE](LICENSE) for details.
