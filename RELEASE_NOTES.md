# v2.0.0 — Character Playground: digits + real alphabet models

Released 2026-12-15. Supersedes [v1.1.0](#earlier-releases) (single-file 12 × 12 digit demo).
This is a major release: the digit-only demo becomes a multi-model **handwritten character
playground** with real uppercase, lowercase and mixed-case networks trained on EMNIST ByClass,
plus replay, weight analysis and a full test-set evaluation explorer.

![Animated demo: switching from digits to alphabets and playing a pre-recorded demo](docs/demo.gif)

## Highlights

- **Four real models, one interface.** A top-header segmented control switches between
  **Digits 0–9** and **Alphabets A–Z**; a secondary selector chooses **Uppercase A–Z**,
  **Lowercase a–z** or **Mixed case A–Z + a–z**. Title, subtitle, architecture line, drawing
  prompt, class counts, network diagram, heatmap, replay, evaluation panel and footer all
  update without a page reload. Changing mode clears stale predictions and activations and
  offers an explicit **Reuse drawing** button for the previous strokes.
- **Trained, evaluated alphabet networks.** Three new PyTorch MLPs (400 → 96 → 48 → 26 for
  uppercase/lowercase, 400 → 128 → 64 → 52 for mixed case) are trained on the official EMNIST
  ByClass train split and evaluated in float64 on the full official test split. No metrics or
  weights are hand-written or placeholder values.
- **Preserved digit model.** The digits model is the exact v1.1.0 12 × 12 NumPy model
  (144 → 32 → 16 → 10, 98.33% on the same 360 held-out digits; final-weight digest asserted in
  tests). It now gains replay checkpoints, full evaluation diagnostics and the explorer.
- **Real epoch replay.** Every pack stores epoch 0 (initialization) and every trained epoch.
  Scrubbing, playing or pausing the replay decodes that epoch's actual int16/base64 checkpoint
  and re-runs live inference, so the prediction, probabilities, activations, network edges,
  heatmap, weight/bias trajectories and loss/accuracy stats all use the selected epoch weights.
- **Dynamic network visualization.** Focused view (hidden layers + top 8 outputs, or all 10
  digits) and full-network view (all outputs/inputs) with cubic Bézier edges, signal particles,
  wheel/button zoom, drag pan and **Fit**. Hovering any neuron shows its activation,
  pre-activation, bias, strongest incoming weighted signals and strongest outgoing connections.
- **Prediction panel.** Predicted character, confidence, top-5 probabilities, expandable
  all-class list (10 / 26 / 52 classes), top-2 gap, an ambiguity badge when confidence < 60%
  or the top-2 gap < 15 points, sample true-label/correctness status, and mode-specific
  similar-character cautions (including the case-ambiguity warning for mixed mode).
- **Weights & analysis panels.** Scrollable/zoomable canvas heatmap for W3, W2 and W1 with
  exact-weight hover tooltips, click and arrow-key selection, selected-weight trajectory and
  Δ, target-neuron bias, bias distribution, activation distribution, and loss/accuracy curves.
- **Full evaluation & sample explorer.** All eight metrics, an interactive confusion matrix
  (hover counts/rates, click to filter), 27/53 class chips, confused pairs, confidence
  diagnostics, filter chips (correct, misclassified, low confidence, high-confidence errors),
  paged sample cards, Random, Next sample, and a "View a mistake" cycler.
- **Modular static app with lazy-loaded packs.** `index.html` plus ES modules under `app/`;
  `ModelStore` fetches `registry.json` and then only the active pack. Switching to a loaded
  mode reuses the in-memory session and cached checkpoints without re-fetching.
- **Tests and docs.** Node core tests (6), Python training/pack tests (21) and Playwright
  Chromium UI tests (16, including six responsive widths) cover the full stack; README,
  screenshots and demo GIF are refreshed for v2.0.0.

## Models, datasets and results

| Mode | Task | Input | Architecture | Parameters | Official test split | Test accuracy | Macro F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Digits** | 0–9 | 12 × 12 (8 × 8 UCI digits, bicubic ×1.5) | 144 → 32 → 16 → 10 | 5,338 | 360 | **98.33%** (354 / 360) | 98.33% |
| **Uppercase** | A–Z | 20 × 20 (EMNIST ByClass uppercase) | 400 → 96 → 48 → 26 | 44,426 | 31,346 | **95.54%** (29,949 / 31,346) | 94.34% |
| **Lowercase** | a–z | 20 × 20 (EMNIST ByClass lowercase) | 400 → 96 → 48 → 26 | 44,426 | 27,059 | **92.12%** (24,928 / 27,059) | 88.17% |
| **Mixed case** | A–Z + a–z | 20 × 20 (EMNIST ByClass letters) | 400 → 128 → 64 → 52 | 62,964 | 58,405 | **81.86%** (47,810 / 58,405) | 70.95% |

Additional official-test metrics (all computed in float64 from the exported 7-decimal weights):

| Metric | Digits | Uppercase | Lowercase | Mixed |
| --- | --- | --- | --- | --- |
| Test cross-entropy loss | 0.0915 | 0.1622 | 0.2777 | 0.5334 |
| Top-2 accuracy | 99.44% | 98.64% | 97.29% | 95.65% |
| Macro precision | 98.42% | 94.46% | 88.17% | 72.53% |
| Macro recall | 98.32% | 94.25% | 88.24% | 71.65% |
| Weighted F1 | 98.34% | 95.54% | 92.08% | 80.77% |
| Errors | 6 | 1,397 | 2,131 | 10,595 |

The mixed-case model also scores **91.16%** (18,962 / 20,800) on the official EMNIST Letters
test split when its A–Z and a–z probabilities are merged (case-insensitive). This benchmark
is only reported for the mixed model; single-case models use case-pure ByClass subsets.

### Training configuration

| | Digits | Uppercase | Lowercase | Mixed |
| --- | --- | --- | --- | --- |
| Framework | NumPy float64 | PyTorch MLP, exported to float64 | same | same |
| Optimizer / schedule | Adam, lr 0.003, constant | AdamW, lr 0.001, weight decay 1e-4, cosine decay | same | same |
| Batch size | 80 (90 mini-batches) | 512 | 512 | 512 |
| Epochs planned / recorded | 45 / 45 | 28 / 28 | 28 / 21 | 32 / 16 |
| Early stopping | none (fixed schedule) | ran all 28; best epoch 28 (last) | stopped at 26; restored best epoch 21 | stopped at 22; restored best epoch 16 |
| Train pool → train / val (90/10 stratified) | 1,437 originals (no val split) | 188,958 → 170,063 / 18,895 | 163,939 → 147,547 / 16,392 | 352,897 → 317,610 / 35,287 |
| Augmentation | 4 ±1-pixel shifted copies (7,185 training samples) | random affine: rotation ±8°, translation ±1.4 px, scale ±7% | same | same |
| Inverse-frequency class-weight power | none | 0.3 | 0.4 | 0.6 |
| Seed | init 0 / shuffle 0 / split 42 | 42 | 42 | 42 |
| Final train loss / accuracy | 0.0216 / 99.36% | 0.2266 / 94.20% | 0.3783 / 90.32% | 0.6740 / 79.67% |
| Validation loss / accuracy (restored best) | — | 0.1648 / 95.47% | 0.2796 / 91.92% | 0.5242 / 82.39% |

"Recorded epochs" counts training updates after epoch 0 (initialization). Each pack's
`history` therefore has `recorded_epochs + 1` entries: for example, uppercase has 29 entries
(epochs 0–28) and digits has 46 entries (epochs 0–45). Early-stopped runs truncate history at
the restored best epoch so the exported top-level weights always equal the final history entry.

### Data and preprocessing

- **EMNIST:** `emnist_data.py` downloads the official NIST archive
  (`https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip`, ~562 MB) if missing, extracts
  ByClass and Letters IDX/mapping files, transposes each 28 × 28 bitmap to upright orientation,
  verifies the label mappings against the shipped mapping files, and caches 20 × 20 uint8
  arrays under `data/emnist/cache` (gitignored). ByClass counts: 697,932 train / 116,323 test
  (62 classes); Letters: 124,800 / 20,800.
- **Inputs:** EMNIST images are area-interpolated to 20 × 20 and scaled to [0, 1]. Digits keep
  the v1.1.0 pipeline: 8 × 8 UCI digits scaled to [0, 1] and bicubically upsampled ×1.5
  (`scipy.ndimage.zoom(order=3)`), split 80/20 with `random_state=42`.
- **Drawing preprocessing in the browser:** strokes are rasterised at 64 × 64, cropped to the
  ink bounding box, area-averaged along the longest side to 10 px (digits; 12 × 12 grid) or
  16 px (letters; 20 × 20 grid), centred by subpixel centre of mass, and peak-normalised to 1.

### Misclassifications and calibration notes

- **Digits (6 errors):** `8→1` (2), `1→9`, `3→9`, `6→0`, `8→9`; lowest per-class F1 is `8`
  (95.5%).
- **Uppercase:** weakest classes D (F1 0.887), V (0.903), G (0.912), Q (0.917), J (0.920).
  Largest confusions: `D→O` (66), `O→D` (62), `V→U` (48), `U→V` (35), `F→P` (34), `W→N` (30).
- **Lowercase:** weakest classes i (F1 0.597), g (0.676), q (0.705), j (0.795), y (0.858).
  Largest confusions: `i→l` (160), `g→q` (119), `l→i` (103), `q→g` (82), `e→c` (60).
- **Mixed case:** accuracy is 81.86% but macro F1 is 70.95% because some lowercase glyphs are
  visually identical to uppercase glyphs in isolated form. Largest confusions: `I→l` (796),
  `l→I` (440), `m→M` (433), `o→O` (412), `c→C` (393), `s→S` (351), `u→U` (323), `F→f` (266).
- **Confidence diagnostics:** the explorer tags a sample low-confidence when confidence < 60%
  **or** top-2 gap < 15 points. The aggregate evaluation's low-confidence band is confidence
  < 60%: digits 4 low-confidence predictions / 1 error (2 high-confidence errors at ≥ 90%);
  uppercase 1,145 / 558 (211); lowercase 1,930 / 991 (267); mixed 12,209 / 5,548 (478).
  Softmax confidence is not a guarantee of correctness; every evaluation panel says so.

## Replay, exports and browser app

- **Pack schema 2** (`assets/models/*.json`, UTF-8 JSON):
  - top-level float64 weights/biases rounded to 7 decimals;
  - `history` with epoch metrics, `probe_probs`, and an int16-little-endian/base64 checkpoint
    for every epoch before the final one (`checkpoint_scale` 4096 for all four shipped packs);
  - `evaluation` with full per-class precision/recall/F1/support, confusion matrix, confused
    pairs, confidence bins and diagnostics;
  - `samples` + `explorer` for the embedded held-out subset (all 360 digits; 1,039 uppercase,
    1,040 lowercase and 1,557 mixed samples — per-class targets of 22 correct + 18 errors and
    16 correct + 14 errors respectively, capped by available errors).
- **Checkpoint verification:** `probe_probs` is computed in Python from every checkpoint for
  one embedded sample. Node tests decode each checkpoint in JavaScript and match those probe
  probabilities across all 46 + 29 + 22 + 17 = 114 history points (max |Δp| = 5.00 × 10⁻⁹).
- **Parity:** JavaScript float64 inference matches Python probabilities for all 3,996 embedded
  held-out samples (max |Δp| = 5.00 × 10⁻⁹ digits, 5.00 × 10⁻⁷ alphabets; reference
  probabilities are rounded to 6 decimals) with zero argmax mismatches.
- **Modular frontend:** `index.html`, `app/styles.css`, `app/extended.css`, and modules for the
  model store (`registry.js`), network math/checkpoints (`nn.js`), preprocessing
  (`preprocess.js`), drawing pad (`drawing-pad.js`), network canvas (`network-view.js`),
  replay (`replay.js`), weights/analysis (`weights.js`), evaluation (`evaluation.js`), demo
  (`demo.js`, `demo-tracks.js`), helpers (`ui.js`) and orchestration (`main.js`).
- **Demo paths:** pre-recorded smoothed tracks for every mode (`0, 3, 7, 4` digits; `A, E, T, X`
  uppercase; `a, c, e, t` lowercase; `A, E, a, n` mixed), all verified to classify as intended
  by the browser test. Demo drawings are never archived to My Tests.
- **Preserved interactions:** mouse/pen/finger drawing, Undo/Ctrl+Z, Clear (C, archives to
  memory-only My Tests, six slots per mode), Next sample (N), mistake cycler (M), replay
  play/pause (Space) and epoch scrubbing (←/→), help (? / Esc), full screen (F, Fullscreen API),
  reduced-motion support (particles/transitions disabled), responsive layout and ARIA labels.

## Breaking changes and migration

- **Static site, not a single HTML file.** Model packs are fetched lazily, so the app must be
  served over HTTP (for example `python -m http.server 8000`). Opening `index.html` via
  `file://` shows an explicit model-load error explaining this.
- **Removed legacy files:** root `viewer.html` (old build template) and root `model.json`
  (v1.1.0 digit dump) are removed. `Digits.html` is now a tiny redirect to
  `./index.html#digits`; use `index.html` as the entry point.
- **Old single-file release:** the self-contained v1.1.0 `Digits.html` remains attached to the
  [v1.1.0 release](https://github.com/visshalb2007/handwriting-playground/releases/tag/v1.1.0) for
  offline use.
- **Retraining dependencies:** pinned runtime `requirements.txt`; core tests
  `requirements-dev.txt`; alphabet retraining `requirements-train.txt` (adds PyTorch and
  requests); browser tests `requirements-browser.txt` (adds pytest and Playwright).
  Downloaded EMNIST data lives under gitignored `data/`.

## Verification

Run from the repository root (Python 3.11.2, Node 24.16.0, global test environment):

```bash
node test.cjs                    # 6 passed, 0 failed
pytest -q test_train.py          # 21 passed with PyTorch + prepared EMNIST cache
pytest -q test_browser.py        # 16 passed (headless Chromium, local HTTP server)
pytest -q                        # 37 passed with Chromium + PyTorch + EMNIST cache present
```

- **`node test.cjs`:** registry/config/pack agreement for all four modes; JS vs Python
  probabilities on 3,996 embedded samples (argmax mismatches 0); all 114 epoch checkpoints
  matched against Python probes; checkpoint decoder length/quantization checks; 12 × 12 and
  20 × 20 preprocessing masks; evaluation/confusion/explorer metadata consistency.
- **`test_train.py`:** digit split/upsample/forward/stable-softmax/Adam/gradient check/tiny
  overfit/augmentation; EMNIST mapping constants and cache counts/ranges; stratified
  validation split; MLP/augmentation helpers; pack shapes and 7-decimal parameters; checkpoint
  encoding; probe replay for every epoch; metric invariants; confusion pairs; explorer IDs and
  tags; mixed-case EMNIST Letters score; preserved digits weight SHA-256; pinned requirements.
- **`test_browser.py`:** real rendering and pointer/UI flows — boot identity and lazy loading,
  mode/case switching and caching, drawing/undo/clear/My Tests/reuse, checkpoint replay with
  live inference, focused/full network + zoom/pan + hover inspector, heatmap layers/tooltips/
  selection/trajectory/analysis, top-5/all-classes/margin/uncertainty/sample status, evaluation
  chips/pairs/confusion/filters/Next/Random/Mistake, shortcuts/fullscreen/help/demo,
  reduced-motion behavior, and no horizontal overflow at 360, 390, 768, 1440, 1920 and 3840 px.
- **Accessibility and performance checks (manual, not part of `pytest`):** axe-core 4.10.2
  (WCAG 2.0/2.1 A/AA + best-practice) reported **0 violations** on digits and mixed desktop
  (1440 px) and uppercase/mixed mobile (360 px); Lighthouse 13.8.0 mobile accessibility
  **100 / 100**; requestAnimationFrame measured **59.7 fps** over 1.5 s on digits and mixed at
  1440 × 1010 with particles active.
- **Clean checkout:** a fresh clone of the release commit (no downloaded EMNIST `data/`,
  with PyTorch available globally) gave `node test.cjs` 6 passed, `pytest -q test_train.py`
  **20 passed, 1 skipped** (the EMNIST cache check), and `pytest -q test_browser.py`
  **16 passed**. On a bare `requirements-dev.txt` install three `test_train.py` checks skip
  cleanly: the cache check plus two tests importing `train_alphabets` (needs PyTorch from
  `requirements-train.txt`). After `pip install -r requirements-train.txt` and
  `python emnist_data.py`, all 21 pass. No test suite covers Firefox or Safari rendering;
  browser tests are Chromium-only.

## Release assets

Git tag `v2.0.0` plus the release asset `character-playground-2.0.0.zip` (archive of the
tagged tree: `index.html`, `app/`, `assets/models/`, training/config/test files, docs and
fonts; no `.git`, virtualenv or downloaded EMNIST data). The exact zip size and SHA-256 are
listed in the GitHub release body.

Shipped model-pack checksums (also used by `test_train.py`/`test.cjs` consistency checks):

| File | Size (bytes) | SHA-256 |
| --- | --- | --- |
| `assets/models/digits.json` | 1,233,313 | `e6fae181db87c8931c325010c7eb6292e4d964fc09cf19fd9d25b170b3a37d45` |
| `assets/models/upper.json` | 4,841,628 | `d2c93cac58fcfff59b1143544feb01d068815639b2e56ac945e8a268ccbe5b07` |
| `assets/models/lower.json` | 4,027,135 | `0397215fc6fafd17d6ba6ea8cfe81e833c3933bc448ce98c9dc2210b51a9fc54` |
| `assets/models/mixed.json` | 5,198,773 | `f8ac927dbf18d3331674f2dbe6871d8f6ef3ade8d84eca362335a19dbd7dcdf3` |
| `assets/models/registry.json` | 3,334 | `1d4eda1f6d3ee5e8a2c4db7314694f33b2dd507dae30184550bb409cd6ec9f0a` |

`digits.json`'s SHA-256 can change if `train_seconds` changes on a rerun, even though the
weights and accuracy reproduce exactly; the preserved-weight digest asserted in
`test_train.py` is the final weights/biases hash `3127a066…b7de8a9`.

## Known limitations

- **Case ambiguity in mixed mode.** Isolated `c/C`, `m/M`, `o/O`, `s/S`, `u/U`, `f/F` and
  `I/l` shapes carry little or no case information after normalisation. The 81.86% accuracy
  and 70.95% macro F1 reflect this honestly; the UI calls it out and shows top-2 gaps.
- **Uneven per-class quality.** Lowercase i/g/q and uppercase D/V are materially weaker than
  average; the evaluator exposes per-class precision, recall, F1 and support rather than
  hiding them behind a single accuracy number.
- **MLP family, not CNNs.** All models have two hidden layers and no built-in spatial
  invariance. Hand-drawn strokes are out-of-distribution relative to both datasets; unusual
  proportions, slants or stroke weights can be confidently wrong.
- **Digits legacy exception.** The preserved digits model has no validation split (its replay
  curve/stat is labelled **Test**), while alphabet models select/restore on a 10% validation
  split of the training pool and show **Val**. The 360-digit test split is random/stratified,
  not writer-independent, and the v1.1.0 seed choice was compared on that test split — treat
  98.33% as a development estimate.
- **Development estimates for EMNIST.** The alphabet architectures and hyperparameters were
  lightly tuned on the official splits during development; test numbers are real evaluations
  of the shipped weights, but no independent third-party test set was used. Mixed-case
  **91.16%** Letters accuracy is merged-case and not comparable to 52-class accuracy.
- **Explorer uses an embedded subset.** Aggregate metrics and the confusion matrix use the
  full official test split; cards and filters browse the deterministic embedded subset, so a
  rare pair shown in the matrix may have no embedded sample cards.
- **Rounded exported weights.** Top-level weights are rounded to 7 decimals and checkpoints
  quantized to int16 at scale 4096; live replay therefore differs slightly from unquantized
  training weights (checkpoint replay errors are ≤ 5 × 10⁻⁹ on probe probabilities).
- **Browser scope.** Automated rendering tests are Chromium-only; the browser requires HTTP
  serving for lazy pack fetching, and 4K displays show the centred 1720-px shell with wide
  margins. My Tests history is memory-only and resets on refresh.
- **Notebook-friendly reproducibility caveat.** Pinned versions reproduce the digits pipeline
  exactly. PyTorch training is seeded but minor CUDA nondeterminism across hardware/driver
  versions can change the alphabet weights and `train_seconds`; the shipped packs are the
  authoritative artifacts.

## Data and font credits

- **EMNIST:** G. Cohen, S. Afshar, J. Tapson, A. van Schaik, *EMNIST: an extension of MNIST to
  handwritten letters*, arXiv:1702.05373 (2017); derived from NIST Special Database 19.
  Official archive: `https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip` (ByClass and
  Letters mapping/IDX files are parsed and verified by `emnist_data.py`).
- **UCI Optical Recognition of Handwritten Digits:** E. Alpaydin, C. Kaynak (1998), UCI
  Machine Learning Repository, DOI 10.24432/C53G6X, CC BY 4.0, loaded via
  `sklearn.datasets.load_digits` (8 × 8; 1,797 samples).
- **Fonts:** Space Grotesk, Instrument Serif and IBM Plex Mono, embedded under the SIL Open
  Font License 1.1 (`vendor/fonts.css`).
- **Tools:** NumPy, SciPy, scikit-learn, PyTorch, Playwright, axe-core and Lighthouse.

## Earlier releases

- **[v1.1.0](https://github.com/visshalb2007/handwriting-playground/releases/tag/v1.1.0)** —
  single-file `Digits.html` digit demo on 12 × 12 inputs (144 → 32 → 16 → 10, 5,338
  parameters), 45 epochs, 98.33% (354 / 360) on the preserved UCI split. Its release assets
  remain available for fully offline use.
- **[v1.0.0](https://github.com/visshalb2007/handwriting-playground/releases/tag/v1.0.0)** — first
  digit demo on raw 8 × 8 inputs (64 → 32 → 16 → 10, 2,778 parameters), 97.78% (352 / 360).
