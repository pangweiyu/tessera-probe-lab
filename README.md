# tessera-probe-lab

**How few labels do you need when the Earth-observation representation is already trained? A Nanjing tile case study.**

A CPU-only, reproducible extension of [isan-miguel/tessera-demo](https://github.com/isan-miguel/tessera-demo). It uses precomputed Tessera global embeddings (v1.1-dclimate, 2024) and ESA WorldCover 2021 labels for one tile in **Nanjing**, and asks:

1. **Label efficiency** — how many labelled pixels does a linear probe actually need?
2. **Probe zoo** — is a more complex classifier head (random forest, small MLP) worth its cost?

By pangweiyu, 2026. This repository contains the Nanjing primary case only.

![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![CPU only](https://img.shields.io/badge/CPU-only-green) ![Nanjing](https://img.shields.io/badge/tile-Nanjing-red) ![MIT License](https://img.shields.io/badge/license-MIT-green)

![Nanjing: WorldCover reference vs. linear-probe prediction](docs/figures/nanjing/thumbnail.png)

*Nanjing tile (centre 118.70°E, 32.05°N; 118.65–118.75°E, 32.00–32.10°N). Left: ESA WorldCover 2021 reference labels. Right: prediction from a logistic-regression probe on frozen Tessera 2024 global embeddings. Dashed outlines mark the five held-out test blocks; every metric is computed only on the 215,616 held-out pixels.*

## Key results — Nanjing tile

- **Baseline (logistic probe):** overall accuracy **0.7964**, weighted F1 **0.8147**, macro-F1 **0.4511** over all 8 classes as defined upstream. The 7 classes actually present in the test blocks have macro-F1 **0.5155**.
- **Labels saturate early.** Using **1,207 stratified labels (1% of the 120,629-pixel training pool)** gives accuracy **0.7822** and macro-F1 **0.4262**: **98.2%** and **94.5%** of the full-label values. Weighted F1 retains **97.8%**. By 5–10% the curves are essentially flat.
- **A stronger head helps a little, not enough.** Random forest lifts accuracy by **+0.75 points** and macro-F1 by **+0.0063**; a small MLP lifts accuracy by **+1.43 points** and macro-F1 by **+0.0128** over logistic regression. Rare and fine-grained land-cover classes remain weak.
- **Overall accuracy is dominated by water.** Water is 55% of the test pixels and reaches F1 0.9793, while grassland F1 is 0.4084, bare 0.2531 and wetland 0.0567.

> **Read macro-F1 carefully.** Following upstream, the first macro-F1 is averaged over 8 classes. `shrubland` has 24 training pixels and **0** test pixels, so its per-class F1 is 0 by construction. A second macro-F1 over the **7 classes with test support** is therefore reported too.

![Nanjing label efficiency](docs/figures/nanjing/label_efficiency.png)

![Nanjing probe zoo](docs/figures/nanjing/probe_zoo.png)

## Data and setup

One 0.1° tile covering 118.65–118.75°E, 32.00–32.10°N (western Nanjing along the Yangtze), Tessera **v1.1-dclimate** 2024 embeddings from the global Zarr store (1123 × 962 × 128, EPSG:32650, 10 m, no NaN pixels), ESA WorldCover 2021 (v200) labels via Planetary Computer. 1,080,326 labelled pixels; 5×5 spatial split, seed 42 (15 train / 5 val / 5 test blocks). Training pool after the upstream cap of 20k pixels per class: **120,629**; held-out test pixels: **215,616**.

Class counts over the whole tile: built-up 368,577; water 276,375; tree cover 208,764; cropland 119,137; grassland 70,648; bare 36,043; wetland 750; shrubland 32. Test supports: water 119,291; built-up 34,626; tree 30,328; cropland 17,984; grassland 8,673; bare 4,571; wetland 143; shrubland 0.

### E1 — label efficiency

Only the labelled training budget changes; embeddings, split, test set, probe (StandardScaler + LogisticRegression, `C=1.0`, `class_weight="balanced"`), and metric definitions stay identical. Each share is a stratified subset of the 120,629-pixel pool (at least one pixel per class), repeated with seeds 0–4; the 100% point is deterministic and run once. The 100% run matches `outputs/nanjing/train_meta.json` exactly.

| Training labels used | Labelled pixels | Accuracy (mean ± SD) | Macro-F1, all classes (mean ± SD) | Weighted F1 (mean ± SD) | LR fit time (median) |
|---:|---:|---:|---:|---:|---:|
| 1% | 1,207 | 0.7822 ± 0.0062 | 0.4262 ± 0.0071 | 0.7971 ± 0.0055 | 0.21 s |
| 5% | 6,031 | 0.7952 ± 0.0042 | 0.4487 ± 0.0045 | 0.8106 ± 0.0038 | 0.68 s |
| 10% | 12,062 | 0.7960 ± 0.0021 | 0.4488 ± 0.0040 | 0.8127 ± 0.0022 | 1.42 s |
| 25% | 30,157 | 0.7977 ± 0.0021 | 0.4521 ± 0.0016 | 0.8148 ± 0.0017 | 13.82 s |
| 50% | 60,314 | 0.7973 ± 0.0015 | 0.4515 ± 0.0013 | 0.8152 ± 0.0012 | 12.25 s |
| 100% | 120,629 | 0.7964 (one run) | 0.4511 (one run) | 0.8147 (one run) | 22.15 s |

**Reading the table honestly**

- These are **stratified** budgets: at 1% six main classes get ~200 pixels each, wetland gets 6 and shrubland 1. This is *not* the same as a random 1% of naturally occurring pixels.
- At 1%, accuracy retains 98.2% and macro-F1 retains 94.5% of their full-label values. By 5% the curves are nearly saturated; extra labels up to 100% do not improve the metrics measurably.
- Fit times for intermediate fractions were noisy on this machine (some 25%/50% seeds were affected by system load); treat the last column as order-of-magnitude only.
- Per-class F1 at full labels: water 0.9793, tree cover 0.7235, built-up 0.6505, cropland 0.5372, grassland 0.4084, bare 0.2531, wetland 0.0567, shrubland 0.0000 (support 0).

Raw results: [`results/nanjing/label_efficiency.csv`](results/nanjing/label_efficiency.csv), summary in [`results/nanjing/label_efficiency_summary.json`](results/nanjing/label_efficiency_summary.json).

### E2 — probe zoo

Same 120,629 training pixels, same 215,616 test pixels, same frozen features; only the classifier head changes. LR is deterministic (one run); RF and MLP are averaged over seeds 0–2. Fit times are wall-clock on a Windows 11 machine with 18 logical CPUs, no GPU; RF uses `n_jobs=-1` while LR is single-threaded, and MLP uses early stopping with a 10% internal validation holdout, so the times are **not** a like-for-like complexity benchmark.

| Probe | Accuracy | Macro-F1 (all classes) | Weighted F1 | Fit time | Predict time |
|---|---:|---:|---:|---:|---:|
| Logistic regression (baseline) | 0.7964 | 0.4511 | 0.8147 | 26.03 s | 0.14 s |
| Random forest (100 trees, depth 20) | 0.8039 ± 0.0002 | 0.4574 ± 0.0010 | 0.8189 ± 0.0003 | 14.87 s | 1.07 s |
| MLP (64 hidden units, early stopping) | 0.8107 ± 0.0026 | 0.4639 ± 0.0012 | 0.8240 ± 0.0022 | 11.38 s | 0.15 s |

Random forest: **+0.75 accuracy points**, **+0.0063 macro-F1 points**, +0.42 weighted-F1 points, ~7.6× predict time. MLP: **+1.43 accuracy points**, **+0.0128 macro-F1 points**, +0.93 weighted-F1 points. Both are modest gains; per-class F1 for grassland (0.41), cropland (0.54), bare (0.25) and wetland (0.06) shows that the bottleneck is the classes, not the linear head alone. This is a small, untuned zoo; MLP has no `class_weight` option and holds out 10% of training for early stopping, so it is not a perfectly like-for-like comparison on minority classes.

Raw results: [`results/nanjing/probe_zoo.csv`](results/nanjing/probe_zoo.csv), summary in [`results/nanjing/probe_zoo_summary.json`](results/nanjing/probe_zoo_summary.json).

### Where it fails

![Nanjing confusion matrix](docs/figures/nanjing/confusion_test.png)

Row-normalised test confusion matrix (baseline logistic probe): tree cover is only 66.5% correct (14.0% → cropland, 7.7% → grassland); grassland 53.9% correct (26.6% → cropland); cropland 54.7% correct (11.7% → bare, 11.3% → grassland); built-up 52.9% correct (20.4% → bare, 12.4% → grassland); bare 51.4% correct (19.8% → built-up, 16.2% → grassland). Water is easy (97.5% correct, F1 0.9793) but makes up 55% of the test pixels. Wetland has 57.3% recall but F1 only 0.0567 because precision is very low. Shrubland has no test support and contributes a 0 to the 8-class macro average.

## Quick start

Requirements: Python 3.12+, [`uv`](https://docs.astral.sh/uv/), CPU only. Tested on Windows 11; commands show Windows paths and note macOS/Linux differences. All defaults point to the Nanjing config.

```bash
git clone https://github.com/pangweiyu/tessera-probe-lab.git tessera-probe-lab
cd tessera-probe-lab

uv venv --python 3.12 .venv
# Windows:
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
# macOS / Linux:
# uv pip install --python .venv/bin/python -e ".[dev]"

# E0: fetch -> labels -> pixel table -> train -> full-tile prediction
.\.venv\Scripts\python.exe scripts\run.py --config configs\nanjing.yaml

# E1: label-efficiency sweep (6 budgets x 5 seeds)
.\.venv\Scripts\python.exe experiments\label_efficiency.py --config configs\nanjing.yaml --results-dir results\nanjing

# E2: probe zoo (LR, RF, MLP)
.\.venv\Scripts\python.exe experiments\probe_zoo.py --config configs\nanjing.yaml --results-dir results\nanjing

# Regenerate figures in docs/figures/nanjing/ (needs outputs/nanjing/ from E0)
.\.venv\Scripts\python.exe experiments\make_figures.py --region Nanjing --results-dir results\nanjing --out-dir docs\figures\nanjing --confusion-source outputs\nanjing\confusion_test.png
.\.venv\Scripts\python.exe experiments\make_map_figure.py --config configs\nanjing.yaml --out docs\figures\nanjing\thumbnail.png

.\.venv\Scripts\python.exe -m pytest -q
```

On macOS/Linux replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`. The `--config` flags may be omitted because the defaults are `configs/nanjing.yaml`, `results/nanjing` and `docs/figures/nanjing`.

- The config reads the global Zarr store through the Source Cooperative gateway (`via_gateway: true`); the reader caches metadata under `data/nanjing/tessera_zarr_cache/`. First Zarr region read took ~92 s here, and the 527.5 MB float32 tile is cached to `data/nanjing/tile_emb.npy`.
- First-run timings on this machine: WorldCover COG (136.2 MB) parallel download 18.1 s; label reprojection 11.8 s; pixel-parquet build 17.4 s; upstream train stage (including MLflow) 85.7 s; full-tile prediction 0.7 s; pure LR fit 22.15 s at 100% labels. Intermediate E1 fit times had some system-load noise.
- Outputs: `outputs/nanjing/classified_cog.tif`, `outputs/nanjing/classification_report_test.txt`, `outputs/nanjing/confusion_test.png`, `outputs/nanjing/model.joblib`, `outputs/nanjing/train_meta.json`; raw tables under `results/nanjing/`; figures under `docs/figures/nanjing/`.
- If matplotlib complains about a non-writable cache under a restricted shell, set `MPLCONFIGDIR` to a writable directory, e.g. `MPLCONFIGDIR=./.cache/matplotlib`.
- Data and large outputs are gitignored; both embedding tiles and WorldCover COGs are downloaded on demand from official sources and are not redistributed.

Tested with Python 3.12.14, geotessera 0.11.1, numpy 2.0.2, scikit-learn 1.10.0, rasterio 1.5.2, rioxarray 0.23.0, MLflow 3.19.0, duckdb 2.0.1 (see [`requirements.lock.txt`](requirements.lock.txt)). Two geotessera details matter: the legacy NPY tile API only serves the `cambridge` variant; the global streamed store is the `dclimate` variant (Zarr over Source Cooperative) and the two embeddings must never be mixed in one classifier. GeoTesseraZarr returns the CRS as a string; `fetch.py` normalises it to a rasterio CRS. This repository uses only the global `dclimate` variant.

## Repository layout

```
configs/nanjing.yaml                # Nanjing (global Zarr, v1.1-dclimate)
src/tessera_demo/                   # upstream pipeline + compatibility/backend fixes
  fetch.py                          # zarr backend; project-local caches; CRS normalisation
  labels.py                         # WorldCover STAC -> local COG -> reprojected labels
  lakehouse.py, split.py, train.py, predict.py, config.py
experiments/
  common.py                         # fixed-split data loading, metrics, stratified subsampling
  label_efficiency.py               # E1; defaults to Nanjing config/results
  probe_zoo.py                      # E2; defaults to Nanjing config/results
  make_figures.py                   # figures from results CSVs
  make_map_figure.py                # reference vs prediction with held-out block outlines
scripts/run.py, scripts/render_thumbnail.py
tests/                              # upstream contract tests + experiment tests (14 total)
results/nanjing/                    # committed raw CSVs, summaries, baseline artifacts, candidates
docs/figures/nanjing/               # committed figures used by this README
requirements.lock.txt               # frozen direct + transitive versions (no local path)
CITATION.cff
```

The course report is kept outside this repository and is not distributed here.

## Limitations and honest notes

- **Single tile, single year, one variant.** Nanjing uses Tessera v1.1-dclimate (global Zarr) 2024; no cross-region generalization claim is made. Spatial-block splitting avoids neighbour leakage inside a tile but blocks still share regional context.
- **Labels are a reference map, not field truth.** The 2024 embeddings are compared with 2021 WorldCover labels; land-cover change, label errors, and 10 m class granularity limit what accuracy means. Results measure agreement with WorldCover 2021.
- **The test set is dominated by water (55%).** Accuracy is inflated relative to macro-F1 by an easy majority class; macro-F1 is dominated by rare or hard classes (shrubland absent from test is counted as 0; wetland has 143 test pixels, bare 4,571). Report both and inspect per-class F1.
- **E1 uses stratified, capped budgets.** At 1% each main class still gets ~200 labels; this answers "how many labels if I can choose them per class?", not "what if I take a random 1% of naturally occurring labels?".
- **E2 is a small, untuned zoo.** RF uses 100 trees, depth 20, class-weighted bootstrap; MLP is one 64-unit layer with early stopping and no class weights. Timings are wall-clock and not a like-for-like complexity benchmark (RF parallel, LR single-threaded, MLP early stopping). Interpret as "linear probing is a strong, cheap default; nonlinear heads give small gains", not as a general claim.
- **Marginal cost only.** The few-second/minutes figures are downstream cost on precomputed embeddings. Training Tessera and generating global embeddings happened upstream and are not counted; installation, download, and storage costs are listed in the quick start.
- **No raw Sentinel-1/2 imagery is processed** and no encoder fine-tuning is performed; this is by design, to keep the demo CPU-only and focused on the probe.

## Attribution, license, and AI assistance

- This repository is a derivative of [`isan-miguel/tessera-demo`](https://github.com/isan-miguel/tessera-demo) (MIT, © 2026 isan-miguel, commit `a2d4279`); the original MIT notice is retained in [`LICENSE`](LICENSE).
- [Tessera](https://github.com/ucam-eo/tessera) by the University of Cambridge Earth Observation group; [GeoTessera](https://github.com/ucam-eo/geotessera) for serving precomputed embeddings. Paper: Feng et al., *TESSERA: Temporal Embeddings of Surface Spectra for Earth Representation and Analysis*, [arXiv:2506.20380](https://arxiv.org/abs/2506.20380).
- [ESA WorldCover](https://esa-worldcover.org) 10 m 2021 v200 labels, accessed through the [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com) STAC API. Both embedding tiles and label COGs are downloaded on demand from their official sources; neither is redistributed here. `data/`, `outputs/`, and `.cache/` are gitignored.
- Models and metrics use [scikit-learn](https://scikit-learn.org) and [MLflow](https://mlflow.org); raster handling uses rasterio / rioxarray / xarray; tabular caching uses duckdb / pyarrow.
- This is an independent course project, not affiliated with or endorsed by the Tessera authors, the University of Cambridge, ESA, or Microsoft.
- **AI assistance disclosure:** this repository was produced as an individual university course project with the help of DeepSeek Harness, an AI coding agent, for implementation, environment troubleshooting, and drafting. The student selected the topic, made the final scope and submission decisions, and is responsible for the submitted work. Every number reported here comes from the committed scripts and raw result files and can be reproduced from a clean environment.
