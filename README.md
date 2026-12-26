# Signal Hunters — Cross-Telescope SETI Cadence Classification

A physics-informed, domain-adapted machine learning pipeline for the **Signal Hunters** challenge: classifying 6-panel `ON/OFF` radio dynamic-spectrum cadences across 9 astrophysical and interference classes, and transferring from **GBT** (Phase 1, labelled) to **PKS** (Phase 2, unlabelled) under a strict Phase 2 ETI prediction guard.

---

## 1. Project Overview

In radio SETI (Search for Extraterrestrial Intelligence), telescopes alternate between pointing at a target star (**ON**) and empty sky nearby (**OFF**) in a fixed 6-panel cadence (`ON, OFF, ON, OFF, ON, OFF`). Because terrestrial radio frequency interference (RFI) and natural astrophysical sources dominate observations, a genuine narrowband `eti_candidate` must appear as a thin **drifting** line in **all three ON panels and no OFF panel**, with all three ON detections lying **on one straight track through global observation time** (including inter-panel slew gaps).

The challenge has two phases:
- **Phase 1 (GBT):** 9-class supervised classification on Green Bank Telescope cadences (evaluated by 9-class macro-averaged F1).
- **Phase 2 (PKS):** Zero-label cross-telescope transfer to Parkes (`PKS`) cadences, which exhibit a noisier receiver, a different tilted/rippled bandpass without GBT's centre-channel spike, more dropped rows and receiver glitches, larger inter-panel gain jumps, coarser frequency channels, shorter time steps, and a different label mix.

---

## 2. Dataset & Classes

Each cadence is stored as a `uint8` tensor of shape `(6, 16, 128)` (`6` panels $\times$ `16` time steps $\times$ `128` frequency channels; rows are time, columns are frequency):
- `0` denotes **no data** (a dropped time step) and must be masked as missing rather than treated as low power.
- Non-zero pixels encode log-compressed power:
  `value = round(24 * (log2(power) + 4))` (so `power = 1` maps to `96`), and `power = 2 ** (value / 24 - 4)`.
- Global time for panel `p` and row `r` is `p * (16 + slew_gap_rows) + r`, where `slew_gap_rows` ranges from `3` to `6`.

### Target Classes (Priority Order)
When multiple signals co-occur in a cadence, the label follows the competition priority hierarchy:
1. `eti_candidate` — Thin drifting narrowband line on one straight global-time track across all 3 ON panels, absent in OFF.
2. `frb` — Single dispersed broadband sweep in one ON panel.
3. `pulsar` — Repeating dispersed broadband pulses in ON panels.
4. `scintillating_star` — Patchy broadband brightening across channels in ON panels.
5. `satellite_pass` — Bright, steeply drifting (sometimes curved) line in 1–2 consecutive panels.
6. `radar_chirp` — Repeating steep sawtooth sweeps across (almost) every panel.
7. `rfi_intermittent` — Intermittent lines, or ETI "traps" (ON-only zero-drift lines, disconnected ON tracks, or ON lines with OFF leakage).
8. `rfi_persistent` — Persistent narrowband line across panels (may fade in one panel).
9. `noise` — Receiver noise, bandpass, and instrument effects only.

### Phase 1 (GBT) vs Phase 2 (PKS)

| Split | Telescope | Sampling (`Δf`, `Δt`) | Rows | Labels | Notes |
|---|---|---|---|---|---|
| `data/phase1/train_*` | GBT | `2.79 Hz`, `18.25 s` | `22,898` | Yes | Expanded via `origin`: `12,599` `real`, `6,299` `instrument_variant` (re-measured bandpass/gains, sometimes frequency-mirrored), `2,500` `injected_eti`, `1,500` `injected_trap` |
| `data/phase1/test_*` | GBT | `2.79 Hz`, `18.25 s` | `2,701` | No | `real` observed cadences only |
| `data/phase2/test_*` | PKS | `3.81 Hz`, `16.0 s` | `6,208` | No | All rows carry `telescope=PKS`; per `PROBLEM_STATEMENT.md`, only a hidden subset (disguised GBT + known-ETI PKS) is graded (`disguised_macroF1`, `pks_eti_recall`, `pks_eti_fpr`), while calling `eti_candidate` on `> 10%` of ungraded cadences voids the Phase 2 score |
| `data/phase2/pks_unlabeled_*` | PKS | `3.81 Hz`, `16.0 s` | `5,000` | No | Unlabelled real PKS cadences for domain statistics and adaptation diagnostics |

> **Competition data is excluded from this repository.** Place the official `phase1/` and `phase2/` files inside `data/` before running feature extraction or inference.

---

## 3. Methodology

### 3.1 Domain-Invariant Preprocessing (`src/preprocess.py`)
- Masks `0` (dropped rows) as `NaN` and handles all-NaN rows safely.
- Produces complementary normalized views (`z_chan`, `z_smooth`, `z_chan_norow`, `z_smooth_norow`) using per-panel median bandpass subtraction, per-row median offset removal (omitted in `*_norow` views to preserve broadband events), and MAD scaling (`1.4826 * MAD`).
- Estimates and removes GBT's static centre-channel (`ch 64`) spike while computing `bp_res_on_minus_off` so genuine ON-only channel-64 signals remain detectable.

### 3.2 Telescope-Invariant v2 Physics Features (`src/features_v2.py`)
Extracts `147` features on **shared physical grids** parameterized by each cadence's `channel_width_hz`, `tsamp_s`, and `slew_gap_rows`:
- **Global-time ETI continuity (`zs_*`, `zc_*`)**: Searches `91` physical drift rates in `[-0.288, +0.288] Hz/s` (including `0.0` drift and excluding `0 < |d| < 0.005 Hz/s`) across all 6 panels with 3-channel tent filtering, summarizing coherent ON-only tracks (`a_score`, `b_score`), independent per-panel maxima, continuity gaps, and zero-drift vs non-zero-drift ratios.
- **Wide steep-drift search (`wide_*`, `chirp_*`)**: Evaluates `41` physical drift rates in `[-1.5, +1.5] Hz/s` per panel (`|d| > 0.35 Hz/s` for satellites and radar chirps) with sentinel-safe profile statistics.
- **Physical de-dispersion (`dd_*`)**: Sweeps `9` GBT-equivalent dispersion values (`[-10, -6, -3, -1.5, 0, 1.5, 3, 6, 10]`) scaled by `(channel_width_hz / 2.79) * (18.25 / tsamp_s)` to separate `pulsar` and `frb` signals from `DM=0` bursts.
- **2D patchy broadband (`patch_*`)**, **bandpass residual (`bp_*`)**, and **differential ON-vs-OFF statistics** (`zc_on_minus_off_*`, `on_minus_off_med_z`).

### 3.3 Leak-Free Parent-Grouped Cross-Validation (`src/data.py`)
Because `instrument_variant` (including frequency-mirrored copies), `injected_eti`, and `injected_trap` rows are derived from `real` cadences, standard stratified splits leak parent/child pairs across folds. `compute_parent_real_map` and `make_parent_grouped_cv_folds` match every non-real cadence to its parent `real` cadence via direct and frequency-mirrored cosine similarity and place all children strictly inside their parent's training fold, validating exclusively on held-out `real` cadences (`12,599` across 5 folds).

### 3.4 PKS Domain-Shift Simulator (`src/pks_sim.py`)
Because no labelled PKS data is available, `disguise_gbt_as_pks_v2` constructs a synthetic PKS validation and augmentation proxy from GBT cadences under explicit simulator assumptions:
1. Reflect-mode affine resampling from `(2.79 Hz, 18.25 s)` to `(3.81 Hz, 16.0 s)`.
2. Removal of the average GBT bandpass and injection of the average `pks_unlabeled` bandpass from `artifacts/eda_profile.json`.
3. PSD-complemented, rank-matched `log2(Gamma)` noise tuned to match PKS's median MAD (`~15.2`) and low lag-1 pixel autocorrelation.
4. Synthetic inter-panel gain jumps, extra dropped rows, and negative receiver glitches.

### 3.5 Domain-Augmented LightGBM Ensemble (`src/train_lgbm_v2.py`)
- **In-fold domain augmentation**: Each fold trains on GBT (`X_tr_v2[tr_idx]`) **plus** the Disguised-GBT v2 counterpart of that fold's training `real` cadences (`X_sim_v2[tr_real_pos]`, weight `1.2`). Validation folds never enter training.
- **Prior-balanced weights**: Downweights `injected_eti` (`0.05`) and `injected_trap` (`0.50`) so synthetic ETI additions improve decision boundaries without inflating the ETI prior on Phase 2.
- **Ensemble & Guarded Calibration**: Averages 3 deterministic LightGBM configurations (`lgb_l47`, `lgb_l31`, `lgb_l40_col045`, `deterministic=True`, `force_col_wise=True`) across 5 folds (`15` models total). Nested out-of-fold coordinate ascent calibrates Phase 1 multipliers on GBT OOF and Phase 2 multipliers on Disguised-GBT v2 OOF with `max_pks_eti_mult=0.90`, enforcing `P2_ETI_RATE_GUARD < 0.10` across all `6,208` `p2_test` rows as a conservative proxy for the hidden ungraded-subset guard.

---

## 4. Validation Results

All results below are measured on **5-fold CV** (`12,599` `real` Phase 1 cadences and their `disguised_v2` proxies) from [`artifacts/v2_lgbm_experiments.json`](artifacts/v2_lgbm_experiments.json) and [`artifacts/baseline_metrics.json`](artifacts/baseline_metrics.json). All `v1` and `v2` rows use the leak-free parent-grouped split:

| Model / Experiment | P1 OOF Macro-F1 (cal / raw) | P1 ETI F1 (Rec / Prec / FPR) | Disguised-GBT v2 Macro-F1 (cal / raw) | Disguised-GBT v2 ETI F1 (Rec / Prec / FPR) | `p2_test` ETI Rate | `pks_unlabeled` ETI Rate |
|---|---|---|---|---|---|---|
| `starter_baseline_lgbm` *(real-only 5-fold)* | `0.6369` | `0.1302` (`0.3582` / `0.0795` / `0.1133`) | — | — | `0.0287` *(5,910 / 6,208 predicted `pulsar`)* | — |
| `v1_leakfree_parent_grouped` (`142` feats) | `0.8503` / `0.8471` | `0.7970` (`0.8030` / `0.7912` / `0.0058`) | `0.6204` / `0.6264` | `0.5734` (`0.4955` / `0.6803` / `0.0064`) | `0.0971` (raw `0.1084`) | `0.0262` |
| `v2_leakfree_parent_grouped_all` (`147` feats) | `0.8559` / `0.8534` | `0.7630` (`0.7642` / `0.7619` / `0.0065`) | `0.6380` / `0.6395` | `0.5564` (`0.5373` / `0.5769` / `0.0108`) | `0.1063` *(fails guard)* | `0.0302` |
| `v2_leakfree_real_only` (`147` feats) | `0.8545` / `0.8542` | `0.7743` (`0.7731` / `0.7754` / `0.0061`) | `0.6335` / `0.6388` | `0.5476` (`0.5493` / `0.5460` / `0.0125`) | `0.0920` (raw `0.0786`) | `0.0292` |
| **`v2_gbt_sim_ensemble`** *(final, 15 models)* | **`0.8637`** / `0.8619` | `0.7892` (`0.7881` / `0.7904` / `0.0057`) | **`0.7467`** / `0.7491` | **`0.5948`** (`0.5104` / `0.7125` / `0.0056`) | **`0.0868`** (raw `0.0888`) | **`0.0244`** |

### Per-Class F1 (`v2_gbt_sim_ensemble`)
- **Phase 1 Real OOF (`accuracy=0.8778`)**: `pulsar` `0.9779`, `frb` `0.9434`, `noise` `0.9132`, `rfi_persistent` `0.8852`, `satellite_pass` `0.8603`, `rfi_intermittent` `0.8511`, `radar_chirp` `0.8406`, `eti_candidate` `0.7892`, `scintillating_star` `0.7127`.
- **Disguised-GBT v2 Proxy (`accuracy=0.7726`)**: `pulsar` `0.8998`, `frb` `0.8917`, `noise` `0.8200`, `rfi_persistent` `0.8126`, `rfi_intermittent` `0.7418`, `satellite_pass` `0.7261`, `radar_chirp` `0.6544`, `eti_candidate` `0.5948`, `scintillating_star` `0.5790`.

### Adversarial Domain-Shift Diagnostics (3-Fold LightGBM AUC)
- `gbt_vs_gbt_test`: `0.4946` (v1) $\to$ `0.4915` (v2) — Phase 1 train/test are indistinguishable.
- `gbt_vs_pks_unlab`: `1.0000` (v1) $\to$ `0.9777` (v2) — eliminates v1 pixel-grid drift-rate leakage (`wide_best_abs_d_hz_max`).
- `disguised_v2_vs_pks_unlab`: `0.9750` (v1) $\to$ `0.9770` (v2).
- `pks_unlab_vs_p2_test`: `0.6159` (v1) $\to$ `0.6059` (v2).

---

## 5. Reproducibility

### 5.1 Environment Setup
Create a virtual environment and install dependencies (Python 3.10+ recommended; `joblib` is installed as a transitive dependency of `scikit-learn`):
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows CMD: .venv\Scripts\activate.bat
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> Note: `requirements.txt` covers the core pipeline runtime dependencies (`numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `matplotlib`, plus `joblib` transitively via `scikit-learn`). To interactively re-execute `notebooks/eda.ipynb`, also install Jupyter/notebook tooling separately (e.g., `pip install jupyter ipykernel`).

Place the competition dataset under `data/`:
- `data/phase1/{train_cadences.npy, train_meta.csv, test_cadences.npy, test_meta.csv, sample_submission.csv}`
- `data/phase2/{test_cadences.npy, test_meta.csv, pks_unlabeled_cadences.npy, pks_unlabeled_meta.csv, sample_submission.csv}`

### 5.2 Extract and Cache v2 Features
Extracts and caches `p1_train_v2`, `p1_test_v2`, `p2_test_v2`, `p2_unlab_v2`, and `p1_real_disguised_v2` in `artifacts/cache/`:
```bash
python -m src.build_features_v2
```
> Note: `src/build_features_v2.py` (via `src.pks_sim.disguise_gbt_as_pks_v2`) requires `artifacts/eda_profile.json`. This file is committed in the repository for git clones; if rebuilding from raw `data/` without the committed profile, run `python -m src.eda` first.

### 5.3 Train Ensemble, Save Bundle, and Generate Submissions
Trains the 15-model v2 ensemble, verifies `P2_ETI_RATE_GUARD < 0.10` and `validate_submission`, saves `artifacts/v2_lgbm_ensemble.joblib` (with reload parity verification), updates `artifacts/v2_lgbm_experiments.json`, and writes both submission CSVs:
```bash
python -m src.train_lgbm_v2
```
> Note: By default, `src.train_lgbm_v2` reuses the 4 baseline comparison entries from `artifacts/v2_lgbm_experiments.json` when present. To recompute the v1 vs v2 baseline comparison from scratch, run `python -m src.build_features` first and call `main(rerun_baseline_comparison=True)`.

### 5.4 Generate & Validate Submissions from Saved Model Bundle
If `artifacts/v2_lgbm_ensemble.joblib` and `artifacts/cache/{p1_test_v2,p2_test_v2}.npy` already exist, submissions can be regenerated and validated without retraining (single-line command compatible with Windows CMD, PowerShell, and bash):
```bash
python -c "import joblib, pandas as pd; from src.config import LABELS, P2_ETI_RATE_GUARD, SUBMISSIONS_DIR; from src.data import load_phase1, load_phase2, validate_submission; from src.train_lgbm import load_cached_features; from src.train_lgbm_v2 import predict_from_saved_ensemble; b = joblib.load('artifacts/v2_lgbm_ensemble.joblib'); _, _, _, m1 = load_phase1(); _, m2, _, _ = load_phase2(); x1, c1 = load_cached_features('p1_test_v2'); x2, c2 = load_cached_features('p2_test_v2'); assert c1 == b['metadata']['feature_columns'] == c2; s1 = pd.DataFrame({'id': m1['id'], 'label': [LABELS[i] for i in predict_from_saved_ensemble(b, x1, 'p1')]}); s2 = pd.DataFrame({'id': m2['id'], 'label': [LABELS[i] for i in predict_from_saved_ensemble(b, x2, 'p2')]}); validate_submission(s1, m1, 'phase1_submission'); validate_submission(s2, m2, 'phase2_submission'); assert (s2['label'] == 'eti_candidate').mean() < P2_ETI_RATE_GUARD; SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True); s1.to_csv(SUBMISSIONS_DIR / 'phase1_submission.csv', index=False); s2.to_csv(SUBMISSIONS_DIR / 'phase2_submission.csv', index=False)"
```

---

## 6. Submission Format

Two separate CSV files are written to `submissions/`, matching `sample_submission.csv` with exact `id,label` columns, no index column, unique IDs, and valid class labels:
- **`submissions/phase1_submission.csv`**: `2,701` rows (`75` `eti_candidate` predictions, `2.78%`).
- **`submissions/phase2_submission.csv`**: `6,208` rows (`539` `eti_candidate` predictions, `8.68%`, satisfying the `< 10%` guard).

---

## 7. Project Structure

```text
Signal_Hunters_Starter/
├── PROBLEM_STATEMENT.md              # Competition rules, data spec, and evaluation criteria
├── README.md                         # Project documentation
├── requirements.txt                  # Python package requirements
├── artifacts/
│   ├── eda_profile.json              # Domain statistics & GBT/PKS bandpass curves
│   ├── baseline_metrics.json         # Starter baseline OOF and Phase 2 metrics
│   ├── v1_lgbm_experiments.json      # v1 LightGBM experiment results
│   ├── v2_lgbm_experiments.json      # v1 vs v2 leak-free CV, adversarial AUCs & ensemble metadata
│   ├── v2_lgbm_ensemble.joblib       # (gitignored) Saved 15-model LightGBM bundle & multipliers
│   └── cache/                        # (gitignored) Cached v1/v2 feature matrices & parent map
├── data/                             # (gitignored) Competition Phase 1 & Phase 2 datasets
├── notebooks/
│   └── eda.ipynb                     # Executed EDA notebook (9 labels, 4 origins, GBT vs PKS plots)
├── src/
│   ├── config.py                     # Paths, seed, class labels, priority order, telescope params
│   ├── data.py                       # Data loaders, parent-real mapper, parent-grouped CV, submission validator
│   ├── eda.py                        # Domain profiling and bandpass extraction
│   ├── preprocess.py                 # Missing-row masking, bandpass removal, MAD scaling, ch64 handling
│   ├── pks_sim.py                    # GBT-to-PKS simulators (v1 and v2 with PSD/Gamma noise matching)
│   ├── features.py / build_features.py       # v1 feature extractor and cache builder
│   ├── features_v2.py / build_features_v2.py # v2 physical-grid feature extractor and cache builder
│   ├── baseline.py / train_lgbm.py           # Starter baseline and v1 LightGBM experiments
│   ├── train_lgbm_v2.py              # v1 vs v2 comparison, domain-augmented v2 ensemble & submission writer
│   └── metrics.py                    # Macro-F1, ETI metrics, and classification reports
├── starter/
│   └── starter.ipynb                 # Original unmodified competition starter notebook
└── submissions/                      # (gitignored) Final Phase 1 and Phase 2 submission CSVs
```

---

## 8. Limitations & Known Weaknesses

1. **`scintillating_star` performance (measured):** `scintillating_star` has the lowest F1 in both Phase 1 OOF (`F1=0.7127`, `recall=0.6078`, `precision=0.8614`, `support=1,002`) and Disguised-GBT v2 (`F1=0.5790`, `recall=0.5010`, `precision=0.6858`). Faint broadband patchy brightening is difficult to separate from receiver noise and `pulsar` bursts, especially after PKS noise inflation.
2. **ETI recall under PKS simulation (measured):** On Disguised-GBT v2, ETI precision is `0.7125` (`FPR=0.0056`), while recall drops from `0.7881` (Phase 1 GBT) to `0.5104` (`F1=0.5948`). This reflects SNR loss under PKS resampling/noise plus the conservative `max_pks_eti_mult=0.90` calibration cap chosen to preserve margin below the 10% Phase 2 guard.
3. **Residual PKS domain shift & simulator gap (measured vs hypothesized):**
   - *Measured:* Adversarial AUC remains high between `gbt` and `pks_unlabeled` (`0.9777`) and between `disguised_v2` and `pks_unlabeled` (`0.9770`). On a 1,000-cadence diagnostic sample, `pks_unlabeled` showed higher normalized per-row mean std (`0.3259`, `p2_test` `0.3196`) than `disguised_v2` (`0.1875`), and median `dd_off_max` was higher in `pks_unlabeled` (`3.530`) than in `disguised_v2` (`2.745`).
   - *Simulator assumption:* `disguise_gbt_as_pks_v2` models PKS as bilinearly resampled GBT plus pixel-level `log2(Gamma)` noise and static bandpass replacement, without explicitly injecting extra per-row broadband jitter; therefore `disguised_v2` is a synthetic proxy rather than true labelled PKS ground truth.
   - *Hypothesis:* Unmodeled PKS broadband row-level fluctuations and integer pixel-shift discretization at PKS resolution (`0.238 Hz/s` per pixel step vs `0.153 Hz/s` on GBT) likely drive much of the remaining domain separability and cross-domain degradation.

---

Data is derived from public variants of freely usable SETI material. Non-commercial use only; please do not redistribute the dataset.
