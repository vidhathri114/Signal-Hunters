# Signal Hunters 🛸

**APC event · a one-week, two-phase challenge**
**Phase 1: days 1–3 · Phase 2: days 4–7**

---

## 1. The story

Radio telescopes point at nearby stars and record the radio sky in very narrow frequency
channels. Nature does not make radio signals only a few hertz wide. Technology does. A narrow
tone that slowly **drifts** in frequency, because its transmitter sits on a rotating, orbiting
planet, is what a search for extraterrestrial intelligence (SETI) looks for.

The problem: **Earth is loud.** Phones, satellites, radar and the telescope's own electronics
produce thousands of narrow, drifting signals. So astronomers use the **ON/OFF cadence**: the
telescope looks at the star (**ON**), then at empty sky nearby (**OFF**), and repeats ON, OFF,
ON, OFF, ON, OFF. A signal from the star appears **only in ON**. Interference from Earth shows
up whether the telescope points at the star or not.

This challenge has two phases:
- **Phase 1** asks you to classify cadences from one telescope.
- **Phase 2** moves you to **a different telescope**, where you have no labels. You have to
  carry your model across.

---

## 2. The task (both phases)

Each sample is one cadence: **6 spectrograms** (16 time steps × 128 frequency channels) in the
fixed order **ON, OFF, ON, OFF, ON, OFF**. Predict **one of 9 labels**:

| Label | What it is | What it looks like |
|---|---|---|
| `eti_candidate` 👽 | A narrowband signal from the target star | A thin **drifting** line in **all three ON panels and no OFF panel**, and the three ON detections lie **on one straight track through global time** (including the slew gaps) |
| `rfi_persistent` | Interference that never goes away | A narrow line (usually not drifting) in **every** panel. It may fade in one panel |
| `rfi_intermittent` | Interference that comes and goes | Lines in **some** panels. The traps: ON lines **and** an OFF line; ON-only lines that **do not connect** into one track (even with the same drift rate); ON-only lines with **zero drift** |
| `satellite_pass` | A satellite crossing the beam | A bright, **steeply** drifting (sometimes curved) line in one or two consecutive panels |
| `pulsar` | A spinning neutron star | Repeating **broadband dispersed** pulses (curved sweeps), ON panels only |
| `frb` | A fast radio burst | **One** dispersed broadband sweep in **one** ON panel |
| `radar_chirp` | Radar | Steep sweeps that **repeat** in a sawtooth pattern, in (almost) every panel |
| `scintillating_star` | A natural source twinkling through interstellar gas | Patchy brightening across many channels, ON panels only |
| `noise` | Nothing | Noise, the bandpass and instrument effects only |

**If a cadence shows more than one thing, the label is the most important one:**

`eti_candidate` › `frb` › `pulsar` › `scintillating_star` › `satellite_pass` › `radar_chirp` › `rfi_intermittent` › `rfi_persistent` › `noise`

---

## 3. Phase 1: GBT (days 1–3)

All data is from the **GBT** telescope.

| File | Rows | What's inside |
|---|---|---|
| `phase1/train_cadences.npy` | 22,898 × 6 × 16 × 128, uint8 | Training cadences |
| `phase1/train_meta.csv` | 22,898 | Metadata, **with `label` and `origin`** |
| `phase1/test_cadences.npy` | 2,701 × 6 × 16 × 128, uint8 | Test cadences |
| `phase1/test_meta.csv` | 2,701 | Metadata, no label |
| `phase1/sample_submission.csv` | 2,701 | Upload format |

The training set is **expanded**. The `origin` column tells you how each cadence was made:

| `origin` | Rows | Meaning |
|---|---|---|
| `real` | 12,599 | Real observed cadences |
| `instrument_variant` | 6,299 | A real cadence re-measured with a different bandpass and gains (sometimes mirrored in frequency). Same sources, same label |
| `injected_eti` | 2,500 | A real cadence with an ETI signal added. The background may contain anything, but ETI is top priority, so the label is always `eti_candidate` |
| `injected_trap` | 1,500 | A real cadence with an ON-only line that **breaks exactly one ETI rule** (does not connect, does not drift, or leaks into an OFF). Labelled by the priority order, `rfi_intermittent` |

All added signals were checked to be detectable and not to collide with what was already in
the cadence. **The test set contains real cadences only.** Whether and how you use the
generated rows is up to you.

**Metric:** macro-averaged F1 over the 9 labels.

---

## 4. Phase 2: PKS (days 4–7)

Now the data comes from the **PKS** telescope: a noisier receiver, a different bandpass (tilt
and ripple, **no centre-channel spike**), more dropped rows and glitches, larger gain jumps
between panels, a different channel width and time step, and a different mix of labels.
**There are no PKS labels.**

| File | Rows | What's inside |
|---|---|---|
| `phase2/test_cadences.npy` | 6,208 × 6 × 16 × 128, uint8 | Predict **all** of them |
| `phase2/test_meta.csv` | 6,208 | Metadata |
| `phase2/pks_unlabeled_cadences.npy` | 5,000 × 6 × 16 × 128, uint8 | Real PKS cadences, **no labels**, for domain adaptation |
| `phase2/pks_unlabeled_meta.csv` | 5,000 | Metadata |
| `phase2/sample_submission.csv` | 6,208 | Upload format |

**Only a hidden subset of the Phase 2 test set is graded.** It contains:
- **GBT cadences in disguise:** cadences you have never seen, from the same telescope as
  Phase 1, transformed so that they look like PKS. Their labels are exact.
- **PKS cadences whose ETI status the organisers know.**

The rest is ungraded PKS. You don't know which rows are which, so predict every row as well as
you can.

**Phase 2 scores** (all on the graded subset):

| Score | Meaning |
|---|---|
| `disguised_macroF1` | 9-class macro-F1 on the disguised GBT cadences |
| `pks_eti_recall` | Share of known-ETI PKS cadences you call `eti_candidate` |
| `pks_eti_fpr` | Share of known-non-ETI PKS cadences you call `eti_candidate` |

**Guard:** if you call `eti_candidate` on **more than 10%** of the ungraded cadences, your
Phase 2 result is void. Calling everything ETI does not pay.

---

## 5. Data format

```
value = round(24 × (log2(power) + 4))      # power = 1 (average noise) → value 96
power = 2 ** (value / 24 − 4)
```
- `0` = **no data** (a dropped time step). Treat it as missing, not as low power.
- Within a panel, rows are time (top = earlier) and columns are frequency (left = lower).

| Column | Meaning |
|---|---|
| `id` | Cadence id. Row *i* of the CSV is row *i* of the `.npy` |
| `telescope` | `GBT` or `PKS` |
| `target` | Star observed. Not useful for prediction |
| `center_freq_mhz` | Centre frequency of the window |
| `channel_width_hz` | Width of one channel (GBT 2.79 Hz, PKS 3.81 Hz) |
| `tsamp_s` | Seconds per time step (GBT 18.25 s, PKS 16.0 s) |
| `slew_gap_rows` | Time steps lost while slewing (3–6). **Panel *p*, row *r* is at global time `p × (16 + slew_gap_rows) + r`** |
| `label`, `origin` | Phase 1 train only |

```python
import numpy as np, pandas as pd
X = np.load('phase1/train_cadences.npy', mmap_mode='r')   # read from disk as needed
meta = pd.read_csv('phase1/train_meta.csv')
cad = X[0].astype(np.float32)                              # (6, 16, 128)
```
The Phase 1 training set is 281 MB as bytes. Convert to float in batches.

---

## 6. Submission

One CSV per phase, with exactly two columns and one row per test id:

```csv
id,label
P1375bb188,noise
P1502a88ce,eti_candidate
```
- Labels must be spelled exactly as in the table (lowercase, underscores).
- Every test id must appear exactly once. Files that fail these checks are rejected and get
  no score.
- **Submit your code** with each phase. Results are verified by a **sealed re-run of your
  code**, which must reproduce your predictions.

---

## 7. Rules

- Train only on the data provided. Open-source libraries and public pretrained weights are
  allowed.
- Do not use any outside labelled data. Anyone holding the Round 2 files is not eligible.
- Do not hand-label test cadences.
- Using `pks_unlabeled` and the Phase 2 test inputs without labels (for normalisation,
  self-training or domain adaptation) is allowed.
- Sharing code, predictions or labels between teams leads to disqualification.
- The organisers' decisions on verification and results are final.

---

## 8. Where to start

1. **Look at cadences.** Plot the 6 panels side by side for each label, and for each `origin`.
2. **Flatten the bandpass**: per panel, subtract each channel's median over time.
3. **Search for drifting lines**: per panel, find the straight line (start channel + drift)
   with the most power. Then check the cadence: present in ON 1/3/5, absent in OFF, and on one
   track in global time?
4. **Broadband events**: de-disperse and sum over channels for pulsars and FRBs.
5. **Phase 2**: compare PKS and GBT statistics using `pks_unlabeled`, normalise per cadence,
   and remember that drift in channels per step changes with channel width and time step.

---

**Data credit:** derived from public variants of freely usable SETI material. Use is permitted for **non-commercial** purposes only. Don't
redistribute the data or use it commercially.

**Clear skies, and good hunting.** 📡
