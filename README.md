# Signal Hunters: data and starter

Read `Perihelion_Signal_Hunters_PS.pdf` first. `PROBLEM_STATEMENT.md` has the same rules as plain text.

```
Signal_Hunters_Starter/
├── Perihelion_Signal_Hunters_PS.pdf
├── PROBLEM_STATEMENT.md
├── data/
│   ├── phase1/   train (22,898, labelled) + test (2,701)       GBT
│   └── phase2/   test (6,208) + pks_unlabeled (5,000)          PKS, no labels
└── starter/
    └── starter.ipynb   load → plot → simple features → LightGBM → both submission files
```

## Getting started

- **Laptop:** `pip install numpy pandas matplotlib scikit-learn lightgbm jupyter`, then open `starter/starter.ipynb`. It expects the data at `../data`.
- **Colab:** upload `data/` to your Drive, mount it, and set `DATA` in the first cell to that folder.

The notebook writes `submission_phase1.csv` and `submission_phase2.csv` and checks their format. It is a baseline to get you moving, not a strong model.

Data is derived from public variants of freely usable SETI material. Non-commercial use only. Please don't redistribute it.
