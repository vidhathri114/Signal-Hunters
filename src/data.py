"""Data loading, fold generation, and submission verification utilities."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import DATA_DIR, LABELS, LABEL_TO_IDX, N_FOLDS, SEED


def load_phase1():
    """Load Phase 1 memory-mapped cadences and metadata."""
    X_tr = np.load(DATA_DIR / "phase1/train_cadences.npy", mmap_mode="r")
    m_tr = pd.read_csv(DATA_DIR / "phase1/train_meta.csv")
    X_te = np.load(DATA_DIR / "phase1/test_cadences.npy", mmap_mode="r")
    m_te = pd.read_csv(DATA_DIR / "phase1/test_meta.csv")
    return X_tr, m_tr, X_te, m_te


def load_phase2():
    """Load Phase 2 memory-mapped cadences and metadata."""
    X_te = np.load(DATA_DIR / "phase2/test_cadences.npy", mmap_mode="r")
    m_te = pd.read_csv(DATA_DIR / "phase2/test_meta.csv")
    X_unlab = np.load(DATA_DIR / "phase2/pks_unlabeled_cadences.npy", mmap_mode="r")
    m_unlab = pd.read_csv(DATA_DIR / "phase2/pks_unlabeled_meta.csv")
    return X_te, m_te, X_unlab, m_unlab


def make_real_cv_folds(m_tr: pd.DataFrame, n_splits: int = N_FOLDS, seed: int = SEED):
    """Create stratified K-fold splits strictly on `origin == 'real'` rows.

    Returns a list of (train_indices, val_indices) over `m_tr`, where all
    non-real rows (instrument_variant, injected_eti, injected_trap) are placed
    exclusively in training folds.
    """
    real_mask = (m_tr["origin"] == "real").to_numpy()
    real_idx = np.where(real_mask)[0]
    non_real_idx = np.where(~real_mask)[0]
    y_real = m_tr.loc[real_idx, "label"].map(LABEL_TO_IDX).to_numpy()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for tr_pos, va_pos in skf.split(real_idx, y_real):
        tr_idx = np.sort(np.concatenate([real_idx[tr_pos], non_real_idx]))
        va_idx = np.sort(real_idx[va_pos])
        folds.append((tr_idx, va_idx))
    return folds


def validate_submission(sub: pd.DataFrame, meta: pd.DataFrame, name: str = "submission"):
    """Run official submission format assertions."""
    assert list(sub.columns) == ["id", "label"], f"{name}: invalid columns {list(sub.columns)}"
    assert len(sub) == len(meta), f"{name}: row count {len(sub)} != {len(meta)}"
    assert sub["id"].is_unique, f"{name}: duplicate ids found"
    assert set(sub["id"]) == set(meta["id"]), f"{name}: id mismatch with metadata"
    assert sub["label"].isin(LABELS).all(), f"{name}: invalid label values found"
    return True
