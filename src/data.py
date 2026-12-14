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


def compute_parent_real_map(X_tr: np.ndarray, m_tr: pd.DataFrame) -> np.ndarray:
    """Match every Phase 1 training cadence to its parent `real` cadence index.

    Accounts for both direct and frequency-mirrored (`[:, :, :, ::-1]`)
    `instrument_variant` rows as well as `injected_eti` and `injected_trap`
    children derived from `real` cadences.
    Returns an int32 array `parent_idx` of length `len(m_tr)` mapping each row
    to the corresponding row index in `m_tr` where `origin == 'real'`.
    """
    from src.preprocess import preprocess_batch

    real_mask = (m_tr["origin"] == "real").to_numpy()
    real_idx = np.where(real_mask)[0]
    non_real_idx = np.where(~real_mask)[0]

    def _clean_l2(indices: np.ndarray, mirrored: bool = False) -> np.ndarray:
        out = np.empty((len(indices), 6 * 16 * 128), dtype=np.float32)
        for s in range(0, len(indices), 512):
            sub = indices[s : s + 512]
            zc = preprocess_batch(np.array(X_tr[sub]))["z_chan"]
            if mirrored:
                zc = zc[:, :, :, ::-1]
            v = zc.reshape(len(sub), -1)
            out[s : s + 512] = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
        return out

    v_real = _clean_l2(real_idx, mirrored=False)
    v_nr = _clean_l2(non_real_idx, mirrored=False)
    v_nr_flip = _clean_l2(non_real_idx, mirrored=True)

    parent_idx = np.empty(len(m_tr), dtype=np.int32)
    parent_idx[real_idx] = real_idx

    for s in range(0, len(non_real_idx), 512):
        e = min(s + 512, len(non_real_idx))
        sim_d = v_nr[s:e] @ v_real.T
        sim_f = v_nr_flip[s:e] @ v_real.T
        max_d, pos_d = sim_d.max(axis=1), sim_d.argmax(axis=1)
        max_f, pos_f = sim_f.max(axis=1), sim_f.argmax(axis=1)
        best_real_pos = np.where(max_f > max_d, pos_f, pos_d)
        parent_idx[non_real_idx[s:e]] = real_idx[best_real_pos]

    return parent_idx


def make_parent_grouped_cv_folds(
    m_tr: pd.DataFrame,
    parent_idx: np.ndarray,
    allowed_origins: list[str] | tuple[str, ...] | None = None,
    n_splits: int = N_FOLDS,
    seed: int = SEED,
):
    """Create leak-free stratified K-fold splits grouped by parent `real` cadence.

    Validation indices strictly contain `origin == 'real'` rows. Training indices
    contain only rows (from `allowed_origins`, default all origins) whose parent
    `real` cadence belongs to the training split — preventing any `instrument_variant`
    or `injected_*` child of a validation cadence from appearing in training.
    """
    real_mask = (m_tr["origin"] == "real").to_numpy()
    real_idx = np.where(real_mask)[0]
    y_real = m_tr.loc[real_idx, "label"].map(LABEL_TO_IDX).to_numpy()

    if allowed_origins is None:
        allow_mask = np.ones(len(m_tr), dtype=bool)
    else:
        allow_mask = m_tr["origin"].isin(allowed_origins).to_numpy()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for tr_pos, va_pos in skf.split(real_idx, y_real):
        va_idx = np.sort(real_idx[va_pos])
        tr_real_set = np.zeros(len(m_tr), dtype=bool)
        tr_real_set[real_idx[tr_pos]] = True
        tr_mask = allow_mask & tr_real_set[parent_idx]
        tr_idx = np.where(tr_mask)[0]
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
