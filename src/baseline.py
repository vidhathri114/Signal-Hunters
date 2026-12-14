"""Reproduce and evaluate the starter.ipynb baseline on 5-fold real-only CV."""

import json
import time
import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, LABELS, LABEL_TO_IDX, SEED
from src.data import load_phase1, load_phase2, make_real_cv_folds
from src.metrics import compute_eti_metrics, compute_macro_f1, format_report

DRIFTS = np.arange(-8, 8.01, 0.5)
T_STEPS = np.arange(16)

# Precompute starter line-search lookup tables (mathematically identical to starter.ipynb)
_RAW_IDX = np.arange(128)[None, None, :] + np.round(DRIFTS[:, None, None] * T_STEPS[None, :, None]).astype(int)
_OK_MASK = (_RAW_IDX >= 0) & (_RAW_IDX < 128)
_CLIP_IDX = np.clip(_RAW_IDX, 0, 127)
_DENOM = np.maximum(_OK_MASK.sum(axis=1), 1)  # (33, 128)


_SHIFTS = np.round(DRIFTS[:, None] * T_STEPS[None, :]).astype(int)  # (33, 16)
_PAD_MARGIN = int(np.abs(_SHIFTS).max()) + 1


def starter_clean_batch(X_batch: np.ndarray) -> np.ndarray:
    """Bit-for-bit equivalent of starter.ipynb clean() over a batch (B, 6, 16, 128)."""
    c = X_batch.astype(np.float32)
    c[c == 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        c = c - np.nanmedian(c, axis=2, keepdims=True)
        c = c - np.nanmedian(c, axis=3, keepdims=True)
    return np.nan_to_num(c)


def extract_starter_features(X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    """Extract starter features for an entire cadence array using zero-copy slicing."""
    n = len(X)
    feats = np.empty((n, 46), dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        cb = starter_clean_batch(X[start:end])  # (B, 6, 16, 128)
        b = end - start
        flat = cb.reshape(b * 6, 16, 128)

        pad = np.pad(flat, ((0, 0), (0, 0), (_PAD_MARGIN, _PAD_MARGIN)), mode="constant", constant_values=0.0)
        s = np.empty((b * 6, len(DRIFTS), 128), dtype=np.float32)
        acc = np.empty((b * 6, 128), dtype=np.float32)
        for d in range(len(DRIFTS)):
            acc.fill(0.0)
            for t in range(16):
                st = _PAD_MARGIN + int(_SHIFTS[d, t])
                acc += pad[:, t, st : st + 128]
            s[:, d, :] = acc / _DENOM[d][None, :]

        s_flat = s.reshape(b * 6, -1)
        argmax_idx = np.argmax(s_flat, axis=1)
        best = s_flat[np.arange(b * 6), argmax_idx]
        d_idx = argmax_idx // 128
        ch_idx = argmax_idx % 128
        best_d = DRIFTS[d_idx].astype(np.float32)
        best_ch = ch_idx.astype(np.float32)

        rowsum = flat.mean(axis=2)  # (B*6, 16)
        c_std = flat.std(axis=(1, 2))
        rowmax = np.abs(rowsum).max(axis=1)
        c_max = flat.max(axis=(1, 2))
        frac3 = (flat > 3.0 * c_std[:, None, None]).mean(axis=(1, 2))

        P = np.stack([best, best_d, best_ch, c_std, rowmax, c_max, frac3], axis=1).reshape(b, 6, 7)
        on = P[:, 0::2, :]
        off = P[:, 1::2, :]
        extra = np.stack(
            [
                on[:, :, 0].min(axis=1) - off[:, :, 0].max(axis=1),
                on[:, :, 1].std(axis=1),
                np.abs(on[:, :, 1]).mean(axis=1),
                on[:, :, 0].mean(axis=1) / (off[:, :, 0].mean(axis=1) + 1e-6),
            ],
            axis=1,
        )
        feats[start:end] = np.concatenate([P.reshape(b, 42), extra], axis=1)
    return feats


def run_baseline():
    t0 = time.time()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    X_tr, m_tr, X_te, m_te = load_phase1()
    X_p2, m_p2, _, _ = load_phase2()

    print("Extracting starter features for Phase 1 train...")
    F_tr = extract_starter_features(X_tr)
    print(f"F_tr shape: {F_tr.shape} ({time.time() - t0:.1f}s)")

    y_tr = m_tr["label"].map(LABEL_TO_IDX).to_numpy()
    folds = make_real_cv_folds(m_tr)

    oof_probs = np.zeros((len(m_tr), len(LABELS)), dtype=np.float32)
    val_indices = np.concatenate([va for _, va in folds])

    fold_scores = []
    for fold_id, (tr_idx, va_idx) in enumerate(folds):
        clf = lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            class_weight="balanced",
            random_state=SEED + fold_id,
            n_jobs=-1,
            verbose=-1,
        )
        clf.fit(F_tr[tr_idx], y_tr[tr_idx])
        probs = clf.predict_proba(F_tr[va_idx])
        oof_probs[va_idx] = probs
        pred = probs.argmax(axis=1)
        f1 = compute_macro_f1(y_tr[va_idx], pred)
        fold_scores.append(f1)
        print(f"Fold {fold_id}: real macro-F1 = {f1:.4f}")

    oof_pred = oof_probs[val_indices].argmax(axis=1)
    y_val = y_tr[val_indices]
    overall_f1 = compute_macro_f1(y_val, oof_pred)
    eti_stats = compute_eti_metrics(y_val, oof_pred)

    print(f"\n=== Starter Baseline OOF (real only, n={len(val_indices)}) ===")
    print(f"OOF macro-F1: {overall_f1:.4f} (mean fold: {np.mean(fold_scores):.4f} +/- {np.std(fold_scores):.4f})")
    print(f"OOF ETI metrics: {eti_stats}")
    print(format_report(y_val, oof_pred))

    # Full fit to check Phase 2 baseline ETI rate
    full_clf = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    full_clf.fit(F_tr, y_tr)
    print("Extracting starter features for Phase 2 test...")
    F_p2 = extract_starter_features(X_p2)
    p2_pred = full_clf.predict(F_p2)
    p2_eti_rate = float((p2_pred == LABEL_TO_IDX["eti_candidate"]).mean())
    p2_dist = {LABELS[i]: int((p2_pred == i).sum()) for i in range(len(LABELS))}
    print(f"Phase 2 baseline ETI prediction rate: {p2_eti_rate:.4f}")
    print(f"Phase 2 baseline class counts: {p2_dist}")

    summary = {
        "model": "starter_baseline_lgbm",
        "seed": SEED,
        "oof_macro_f1": overall_f1,
        "fold_macro_f1": fold_scores,
        "oof_eti_metrics": eti_stats,
        "phase2_eti_rate": p2_eti_rate,
        "phase2_pred_counts": p2_dist,
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(ARTIFACTS_DIR / "baseline_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    run_baseline()
