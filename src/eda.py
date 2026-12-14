"""Exploratory analysis of Phase 1 (GBT) vs Phase 2 (PKS) domain shift and traps."""

import json
import warnings
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, DATA_DIR, LABELS
from src.data import load_phase1, load_phase2


def compute_domain_profile(X: np.ndarray, max_n: int = 4000) -> dict:
    """Measure bandpass, noise MAD, panel gain jumps, glitches, and dropped rows."""
    n = min(len(X), max_n)
    idx = np.linspace(0, len(X) - 1, n, dtype=int)
    sub = X[idx].astype(np.float32)

    mask0 = sub == 0
    sub_nan = np.where(mask0, np.nan, sub)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        bp = np.nanmedian(sub_nan, axis=2, keepdims=True)  # (N, 6, 1, 128)
        bp_curve = np.nanmedian(bp[:, :, 0, :], axis=(0, 1))  # (128,)
        c1 = sub_nan - bp
        row_off = np.nanmedian(c1, axis=3, keepdims=True)
        c2 = c1 - row_off
        p_med = np.nanmedian(sub_nan, axis=(2, 3))  # (N, 6)
        p_jump = np.nanstd(p_med, axis=1)
        med = np.nanmedian(c2, axis=(2, 3), keepdims=True)
        mad = np.nanmedian(np.abs(c2 - med), axis=(2, 3)) * 1.4826  # (N, 6)

    row_drop_per_cad = (mask0.mean(axis=3) > 0.5).sum(axis=(1, 2))
    partial_drop_rate = float(((mask0.mean(axis=3) > 0) & (mask0.mean(axis=3) <= 0.5)).mean())

    z = c2 / np.maximum(mad[:, :, None, None], 1e-3)
    return {
        "n_sampled": int(n),
        "bp_curve_128": [round(float(v), 3) for v in bp_curve],
        "mad_quantiles": [round(float(v), 3) for v in np.nanpercentile(mad, [10, 25, 50, 75, 90, 99])],
        "panel_jump_quantiles": [round(float(v), 3) for v in np.nanpercentile(p_jump, [10, 50, 90, 99])],
        "row_drops_hist": {int(k): int((row_drop_per_cad == k).sum()) for k in range(int(row_drop_per_cad.max()) + 1)},
        "partial_row_drop_rate": partial_drop_rate,
        "z_gt_5_rate": float(np.nanmean(z > 5)),
        "z_lt_neg5_rate": float(np.nanmean(z < -5)),
        "raw_zero_rate": float(mask0.mean()),
        "raw_255_rate": float((sub == 255).mean()),
    }


def run_eda():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    X_tr, m_tr, X_te, m_te = load_phase1()
    X_p2, m_p2, X_unlab, m_unlab = load_phase2()

    profile = {
        "phase1_train_real_count": int((m_tr["origin"] == "real").sum()),
        "phase1_origin_counts": m_tr["origin"].value_counts().to_dict(),
        "phase1_real_label_counts": m_tr.loc[m_tr["origin"] == "real", "label"].value_counts().to_dict(),
        "phase1_all_label_counts": m_tr["label"].value_counts().to_dict(),
        "domains": {
            "gbt_train_real": compute_domain_profile(X_tr[m_tr["origin"].to_numpy() == "real"]),
            "gbt_train_iv": compute_domain_profile(X_tr[m_tr["origin"].to_numpy() == "instrument_variant"]),
            "gbt_test": compute_domain_profile(X_te),
            "pks_unlabeled": compute_domain_profile(X_unlab),
            "pks_test": compute_domain_profile(X_p2),
        },
    }

    with open(ARTIFACTS_DIR / "eda_profile.json", "w") as f:
        json.dump(profile, f, indent=2)

    for k, v in profile["domains"].items():
        print(
            f"{k}: mad_q={v['mad_quantiles']}, jump_q={v['panel_jump_quantiles']}, "
            f"row_drops={v['row_drops_hist']}, z>5={v['z_gt_5_rate']:.5f}, z<-5={v['z_lt_neg5_rate']:.5f}, "
            f"255_rate={v['raw_255_rate']:.5f}"
        )


if __name__ == "__main__":
    run_eda()
