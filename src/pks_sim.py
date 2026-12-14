"""Synthetic GBT-to-PKS domain-shift simulator for Phase 2 proxy validation."""

import json
import warnings
import numpy as np
import pandas as pd
from scipy.ndimage import affine_transform

from src.config import ARTIFACTS_DIR, SEED


def _load_bp_curves():
    eda_path = ARTIFACTS_DIR / "eda_profile.json"
    with open(eda_path, "r") as f:
        eda = json.load(f)
    gbt_bp = np.array(eda["domains"]["gbt_train_real"]["bp_curve_128"], dtype=np.float32)
    pks_bp = np.array(eda["domains"]["pks_unlabeled"]["bp_curve_128"], dtype=np.float32)
    return gbt_bp, pks_bp


def disguise_gbt_as_pks(
    X: np.ndarray,
    meta: pd.DataFrame,
    seed: int = SEED,
    resample_axes: bool = True,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Transform GBT cadences into PKS-like cadences for Phase 2 proxy validation.

    Applies:
    1. Optional time/frequency axis resampling from GBT (18.25s, 2.79Hz) to PKS (16.0s, 3.81Hz).
    2. Removal of GBT bandpass + centre-channel spike; injection of PKS tilted/rippled bandpass.
    3. Additional receiver noise (matching PKS MAD ~15.2 vs GBT ~11.3).
    4. Larger panel-to-panel gain offsets (matching PKS panel jump std ~2.41).
    5. Additional dropped rows (0) and negative glitches matching pks_unlabeled rates.
    """
    rng = np.random.default_rng(seed)
    gbt_bp, pks_bp = _load_bp_curves()
    # Subtract GBT mean baseline and interpolate ch 64 cleanly on GBT curve
    gbt_bp_clean = gbt_bp.copy()
    gbt_bp_clean[64] = 0.5 * (gbt_bp[63] + gbt_bp[65])

    out = np.empty_like(X, dtype=np.uint8)
    n = len(X)

    # Time/frequency scaling factors around panel center
    t_scale = 16.0 / 18.25      # 0.8767 -> narrower time coverage per step in PKS
    f_scale = 3.81 / 2.79       # 1.3656 -> wider channel width in PKS

    for i in range(n):
        cad = X[i].astype(np.float32)
        orig_zero = cad == 0

        # Replace dropped cells temporarily with local panel median before resampling
        cad_nan = np.where(orig_zero, np.nan, cad)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            p_med = np.nanmedian(cad_nan, axis=(1, 2), keepdims=True)
        cad_filled = np.where(orig_zero, p_med, cad)

        # Remove GBT bandpass (including ch 64 spike!)
        cad_nobp = cad_filled - gbt_bp[None, None, :]

        if resample_axes:
            # Resample each panel from GBT grid to PKS grid around (t=7.5, f=63.5)
            # In PKS, 1 pixel step covers f_scale GBT channels and t_scale GBT time steps
            res = np.empty_like(cad_nobp)
            mat = np.array([[t_scale, 0.0], [0.0, f_scale]], dtype=np.float32)
            offset = np.array([7.5 * (1.0 - t_scale), 63.5 * (1.0 - f_scale)], dtype=np.float32)
            for p in range(6):
                res[p] = affine_transform(
                    cad_nobp[p],
                    mat,
                    offset=offset,
                    order=1,
                    mode="nearest",
                )
            cad_nobp = res

        # Add receiver noise so MAD increases from ~11.3 to ~15.2 (sigma_extra ~ 10.16)
        # Note: bilinear interpolation slightly smooths noise if resample_axes=True, so measure/compensate
        sigma_extra = 14.2 if resample_axes else 10.2
        cad_noisy = cad_nobp + rng.normal(0.0, sigma_extra, size=cad_nobp.shape).astype(np.float32)

        # Add PKS-level panel gain jumps (extra ~2.0 std across panels)
        cad_noisy += rng.normal(0.0, 2.0, size=(6, 1, 1)).astype(np.float32)

        # Add PKS tilted/rippled bandpass (centered around 0 offset relative to pks_bp)
        cad_pks = cad_noisy + pks_bp[None, None, :]

        # Re-apply original dropped rows and inject extra dropped rows to match PKS ~0.35/cadence
        drop_mask = orig_zero.copy()
        n_extra_drops = rng.choice([0, 1, 2], p=[0.80, 0.18, 0.02])
        for _ in range(n_extra_drops):
            p_d = int(rng.integers(0, 6))
            r_d = int(rng.integers(0, 16))
            drop_mask[p_d, r_d, :] = True

        # Inject sparse negative glitches (~0.00038 rate)
        neg_glitch = rng.random(cad_pks.shape) < 0.00038
        cad_pks = np.where(neg_glitch, cad_pks - rng.uniform(75.0, 95.0, size=cad_pks.shape), cad_pks)

        cad_uint8 = np.clip(np.round(cad_pks), 1, 255).astype(np.uint8)
        cad_uint8[drop_mask] = 0
        out[i] = cad_uint8

    out_meta = meta.copy()
    out_meta["telescope"] = "PKS"
    out_meta["channel_width_hz"] = 3.81
    out_meta["tsamp_s"] = 16.0
    return out, out_meta


if __name__ == "__main__":
    from src.data import load_phase1
    from src.eda import compute_domain_profile

    X_tr, m_tr, _, _ = load_phase1()
    real_idx = np.where(m_tr["origin"].to_numpy() == "real")[0][:1000]
    X_sim, m_sim = disguise_gbt_as_pks(X_tr[real_idx], m_tr.iloc[real_idx].reset_index(drop=True))
    prof = compute_domain_profile(X_sim, max_n=1000)
    print(
        f"disguised_gbt: mad_q={prof['mad_quantiles']}, jump_q={prof['panel_jump_quantiles']}, "
        f"row_drops={prof['row_drops_hist']}, z>5={prof['z_gt_5_rate']:.5f}, z<-5={prof['z_lt_neg5_rate']:.5f}"
    )
