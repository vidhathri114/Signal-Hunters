"""Domain-invariant cadence preprocessing and missing-value handling."""

import warnings
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter


def preprocess_batch(X_batch: np.ndarray) -> dict[str, np.ndarray]:
    """Preprocess a batch of cadences (B, 6, 16, 128) into normalized views.

    Properly masks 0 (dropped time steps) as missing rather than 0 power,
    handles all-NaN dropped rows safely, and produces complementary views:
      - valid_mask: bool (B, 6, 16, 128), True where X_batch > 0
      - z_chan: per-panel channel-median & row-offset subtracted, MAD-scaled (zeroes drift=0)
      - z_smooth: smooth-bandpass & row-offset subtracted, MAD-scaled (preserves slow/zero drift)
      - z_chan_norow: per-panel channel-median subtracted, NO row-offset subtraction (preserves broadband)
      - z_smooth_norow: smooth-bandpass subtracted, NO row-offset subtraction
      - bp_res_on_minus_off: (B, 128) ON-minus-OFF bandpass residual (cancels static GBT ch64 spike)
      - bp_res_all: (B, 6, 128) smooth-bandpass residual per panel (with ch64 interpolated)
      - panel_mad: (B, 6) noise scale per panel
      - panel_med: (B, 6) raw median level per panel
    """
    raw = X_batch.astype(np.float32)
    valid_mask = raw > 0
    c = np.where(valid_mask, raw, np.nan)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        # 1. Per-panel raw median & per-channel bandpass (B, 6, 1, 128)
        panel_med = np.nanmedian(c, axis=(2, 3))  # (B, 6)
        panel_med = np.where(np.isfinite(panel_med), panel_med, 96.0)

        bp = np.nanmedian(c, axis=2, keepdims=True)  # (B, 6, 1, 128)
        # Fill any completely-NaN channel with panel median
        bp = np.where(np.isfinite(bp), bp, panel_med[:, :, None, None])

        # Per-channel subtracted view (removes static bandpass + static RFI + GBT ch64 spike)
        c_chan_norow = c - bp

        # Row-offset removal (only for rows with valid pixels; all-NaN rows remain NaN)
        row_off_chan = np.nanmedian(c_chan_norow, axis=3, keepdims=True)
        row_off_chan = np.where(np.isfinite(row_off_chan), row_off_chan, 0.0)
        c_chan = c_chan_norow - row_off_chan

        # Robust noise floor (MAD * 1.4826) estimated on double-centered c_chan
        med_chan = np.nanmedian(c_chan, axis=(2, 3), keepdims=True)
        mad = np.nanmedian(np.abs(c_chan - med_chan), axis=(2, 3)) * 1.4826  # (B, 6)
        mad = np.where(np.isfinite(mad) & (mad >= 1.0), mad, 11.3)

        # 2. Smooth-bandpass view (preserves zero-drift and slow-drift lines)
        bp_2d = bp[:, :, 0, :].copy()  # (B, 6, 128)
        # Interpolate ch 64 cleanly from neighbors before smoothing so GBT ch64 spike doesn't bias neighbors
        bp_interp = bp_2d.copy()
        bp_interp[:, :, 64] = 0.5 * (bp_2d[:, :, 63] + bp_2d[:, :, 65])
        smooth_bp = median_filter(bp_interp, size=(1, 1, 11), mode="nearest")

        # Estimate cadence-wide static ch64 spike (if any) so GBT ch64 spike is removed without killing ON-only ch64
        spike64 = np.nanmedian(bp_2d[:, :, 64] - smooth_bp[:, :, 64], axis=1, keepdims=True)
        smooth_bp_full = smooth_bp.copy()
        smooth_bp_full[:, :, 64] += np.maximum(spike64, 0.0)

        c_smooth_norow = c - smooth_bp_full[:, :, None, :]
        row_off_smooth = np.nanmedian(c_smooth_norow, axis=3, keepdims=True)
        row_off_smooth = np.where(np.isfinite(row_off_smooth), row_off_smooth, 0.0)
        c_smooth = c_smooth_norow - row_off_smooth

    inv_mad = (1.0 / mad)[:, :, None, None]
    z_chan = np.where(valid_mask, c_chan * inv_mad, 0.0).astype(np.float32)
    z_smooth = np.where(valid_mask, c_smooth * inv_mad, 0.0).astype(np.float32)
    z_chan_norow = np.where(valid_mask, c_chan_norow * inv_mad, 0.0).astype(np.float32)
    z_smooth_norow = np.where(valid_mask, c_smooth_norow * inv_mad, 0.0).astype(np.float32)

    # Bandpass residuals (normalized by MAD) for zero-drift RFI & trap detection
    bp_res_all = (bp_interp - smooth_bp) / mad[:, :, None]
    # ON-minus-OFF bandpass difference preserves ch64 while cancelling static GBT ch64 spike
    bp_norm = (bp_2d - smooth_bp) / mad[:, :, None]
    bp_res_on_minus_off = bp_norm[:, 0::2, :].mean(axis=1) - bp_norm[:, 1::2, :].mean(axis=1)

    return {
        "valid_mask": valid_mask,
        "z_chan": z_chan,
        "z_smooth": z_smooth,
        "z_chan_norow": z_chan_norow,
        "z_smooth_norow": z_smooth_norow,
        "bp_res_all": bp_res_all.astype(np.float32),
        "bp_res_on_minus_off": bp_res_on_minus_off.astype(np.float32),
        "panel_mad": mad.astype(np.float32),
        "panel_med": panel_med.astype(np.float32),
    }
