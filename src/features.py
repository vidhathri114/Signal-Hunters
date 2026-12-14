"""Physics-informed, telescope-invariant feature extraction for Signal Hunters."""

import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

from src.preprocess import preprocess_batch

T_STEPS = np.arange(16, dtype=np.int32)

# Fine drift grid for global-time ETI tracks (pixels/step)
# Covers [-1.8, 1.8] at 0.04 resolution (excluding |d|<0.03), plus explicit 0.0
_ETI_NONZERO = np.array(
    [round(float(d), 4) for d in np.arange(-1.80, 1.801, 0.04) if abs(d) >= 0.03],
    dtype=np.float32,
)
D_ETI = np.concatenate([np.array([0.0], dtype=np.float32), _ETI_NONZERO])  # 91 drifts

# Wide drift grid for per-panel steep lines (satellite_pass, radar_chirp)
D_WIDE = np.arange(-10.0, 10.01, 0.5, dtype=np.float32)  # 41 drifts
_WIDE_SHIFTS = np.round(D_WIDE[:, None] * T_STEPS[None, :]).astype(np.int32)
_WIDE_PAD = int(np.abs(_WIDE_SHIFTS).max()) + 1

# Dispersion sweep offsets across 128 channels (rows of shift from ch=0 to ch=127)
DM_GRID = np.array([-10.0, -6.0, -3.0, -1.5, 0.0, 1.5, 3.0, 6.0, 10.0], dtype=np.float32)
_CH_NORM_SQ = ((np.arange(128, dtype=np.float32) / 127.0) ** 2) - 0.5
_DM_ROW_OFFSETS = np.round(DM_GRID[:, None] * _CH_NORM_SQ[None, :]).astype(np.int32)  # (9, 128)
_DM_PAD = int(np.abs(_DM_ROW_OFFSETS).max()) + 1

# Precompute global-time shifts per slew_gap_rows in {3, 4, 5, 6}
_GLOBAL_TRACK_TABLES = {}
for _gap in (3, 4, 5, 6):
    _t_mid = 2.5 * (16 + _gap) + 7.5
    # shape (D, 6, 16)
    _gt = (np.arange(6, dtype=np.float32)[None, :, None] * (16 + _gap) + T_STEPS[None, None, :] - _t_mid)
    _shifts = np.round(D_ETI[:, None, None] * _gt).astype(np.int32)
    _pad = int(np.abs(_shifts).max()) + 1
    _GLOBAL_TRACK_TABLES[_gap] = (_shifts, _pad)


def _tent_filter_freq(arr: np.ndarray) -> np.ndarray:
    """Apply normalized 3-channel tent filter [0.5, 1.0, 0.5] / sqrt(1.5) along last axis."""
    pad = np.pad(arr, ((0, 0), (0, 0), (0, 0), (1, 1)), mode="constant", constant_values=0.0)
    return (0.5 * pad[:, :, :, :-2] + pad[:, :, :, 1:-1] + 0.5 * pad[:, :, :, 2:]) / np.float32(np.sqrt(1.5))


def _line_search_panels(z_panel: np.ndarray, valid_panel: np.ndarray, shifts: np.ndarray, pad_m: int, min_cnt: int = 8):
    """Fast zero-copy slice line search across (M, 16, 128) panels.

    Returns snrs (M, D, 128) where snr = sum(z) / sqrt(cnt) when cnt >= min_cnt else -9.0.
    """
    m = len(z_panel)
    d_len = len(shifts)
    z_pad = np.pad(z_panel, ((0, 0), (0, 0), (pad_m, pad_m)), mode="constant", constant_values=0.0)
    v_pad = np.pad(valid_panel.astype(np.float32), ((0, 0), (0, 0), (pad_m, pad_m)), mode="constant", constant_values=0.0)

    snrs = np.empty((m, d_len, 128), dtype=np.float32)
    acc_z = np.empty((m, 128), dtype=np.float32)
    acc_v = np.empty((m, 128), dtype=np.float32)

    for d in range(d_len):
        acc_z.fill(0.0)
        acc_v.fill(0.0)
        for t in range(16):
            st = pad_m + int(shifts[d, t])
            acc_z += z_pad[:, t, st : st + 128]
            acc_v += v_pad[:, t, st : st + 128]
        ok = acc_v >= min_cnt
        snrs[:, d, :] = np.where(ok, acc_z / np.sqrt(np.maximum(acc_v, 1.0)), -9.0)
    return snrs


def _global_track_search_gap(
    z_panel: np.ndarray, valid_panel: np.ndarray, gap: int, min_on_cnt: int = 6, min_off_cnt: int = 4
):
    """Search global-time straight tracks across (B_g, 6, 16, 128) for fixed slew_gap_rows.

    Returns:
      panel_snrs: (B_g, 6, D_ETI, 128)
      on_ok:      (B_g, D_ETI, 128) bool where all 3 ON panels have >= min_on_cnt valid pixels
      off_ok:     (B_g, 3, D_ETI, 128) bool where each OFF panel has >= min_off_cnt valid pixels
    """
    b = len(z_panel)
    shifts, pad_m = _GLOBAL_TRACK_TABLES[gap]
    d_len = len(D_ETI)

    z_pad = np.pad(z_panel, ((0, 0), (0, 0), (0, 0), (pad_m, pad_m)), mode="constant", constant_values=0.0)
    v_pad = np.pad(valid_panel.astype(np.float32), ((0, 0), (0, 0), (0, 0), (pad_m, pad_m)), mode="constant", constant_values=0.0)

    panel_snrs = np.empty((b, 6, d_len, 128), dtype=np.float32)
    panel_cnts = np.empty((b, 6, d_len, 128), dtype=np.float32)
    acc_z = np.empty((b, 128), dtype=np.float32)
    acc_v = np.empty((b, 128), dtype=np.float32)

    for p in range(6):
        for d in range(d_len):
            acc_z.fill(0.0)
            acc_v.fill(0.0)
            for t in range(16):
                st = pad_m + int(shifts[d, p, t])
                acc_z += z_pad[:, p, t, st : st + 128]
                acc_v += v_pad[:, p, t, st : st + 128]
            panel_snrs[:, p, d, :] = acc_z / np.sqrt(np.maximum(acc_v, 1.0))
            panel_cnts[:, p, d, :] = acc_v

    on_ok = (panel_cnts[:, [0, 2, 4], :, :] >= min_on_cnt).all(axis=1)
    off_ok = panel_cnts[:, [1, 3, 5], :, :] >= min_off_cnt
    return panel_snrs, on_ok, off_ok


def _summarize_joint_tracks(panel_snrs: np.ndarray, on_ok: np.ndarray, off_ok: np.ndarray, hz_per_pix_step: np.ndarray, prefix: str) -> dict[str, np.ndarray]:
    """Summarize best non-zero-drift and zero-drift global tracks from (B, 6, D_ETI, 128)."""
    b = len(panel_snrs)
    on_s = panel_snrs[:, [0, 2, 4], :, :]  # (B, 3, D, 128)
    off_s = np.where(off_ok, panel_snrs[:, [1, 3, 5], :, :], 0.0)  # (B, 3, D, 128)

    # Zero-drift slice (index 0)
    z0_on = on_s[:, :, 0, :]  # (B, 3, 128)
    z0_off = off_s[:, :, 0, :]
    z0_ok = on_ok[:, 0, :]
    z0_score = np.where(z0_ok, z0_on.min(axis=1) - np.maximum(z0_off.max(axis=1), 0.0), -99.0)
    z0_ch = np.argmax(z0_score, axis=1)
    idx_b = np.arange(b)
    z0_on_best = z0_on[idx_b, :, z0_ch]  # (B, 3)
    z0_off_best = z0_off[idx_b, :, z0_ch]

    # All-6-panel persistent zero-drift max (ignoring ch64 is already handled or checked separately)
    all6_z0_min = np.where(on_ok[:, 0, :], panel_snrs[:, :, 0, :].min(axis=1), -9.0).max(axis=1)

    # Non-zero-drift slices (indices 1:)
    nz_on = on_s[:, :, 1:, :]
    nz_off = off_s[:, :, 1:, :]
    nz_ok = on_ok[:, 1:, :]
    nz_drifts = D_ETI[1:]  # (D-1,)

    nz_on_min = nz_on.min(axis=1)  # (B, D-1, 128)
    nz_on_mean = nz_on.mean(axis=1)
    nz_off_max = nz_off.max(axis=1)
    nz_off_pos_sum = np.maximum(nz_off, 0.0).sum(axis=1)

    # Score A: strict min(ON) - max(OFF, 0)
    score_a = np.where(nz_ok, nz_on_min - np.maximum(nz_off_max, 0.0), -99.0)
    flat_a = score_a.reshape(b, -1)
    best_a = np.argmax(flat_a, axis=1)
    d_a = best_a // 128
    ch_a = best_a % 128

    a_on_panels = nz_on[idx_b, :, d_a, ch_a]  # (B, 3)
    a_off_panels = nz_off[idx_b, :, d_a, ch_a]
    a_on_min = a_on_panels.min(axis=1)
    a_on_mean = a_on_panels.mean(axis=1)
    a_on_max = a_on_panels.max(axis=1)
    a_on_std = a_on_panels.std(axis=1)
    a_off_max = a_off_panels.max(axis=1)
    a_off_mean = a_off_panels.mean(axis=1)
    a_drift_pix = nz_drifts[d_a]
    a_drift_hz_s = a_drift_pix * hz_per_pix_step

    # Same drift anywhere in OFF panels (catches slightly offset OFF leaks at same drift)
    a_same_d_off_max = nz_off[idx_b, :, d_a, :].max(axis=(1, 2))
    # Same channel-neighborhood max in OFF across any drift in D_ETI
    a_any_d_off_max = nz_off.max(axis=(1, 2, 3))

    # Score B: sum(ON) - sum(max(OFF, 0)) (helps if one ON panel is partially clipped/dropped)
    score_b = np.where(nz_ok, nz_on.sum(axis=1) - nz_off_pos_sum, -99.0)
    flat_b = score_b.reshape(b, -1)
    best_b = np.argmax(flat_b, axis=1)
    d_b = best_b // 128
    ch_b = best_b % 128
    b_on_panels = nz_on[idx_b, :, d_b, ch_b]
    b_off_panels = nz_off[idx_b, :, d_b, ch_b]
    b_on_min = b_on_panels.min(axis=1)
    b_on_mean = b_on_panels.mean(axis=1)
    b_off_max = b_off_panels.max(axis=1)
    b_drift_hz_s = nz_drifts[d_b] * hz_per_pix_step

    # Independent per-panel max across D_ETI[1:] (WITHOUT global track continuity constraint)
    # Comparing indep_on_min vs joint a_on_min directly detects disconnected ON-only traps!
    indep_on_panel_max = nz_on.max(axis=(2, 3))  # (B, 3)
    indep_on_min = indep_on_panel_max.min(axis=1)
    indep_on_mean = indep_on_panel_max.mean(axis=1)
    indep_off_panel_max = nz_off.max(axis=(2, 3))  # (B, 3)
    indep_off_max = indep_off_panel_max.max(axis=1)

    # Also best persistent drifting track across all 6 panels (catches drifting RFI in all 6 panels)
    all6_nz_min = np.where(nz_ok, panel_snrs[:, :, 1:, :].min(axis=1), -9.0).max(axis=(1, 2))

    return {
        f"{prefix}_a_score": flat_a[idx_b, best_a],
        f"{prefix}_a_on_min": a_on_min,
        f"{prefix}_a_on_mean": a_on_mean,
        f"{prefix}_a_on_max": a_on_max,
        f"{prefix}_a_on_std": a_on_std,
        f"{prefix}_a_off_max": a_off_max,
        f"{prefix}_a_off_mean": a_off_mean,
        f"{prefix}_a_ratio": a_on_min / (np.maximum(a_off_max, 0.0) + 0.5),
        f"{prefix}_a_abs_drift_hz": np.abs(a_drift_hz_s),
        f"{prefix}_a_same_d_off_max": a_same_d_off_max,
        f"{prefix}_a_any_d_off_max": a_any_d_off_max,
        f"{prefix}_b_score": flat_b[idx_b, best_b],
        f"{prefix}_b_on_min": b_on_min,
        f"{prefix}_b_on_mean": b_on_mean,
        f"{prefix}_b_off_max": b_off_max,
        f"{prefix}_b_abs_drift_hz": np.abs(b_drift_hz_s),
        f"{prefix}_indep_on_min": indep_on_min,
        f"{prefix}_indep_on_mean": indep_on_mean,
        f"{prefix}_indep_off_max": indep_off_max,
        f"{prefix}_continuity_gap_min": indep_on_min - a_on_min,
        f"{prefix}_continuity_ratio_min": a_on_min / (np.maximum(indep_on_min, 0.0) + 0.5),
        f"{prefix}_continuity_gap_mean": indep_on_mean - a_on_mean,
        f"{prefix}_z0_score": z0_score[idx_b, z0_ch],
        f"{prefix}_z0_on_min": z0_on_best.min(axis=1),
        f"{prefix}_z0_off_max": z0_off_best.max(axis=1),
        f"{prefix}_all6_z0_min": all6_z0_min,
        f"{prefix}_all6_nz_min": all6_nz_min,
        f"{prefix}_nz_vs_z0_diff": a_on_min - z0_on_best.min(axis=1),
    }


def _dedisperse_panels(z_norow: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Compute standardized broadband de-dispersed time series (B, 6, len(DM), 16)."""
    b = len(z_norow)
    # Transpose to (B*6, 128, 16) so we shift along time axis (16)
    zt = np.transpose(z_norow.reshape(b * 6, 16, 128), (0, 2, 1))
    vt = np.transpose(valid_mask.reshape(b * 6, 16, 128).astype(np.float32), (0, 2, 1))

    z_pad = np.pad(zt, ((0, 0), (0, 0), (_DM_PAD, _DM_PAD)), mode="constant", constant_values=0.0)
    v_pad = np.pad(vt, ((0, 0), (0, 0), (_DM_PAD, _DM_PAD)), mode="constant", constant_values=0.0)

    out = np.empty((b * 6, len(DM_GRID), 16), dtype=np.float32)
    acc_z = np.empty((b * 6, 16), dtype=np.float32)
    acc_v = np.empty((b * 6, 16), dtype=np.float32)
    for k in range(len(DM_GRID)):
        acc_z.fill(0.0)
        acc_v.fill(0.0)
        for ch in range(128):
            st = _DM_PAD + int(_DM_ROW_OFFSETS[k, ch])
            acc_z += z_pad[:, ch, st : st + 16]
            acc_v += v_pad[:, ch, st : st + 16]
        out[:, k, :] = np.where(acc_v >= 64.0, acc_z / np.sqrt(np.maximum(acc_v, 1.0)), 0.0)
    return out.reshape(b, 6, len(DM_GRID), 16)


def extract_features_df(X: np.ndarray, meta: pd.DataFrame, batch_size: int = 1024, verbose: bool = True) -> pd.DataFrame:
    """Extract full physics-informed feature DataFrame for cadences X and metadata meta."""
    t0 = time.time()
    n = len(X)
    hz_per_pix_all = (meta["channel_width_hz"].to_numpy(dtype=np.float32) / meta["tsamp_s"].to_numpy(dtype=np.float32))
    gaps_all = meta["slew_gap_rows"].to_numpy(dtype=np.int32)

    chunks = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b = end - start
        prep = preprocess_batch(X[start:end])

        valid = prep["valid_mask"]
        z_chan = prep["z_chan"]
        z_smooth = prep["z_smooth"]
        z_chan_nr = prep["z_chan_norow"]
        z_smooth_nr = prep["z_smooth_norow"]
        bp_res = prep["bp_res_all"]
        bp_on_off = prep["bp_res_on_minus_off"]
        mad = prep["panel_mad"]
        p_med = prep["panel_med"]

        hz_pix = hz_per_pix_all[start:end]
        gaps = gaps_all[start:end]
        cols: dict[str, np.ndarray] = {}

        # --- 1. Global-Time ETI Continuity Features (on z_smooth_tent AND z_chan_tent stacked) ---
        z_smooth_tent = _tent_filter_freq(z_smooth)
        z_chan_tent = _tent_filter_freq(z_chan)

        psnr_zs = np.empty((b, 6, len(D_ETI), 128), dtype=np.float32)
        psnr_zc = np.empty((b, 6, len(D_ETI), 128), dtype=np.float32)
        on_ok_all = np.empty((b, len(D_ETI), 128), dtype=bool)
        off_ok_all = np.empty((b, 3, len(D_ETI), 128), dtype=bool)

        for gap in (3, 4, 5, 6):
            g_mask = gaps == gap
            bg = int(g_mask.sum())
            if bg == 0:
                continue
            z_both = np.concatenate([z_smooth_tent[g_mask], z_chan_tent[g_mask]], axis=0)
            v_both = np.concatenate([valid[g_mask], valid[g_mask]], axis=0)
            ps_both, on_ok_b, off_ok_b = _global_track_search_gap(z_both, v_both, gap=gap)
            psnr_zs[g_mask] = ps_both[:bg]
            psnr_zc[g_mask] = ps_both[bg:]
            on_ok_all[g_mask] = on_ok_b[:bg]
            off_ok_all[g_mask] = off_ok_b[:bg]

        cols.update(_summarize_joint_tracks(psnr_zs, on_ok_all, off_ok_all, hz_pix, prefix="zs"))
        cols.update(_summarize_joint_tracks(psnr_zc, on_ok_all, off_ok_all, hz_pix, prefix="zc"))

        # --- 2. Wide-Drift Per-Panel Features (satellite_pass, radar_chirp) ---
        wide_snrs = _line_search_panels(
            z_chan.reshape(b * 6, 16, 128),
            valid.reshape(b * 6, 16, 128),
            _WIDE_SHIFTS,
            _WIDE_PAD,
            min_cnt=8,
        ).reshape(b, 6, len(D_WIDE), 128)

        # Panel-level best line in wide grid
        w_flat = wide_snrs.reshape(b, 6, -1)
        w_best = np.argmax(w_flat, axis=2)
        w_max = w_flat[np.arange(b)[:, None], np.arange(6)[None, :], w_best]  # (B, 6)
        w_d_idx = w_best // 128
        w_d_pix = D_WIDE[w_d_idx]
        w_d_hz = np.abs(w_d_pix) * hz_pix[:, None]

        # Steep lines only (|d_hz| > 0.35 Hz/s, i.e. satellites / radar)
        steep_mask = (np.abs(D_WIDE)[None, :] * hz_pix[:, None]) > 0.35  # (B, 41)
        steep_snrs = np.where(steep_mask[:, None, :, None], wide_snrs, -9.0)
        steep_max = steep_snrs.max(axis=(2, 3))  # (B, 6)

        # Count how many channels have a steep peak > 3.2 at the panel's best steep drift (chirp repetition!)
        steep_best_d = np.argmax(steep_snrs.max(axis=3), axis=2)  # (B, 6)
        steep_profile = steep_snrs[np.arange(b)[:, None], np.arange(6)[None, :], steep_best_d, :]  # (B, 6, 128)
        chirp_multi_frac = (steep_profile > 3.2).mean(axis=2)  # (B, 6)
        chirp_p95 = np.percentile(steep_profile, 95, axis=2)
        chirp_p99 = np.percentile(steep_profile, 99, axis=2)

        # Consecutive panel pair metrics for satellite_pass (1-2 consecutive panels)
        consec_pair_min = np.minimum(steep_max[:, :-1], steep_max[:, 1:])  # (B, 5)
        consec_pair_max = consec_pair_min.max(axis=1)
        # Contrast between top-2 consecutive panels and remaining 4 panels
        steep_sorted = np.sort(steep_max, axis=1)  # ascending (B, 6)

        cols["wide_max_all"] = w_max.max(axis=1)
        cols["wide_min_all"] = w_max.min(axis=1)
        cols["wide_mean_all"] = w_max.mean(axis=1)
        cols["wide_on_max"] = w_max[:, 0::2].max(axis=1)
        cols["wide_off_max"] = w_max[:, 1::2].max(axis=1)
        cols["wide_steep_max"] = steep_max.max(axis=1)
        cols["wide_steep_min"] = steep_max.min(axis=1)
        cols["wide_steep_med"] = np.median(steep_max, axis=1)
        cols["wide_steep_n_gt35"] = (steep_max > 3.5).sum(axis=1).astype(np.float32)
        cols["wide_steep_n_gt40"] = (steep_max > 4.0).sum(axis=1).astype(np.float32)
        cols["wide_steep_consec_pair_max"] = consec_pair_max
        cols["wide_steep_top2_minus_rest"] = steep_sorted[:, 4] - steep_sorted[:, 3]
        cols["wide_steep_top1_minus_p3"] = steep_sorted[:, 5] - steep_sorted[:, 2]
        cols["wide_steep_on_minus_off"] = steep_max[:, 0::2].max(axis=1) - steep_max[:, 1::2].max(axis=1)
        cols["chirp_multi_frac_mean"] = chirp_multi_frac.mean(axis=1)
        cols["chirp_multi_frac_max"] = chirp_multi_frac.max(axis=1)
        cols["chirp_p95_mean"] = chirp_p95.mean(axis=1)
        cols["chirp_p99_mean"] = chirp_p99.mean(axis=1)
        cols["wide_best_abs_d_hz_max"] = w_d_hz.max(axis=1)
        cols["wide_best_abs_d_hz_med"] = np.median(w_d_hz, axis=1)

        # --- 3. Broadband De-Dispersion (pulsar, frb) ---
        dd = _dedisperse_panels(z_chan_nr, valid)  # (B, 6, 9, 16)
        dd_max_p = dd.max(axis=(2, 3))  # (B, 6)
        dd_std_p = dd.std(axis=(2, 3))
        dd_dm0_max_p = dd[:, :, 4, :].max(axis=2)  # dm=0
        dd_curved_max_p = np.delete(dd, 4, axis=2).max(axis=(2, 3))
        dd_best_dm_abs = np.abs(DM_GRID[np.argmax(dd.max(axis=3), axis=2)])  # (B, 6)

        # Repeating peaks at best DM per panel (pulsar vs single-pulse FRB)
        dd_best_dm_idx = np.argmax(dd.max(axis=3), axis=2)  # (B, 6)
        dd_ts = dd[np.arange(b)[:, None], np.arange(6)[None, :], dd_best_dm_idx, :]  # (B, 6, 16)
        dd_n_gt25 = (dd_ts > 2.5).sum(axis=2)
        dd_n_gt35 = (dd_ts > 3.5).sum(axis=2)
        dd_second_peak = np.sort(dd_ts, axis=2)[:, :, -2]

        dd_on_max = dd_max_p[:, 0::2]
        dd_off_max = dd_max_p[:, 1::2]
        dd_on_sorted = np.sort(dd_on_max, axis=1)

        cols["dd_on_max"] = dd_on_max.max(axis=1)
        cols["dd_on_min"] = dd_on_max.min(axis=1)
        cols["dd_on_med"] = np.median(dd_on_max, axis=1)
        cols["dd_on_second"] = dd_on_sorted[:, 1]
        cols["dd_on_top1_minus_top2"] = dd_on_sorted[:, 2] - dd_on_sorted[:, 1]
        cols["dd_off_max"] = dd_off_max.max(axis=1)
        cols["dd_on_max_minus_off"] = dd_on_max.max(axis=1) - dd_off_max.max(axis=1)
        cols["dd_on_min_minus_off"] = dd_on_max.min(axis=1) - dd_off_max.max(axis=1)
        cols["dd_on_std_mean"] = dd_std_p[:, 0::2].mean(axis=1)
        cols["dd_off_std_mean"] = dd_std_p[:, 1::2].mean(axis=1)
        cols["dd_on_std_ratio"] = dd_std_p[:, 0::2].mean(axis=1) / (dd_std_p[:, 1::2].mean(axis=1) + 0.1)
        cols["dd_on_curved_minus_dm0"] = dd_curved_max_p[:, 0::2].max(axis=1) - dd_dm0_max_p[:, 0::2].max(axis=1)
        cols["dd_on_best_dm_max"] = dd_best_dm_abs[:, 0::2].max(axis=1)
        cols["dd_on_n_gt25_sum"] = dd_n_gt25[:, 0::2].sum(axis=1).astype(np.float32)
        cols["dd_on_n_gt35_sum"] = dd_n_gt35[:, 0::2].sum(axis=1).astype(np.float32)
        cols["dd_on_second_peak_med"] = np.median(dd_second_peak[:, 0::2], axis=1)
        cols["dd_on_second_peak_max"] = dd_second_peak[:, 0::2].max(axis=1)

        # --- 4. 2D Patchy Broadband Features (scintillating_star) ---
        for pview_name, pview in [("nr_chan", z_chan_nr), ("nr_sm", z_smooth_nr)]:
            p3_24 = uniform_filter(pview, size=(1, 1, 3, 24), mode="constant") * np.float32(np.sqrt(72.0))
            p5_32 = uniform_filter(pview, size=(1, 1, 5, 32), mode="constant") * np.float32(np.sqrt(160.0))

            for sc_name, parr in [("3x24", p3_24), ("5x32", p5_32)]:
                on_p = parr[:, 0::2]
                off_p = parr[:, 1::2]
                on_std = on_p.std(axis=(2, 3))
                off_std = off_p.std(axis=(2, 3))
                on_p95 = np.percentile(on_p, 95, axis=(2, 3))
                off_p95 = np.percentile(off_p, 95, axis=(2, 3))
                on_max = on_p.max(axis=(2, 3))
                off_max = off_p.max(axis=(2, 3))
                on_frac2 = (on_p > 2.0).mean(axis=(2, 3))
                off_frac2 = (off_p > 2.0).mean(axis=(2, 3))

                cols[f"patch_{pview_name}_{sc_name}_on_std_mean"] = on_std.mean(axis=1)
                cols[f"patch_{pview_name}_{sc_name}_off_std_mean"] = off_std.mean(axis=1)
                cols[f"patch_{pview_name}_{sc_name}_std_diff"] = on_std.mean(axis=1) - off_std.mean(axis=1)
                cols[f"patch_{pview_name}_{sc_name}_on_p95_mean"] = on_p95.mean(axis=1)
                cols[f"patch_{pview_name}_{sc_name}_p95_diff"] = on_p95.mean(axis=1) - off_p95.mean(axis=1)
                cols[f"patch_{pview_name}_{sc_name}_on_min_max"] = on_max.min(axis=1)
                cols[f"patch_{pview_name}_{sc_name}_max_diff"] = on_max.mean(axis=1) - off_max.mean(axis=1)
                cols[f"patch_{pview_name}_{sc_name}_frac2_diff"] = on_frac2.mean(axis=1) - off_frac2.mean(axis=1)

        # --- 5. Bandpass Persistent & Zero-Drift RFI Features ---
        bp_sorted_p = np.sort(bp_res, axis=1)  # ascending across 6 panels: (B, 6, 128)
        bp_panel_max = bp_res.max(axis=2)  # (B, 6)
        cols["bp_all6_min_max"] = bp_sorted_p[:, 0, :].max(axis=1)  # present in ALL 6 panels
        cols["bp_5of6_min_max"] = bp_sorted_p[:, 1, :].max(axis=1)  # present in >= 5 panels (allows 1 fade)
        cols["bp_4of6_min_max"] = bp_sorted_p[:, 2, :].max(axis=1)
        cols["bp_any_max"] = bp_panel_max.max(axis=1)
        cols["bp_n_panels_gt3"] = (bp_panel_max > 3.0).sum(axis=1).astype(np.float32)
        cols["bp_on_min_max"] = bp_res[:, 0::2, :].min(axis=1).max(axis=1)
        cols["bp_off_max_max"] = bp_res[:, 1::2, :].max(axis=(1, 2))
        cols["bp_on_minus_off_max"] = bp_on_off.max(axis=1)
        cols["bp_on_minus_off_min"] = bp_on_off.min(axis=1)

        # --- 6. Relative Pixel/Structure Statistics (scale-invariant) ---
        zc_on = z_chan[:, 0::2]
        zc_off = z_chan[:, 1::2]
        cols["zc_frac_gt3_on"] = (zc_on > 3.0).mean(axis=(1, 2, 3))
        cols["zc_frac_gt3_off"] = (zc_off > 3.0).mean(axis=(1, 2, 3))
        cols["zc_frac_gt4_all"] = (z_chan > 4.0).mean(axis=(1, 2, 3))
        cols["zc_max_all"] = z_chan.max(axis=(1, 2, 3))
        cols["zc_on_minus_off_frac3"] = cols["zc_frac_gt3_on"] - cols["zc_frac_gt3_off"]

        # Relative panel MAD & panel jump stability (dimensionless ratios, domain-safe!)
        cols["rel_mad_cv"] = mad.std(axis=1) / (mad.mean(axis=1) + 1e-3)
        cols["rel_panel_jump"] = p_med.std(axis=1) / (mad.mean(axis=1) + 1e-3)
        cols["valid_frac"] = valid.mean(axis=(1, 2, 3)).astype(np.float32)

        chunks.append(pd.DataFrame(cols))
        if verbose and ((end % 4096 == 0) or end == n):
            print(f"  Featurized {end}/{n} ({time.time() - t0:.1f}s)")

    df = pd.concat(chunks, ignore_index=True)
    return df.astype(np.float32)


def _worker_extract(args):
    X_chunk, meta_chunk = args
    return extract_features_df(X_chunk, meta_chunk, batch_size=len(X_chunk), verbose=False)


def extract_features_parallel(
    X: np.ndarray,
    meta: pd.DataFrame,
    chunk_size: int = 512,
    n_workers: int = 6,
    verbose: bool = True,
) -> pd.DataFrame:
    """Extract features in parallel across deterministic chunks."""
    t0 = time.time()
    n = len(X)
    if n <= chunk_size or n_workers <= 1:
        return extract_features_df(X, meta, batch_size=chunk_size, verbose=verbose)

    tasks = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        # Materialize small uint8 chunk (~600KB) for clean pickling to worker
        tasks.append((np.array(X[start:end]), meta.iloc[start:end].reset_index(drop=True)))

    n_workers = min(n_workers, os.cpu_count() or 4, len(tasks))
    results = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for i, res in enumerate(ex.map(_worker_extract, tasks), 1):
            results.append(res)
            if verbose and (i % 8 == 0 or i == len(tasks)):
                done = min(i * chunk_size, n)
                print(f"  Parallel featurized {done}/{n} ({time.time() - t0:.1f}s)")

    return pd.concat(results, ignore_index=True).astype(np.float32)
