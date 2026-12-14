"""Telescope-invariant v2 feature extraction using shared physical Hz/s and DM grids."""

import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

from src.preprocess import preprocess_batch

T_STEPS = np.arange(16, dtype=np.int32)

# Shared physical drift grid (Hz/s) for global-time ETI tracks (identical across GBT & PKS)
# Covers [-0.288, +0.288] Hz/s at 0.0064 Hz/s resolution (excluding |d_hz| < 0.005), plus explicit 0.0
_ETI_HZ_NONZERO = np.array(
    [round(float(d), 5) for d in np.arange(-0.288, 0.2881, 0.0064) if abs(d) >= 0.005],
    dtype=np.float32,
)
D_ETI_HZ = np.concatenate([np.array([0.0], dtype=np.float32), _ETI_HZ_NONZERO])  # 91 drifts

# Shared physical drift grid (Hz/s) for wide per-panel steep lines (satellite_pass, radar_chirp)
D_WIDE_HZ = np.round(np.arange(-1.5, 1.501, 0.075), 4).astype(np.float32)  # 41 drifts
_STEEP_MASK_HZ = np.abs(D_WIDE_HZ) > 0.35

# Dispersion sweep grid in GBT-equivalent rows across 128 channels; scaled physically per telescope
DM_GRID_PHYS = np.array([-10.0, -6.0, -3.0, -1.5, 0.0, 1.5, 3.0, 6.0, 10.0], dtype=np.float32)
_CH_NORM_SQ = ((np.arange(128, dtype=np.float32) / 127.0) ** 2) - 0.5

# Caches keyed by physical telescope parameters (rounded for deterministic lookup)
_GLOBAL_TRACK_CACHE: dict[tuple[float, int], tuple[np.ndarray, int]] = {}
_WIDE_SHIFT_CACHE: dict[float, tuple[np.ndarray, int]] = {}
_DM_OFFSET_CACHE: dict[tuple[float, float], tuple[np.ndarray, int]] = {}


def _get_global_track_table(hz_pix: float, gap: int) -> tuple[np.ndarray, int]:
    key = (round(float(hz_pix), 6), int(gap))
    if key not in _GLOBAL_TRACK_CACHE:
        d_pix = D_ETI_HZ / np.float32(hz_pix)
        t_mid = 2.5 * (16 + gap) + 7.5
        gt = np.arange(6, dtype=np.float32)[None, :, None] * (16 + gap) + T_STEPS[None, None, :] - t_mid
        shifts = np.round(d_pix[:, None, None] * gt).astype(np.int32)
        pad = int(np.abs(shifts).max()) + 1
        _GLOBAL_TRACK_CACHE[key] = (shifts, pad)
    return _GLOBAL_TRACK_CACHE[key]


def _get_wide_shifts(hz_pix: float) -> tuple[np.ndarray, int]:
    key = round(float(hz_pix), 6)
    if key not in _WIDE_SHIFT_CACHE:
        d_pix = D_WIDE_HZ / np.float32(hz_pix)
        shifts = np.round(d_pix[:, None] * T_STEPS[None, :]).astype(np.int32)
        pad = int(np.abs(shifts).max()) + 1
        _WIDE_SHIFT_CACHE[key] = (shifts, pad)
    return _WIDE_SHIFT_CACHE[key]


def _get_dm_offsets(channel_width_hz: float, tsamp_s: float) -> tuple[np.ndarray, int]:
    key = (round(float(channel_width_hz), 4), round(float(tsamp_s), 4))
    if key not in _DM_OFFSET_CACHE:
        # Scale GBT-equivalent sweep rows by physical (BW_tel / BW_gbt) * (tsamp_gbt / tsamp_tel)
        scale = (channel_width_hz / 2.79) * (18.25 / tsamp_s)
        offsets = np.round((DM_GRID_PHYS * np.float32(scale))[:, None] * _CH_NORM_SQ[None, :]).astype(np.int32)
        pad = int(np.abs(offsets).max()) + 1
        _DM_OFFSET_CACHE[key] = (offsets, pad)
    return _DM_OFFSET_CACHE[key]


def _tent_filter_freq(arr: np.ndarray) -> np.ndarray:
    """Apply normalized 3-channel tent filter [0.5, 1.0, 0.5] / sqrt(1.5) along frequency axis."""
    pad = np.pad(arr, ((0, 0), (0, 0), (0, 0), (1, 1)), mode="constant", constant_values=0.0)
    return (0.5 * pad[:, :, :, :-2] + pad[:, :, :, 1:-1] + 0.5 * pad[:, :, :, 2:]) / np.float32(np.sqrt(1.5))


def _line_search_panels(z_panel: np.ndarray, valid_panel: np.ndarray, shifts: np.ndarray, pad_m: int, min_cnt: int = 8):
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


def _global_track_search(
    z_panel: np.ndarray, valid_panel: np.ndarray, hz_pix: float, gap: int, min_on_cnt: int = 6, min_off_cnt: int = 4
):
    b = len(z_panel)
    shifts, pad_m = _get_global_track_table(hz_pix, gap)
    d_len = len(D_ETI_HZ)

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


def _summarize_joint_tracks_v2(panel_snrs: np.ndarray, on_ok: np.ndarray, off_ok: np.ndarray, prefix: str) -> dict[str, np.ndarray]:
    b = len(panel_snrs)
    on_s = panel_snrs[:, [0, 2, 4], :, :]
    off_s = np.where(off_ok, panel_snrs[:, [1, 3, 5], :, :], 0.0)

    # Zero-drift slice (index 0)
    z0_on = on_s[:, :, 0, :]
    z0_off = off_s[:, :, 0, :]
    z0_ok = on_ok[:, 0, :]
    z0_score = np.where(z0_ok, z0_on.min(axis=1) - np.maximum(z0_off.max(axis=1), 0.0), -99.0)
    z0_ch = np.argmax(z0_score, axis=1)
    idx_b = np.arange(b)
    z0_on_best = z0_on[idx_b, :, z0_ch]
    z0_off_best = z0_off[idx_b, :, z0_ch]

    all6_z0_min = np.where(on_ok[:, 0, :], panel_snrs[:, :, 0, :].min(axis=1), -9.0).max(axis=1)

    # Non-zero-drift slices (indices 1:)
    nz_on = on_s[:, :, 1:, :]
    nz_off = off_s[:, :, 1:, :]
    nz_ok = on_ok[:, 1:, :]
    nz_drifts_hz = D_ETI_HZ[1:]

    nz_on_min = nz_on.min(axis=1)
    nz_off_max = nz_off.max(axis=1)
    nz_off_pos_sum = np.maximum(nz_off, 0.0).sum(axis=1)

    # Score A: strict min(ON) - max(OFF, 0)
    score_a = np.where(nz_ok, nz_on_min - np.maximum(nz_off_max, 0.0), -99.0)
    flat_a = score_a.reshape(b, -1)
    best_a = np.argmax(flat_a, axis=1)
    d_a = best_a // 128
    ch_a = best_a % 128

    a_on_panels = nz_on[idx_b, :, d_a, ch_a]
    a_off_panels = nz_off[idx_b, :, d_a, ch_a]
    a_on_min = a_on_panels.min(axis=1)
    a_on_mean = a_on_panels.mean(axis=1)
    a_on_max = a_on_panels.max(axis=1)
    a_on_std = a_on_panels.std(axis=1)
    a_off_max = a_off_panels.max(axis=1)
    a_off_mean = a_off_panels.mean(axis=1)
    a_off_pos_sum = np.maximum(a_off_panels, 0.0).sum(axis=1)
    a_drift_hz = np.abs(nz_drifts_hz[d_a])

    a_same_d_off_max = nz_off[idx_b, :, d_a, :].max(axis=(1, 2))
    a_any_d_off_max = nz_off.max(axis=(1, 2, 3))

    # Score B: sum(ON) - sum(max(OFF, 0))
    score_b = np.where(nz_ok, nz_on.sum(axis=1) - nz_off_pos_sum, -99.0)
    flat_b = score_b.reshape(b, -1)
    best_b = np.argmax(flat_b, axis=1)
    d_b = best_b // 128
    ch_b = best_b % 128
    b_on_panels = nz_on[idx_b, :, d_b, ch_b]
    b_off_panels = nz_off[idx_b, :, d_b, ch_b]
    b_on_min = b_on_panels.min(axis=1)
    b_on_mean = b_on_panels.mean(axis=1)
    b_on_max = b_on_panels.max(axis=1)
    b_off_max = b_off_panels.max(axis=1)
    b_drift_hz = np.abs(nz_drifts_hz[d_b])

    # Independent per-panel max across D_ETI_HZ[1:]
    indep_on_panel_max = nz_on.max(axis=(2, 3))
    indep_on_min = indep_on_panel_max.min(axis=1)
    indep_on_mean = indep_on_panel_max.mean(axis=1)
    indep_off_max = nz_off.max(axis=(2, 3)).max(axis=1)

    all6_nz_min = np.where(nz_ok, panel_snrs[:, :, 1:, :].min(axis=1), -9.0).max(axis=(1, 2))
    z0_on_min = z0_on_best.min(axis=1)

    return {
        f"{prefix}_a_score": flat_a[idx_b, best_a],
        f"{prefix}_a_on_min": a_on_min,
        f"{prefix}_a_on_mean": a_on_mean,
        f"{prefix}_a_on_max": a_on_max,
        f"{prefix}_a_on_std": a_on_std,
        f"{prefix}_a_on_min_over_max": a_on_min / (np.maximum(a_on_max, 0.0) + 0.5),
        f"{prefix}_a_off_max": a_off_max,
        f"{prefix}_a_off_mean": a_off_mean,
        f"{prefix}_a_off_pos_sum": a_off_pos_sum,
        f"{prefix}_a_ratio": a_on_min / (np.maximum(a_off_max, 0.0) + 0.5),
        f"{prefix}_a_abs_drift_hz": a_drift_hz,
        f"{prefix}_a_same_d_off_max": a_same_d_off_max,
        f"{prefix}_a_any_d_off_max": a_any_d_off_max,
        f"{prefix}_b_score": flat_b[idx_b, best_b],
        f"{prefix}_b_on_min": b_on_min,
        f"{prefix}_b_on_mean": b_on_mean,
        f"{prefix}_b_on_min_over_max": b_on_min / (np.maximum(b_on_max, 0.0) + 0.5),
        f"{prefix}_b_off_max": b_off_max,
        f"{prefix}_b_abs_drift_hz": b_drift_hz,
        f"{prefix}_indep_on_min": indep_on_min,
        f"{prefix}_indep_on_mean": indep_on_mean,
        f"{prefix}_indep_off_max": indep_off_max,
        f"{prefix}_continuity_gap_min": indep_on_min - a_on_min,
        f"{prefix}_continuity_ratio_min": a_on_min / (np.maximum(indep_on_min, 0.0) + 0.5),
        f"{prefix}_continuity_gap_mean": indep_on_mean - a_on_mean,
        f"{prefix}_z0_score": z0_score[idx_b, z0_ch],
        f"{prefix}_z0_on_min": z0_on_min,
        f"{prefix}_z0_off_max": z0_off_best.max(axis=1),
        f"{prefix}_all6_z0_min": all6_z0_min,
        f"{prefix}_all6_nz_min": all6_nz_min,
        f"{prefix}_nz_vs_z0_diff": a_on_min - z0_on_min,
        f"{prefix}_nz_vs_z0_ratio": a_on_min / (np.maximum(z0_on_min, 0.0) + 0.5),
    }


def _dedisperse_panels_v2(
    z_norow: np.ndarray, valid_mask: np.ndarray, channel_width_hz: float, tsamp_s: float
) -> np.ndarray:
    b = len(z_norow)
    row_offsets, dm_pad = _get_dm_offsets(channel_width_hz, tsamp_s)
    zt = np.transpose(z_norow.reshape(b * 6, 16, 128), (0, 2, 1))
    vt = np.transpose(valid_mask.reshape(b * 6, 16, 128).astype(np.float32), (0, 2, 1))

    z_pad = np.pad(zt, ((0, 0), (0, 0), (dm_pad, dm_pad)), mode="constant", constant_values=0.0)
    v_pad = np.pad(vt, ((0, 0), (0, 0), (dm_pad, dm_pad)), mode="constant", constant_values=0.0)

    out = np.empty((b * 6, len(DM_GRID_PHYS), 16), dtype=np.float32)
    acc_z = np.empty((b * 6, 16), dtype=np.float32)
    acc_v = np.empty((b * 6, 16), dtype=np.float32)
    for k in range(len(DM_GRID_PHYS)):
        acc_z.fill(0.0)
        acc_v.fill(0.0)
        for ch in range(128):
            st = dm_pad + int(row_offsets[k, ch])
            acc_z += z_pad[:, ch, st : st + 16]
            acc_v += v_pad[:, ch, st : st + 16]
        out[:, k, :] = np.where(acc_v >= 64.0, acc_z / np.sqrt(np.maximum(acc_v, 1.0)), 0.0)
    return out.reshape(b, 6, len(DM_GRID_PHYS), 16)


def extract_features_v2_df(X: np.ndarray, meta: pd.DataFrame, batch_size: int = 1024, verbose: bool = True) -> pd.DataFrame:
    """Extract telescope-invariant v2 physics features using shared physical grids."""
    t0 = time.time()
    n = len(X)
    chw_all = meta["channel_width_hz"].to_numpy(dtype=np.float32)
    tsamp_all = meta["tsamp_s"].to_numpy(dtype=np.float32)
    hz_per_pix_all = chw_all / tsamp_all
    gaps_all = meta["slew_gap_rows"].to_numpy(dtype=np.int32)

    chunks = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b = end - start
        prep = preprocess_batch(X[start:end])

        # Mask extreme negative receiver glitches (< -5.5 sigma) before linear pooling/line sums
        valid = prep["valid_mask"] & (prep["z_chan"] >= -5.5)
        z_chan = np.where(valid, prep["z_chan"], 0.0)
        z_smooth = np.where(valid, prep["z_smooth"], 0.0)
        z_chan_nr = np.where(valid, prep["z_chan_norow"], 0.0)
        z_smooth_nr = np.where(valid, prep["z_smooth_norow"], 0.0)

        bp_res = prep["bp_res_all"]
        bp_on_off = prep["bp_res_on_minus_off"]
        mad = prep["panel_mad"]
        p_med = prep["panel_med"]

        hz_pix = hz_per_pix_all[start:end]
        chw = chw_all[start:end]
        tsamp = tsamp_all[start:end]
        gaps = gaps_all[start:end]
        cols: dict[str, np.ndarray] = {}

        # --- 1. Global-Time ETI Continuity on Physical Hz/s Grid ---
        z_smooth_tent = _tent_filter_freq(z_smooth)
        z_chan_tent = _tent_filter_freq(z_chan)

        psnr_zs = np.empty((b, 6, len(D_ETI_HZ), 128), dtype=np.float32)
        psnr_zc = np.empty((b, 6, len(D_ETI_HZ), 128), dtype=np.float32)
        on_ok_all = np.empty((b, len(D_ETI_HZ), 128), dtype=bool)
        off_ok_all = np.empty((b, 3, len(D_ETI_HZ), 128), dtype=bool)

        unique_hz = np.unique(np.round(hz_pix, 5))
        for hz_val in unique_hz:
            hz_mask = np.round(hz_pix, 5) == hz_val
            for gap in (3, 4, 5, 6):
                g_mask = hz_mask & (gaps == gap)
                bg = int(g_mask.sum())
                if bg == 0:
                    continue
                z_both = np.concatenate([z_smooth_tent[g_mask], z_chan_tent[g_mask]], axis=0)
                v_both = np.concatenate([valid[g_mask], valid[g_mask]], axis=0)
                ps_both, on_ok_b, off_ok_b = _global_track_search(z_both, v_both, hz_pix=float(hz_val), gap=gap)
                psnr_zs[g_mask] = ps_both[:bg]
                psnr_zc[g_mask] = ps_both[bg:]
                on_ok_all[g_mask] = on_ok_b[:bg]
                off_ok_all[g_mask] = off_ok_b[:bg]

        cols.update(_summarize_joint_tracks_v2(psnr_zs, on_ok_all, off_ok_all, prefix="zs"))
        cols.update(_summarize_joint_tracks_v2(psnr_zc, on_ok_all, off_ok_all, prefix="zc"))

        # --- 2. Wide-Drift Per-Panel Features on Physical Hz/s Grid ---
        wide_snrs = np.empty((b, 6, len(D_WIDE_HZ), 128), dtype=np.float32)
        for hz_val in unique_hz:
            hz_mask = np.round(hz_pix, 5) == hz_val
            shifts_w, pad_w = _get_wide_shifts(float(hz_val))
            bg = int(hz_mask.sum())
            wide_snrs[hz_mask] = _line_search_panels(
                z_chan[hz_mask].reshape(bg * 6, 16, 128),
                valid[hz_mask].reshape(bg * 6, 16, 128),
                shifts_w,
                pad_w,
                min_cnt=8,
            ).reshape(bg, 6, len(D_WIDE_HZ), 128)

        w_flat = wide_snrs.reshape(b, 6, -1)
        w_best = np.argmax(w_flat, axis=2)
        w_max = w_flat[np.arange(b)[:, None], np.arange(6)[None, :], w_best]
        w_d_idx = w_best // 128
        w_d_hz = np.abs(D_WIDE_HZ[w_d_idx])

        steep_snrs = wide_snrs[:, :, _STEEP_MASK_HZ, :]
        steep_max = steep_snrs.max(axis=(2, 3))
        steep_best_d = np.argmax(steep_snrs.max(axis=3), axis=2)
        steep_profile = steep_snrs[np.arange(b)[:, None], np.arange(6)[None, :], steep_best_d, :]
        steep_clean = np.where(steep_profile > -8.0, steep_profile, 0.0)
        chirp_multi_frac = (steep_clean > 3.2).mean(axis=2)
        chirp_p95 = np.percentile(steep_clean, 95, axis=2)
        chirp_p99 = np.percentile(steep_clean, 99, axis=2)

        consec_pair_max = np.minimum(steep_max[:, :-1], steep_max[:, 1:]).max(axis=1)
        steep_sorted = np.sort(steep_max, axis=1)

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
        cols["wide_steep_top1_minus_top2"] = steep_sorted[:, 5] - steep_sorted[:, 4]
        cols["wide_steep_top2_minus_rest"] = steep_sorted[:, 4] - steep_sorted[:, 3]
        cols["wide_steep_top1_minus_p3"] = steep_sorted[:, 5] - steep_sorted[:, 2]
        cols["wide_steep_on_minus_off"] = steep_max[:, 0::2].max(axis=1) - steep_max[:, 1::2].max(axis=1)
        cols["chirp_multi_frac_mean"] = chirp_multi_frac.mean(axis=1)
        cols["chirp_multi_frac_max"] = chirp_multi_frac.max(axis=1)
        cols["chirp_p95_mean"] = chirp_p95.mean(axis=1)
        cols["chirp_p99_mean"] = chirp_p99.mean(axis=1)
        cols["wide_best_abs_d_hz_max"] = w_d_hz.max(axis=1)
        cols["wide_best_abs_d_hz_med"] = np.median(w_d_hz, axis=1)

        # --- 3. Physical Broadband De-Dispersion (pulsar, frb) ---
        dd = np.empty((b, 6, len(DM_GRID_PHYS), 16), dtype=np.float32)
        tel_pairs = np.unique(np.stack([np.round(chw, 3), np.round(tsamp, 3)], axis=1), axis=0)
        for chw_v, ts_v in tel_pairs:
            t_mask = (np.round(chw, 3) == chw_v) & (np.round(tsamp, 3) == ts_v)
            dd[t_mask] = _dedisperse_panels_v2(z_chan_nr[t_mask], valid[t_mask], float(chw_v), float(ts_v))

        dd_max_p = dd.max(axis=(2, 3))
        dd_std_p = dd.std(axis=(2, 3))
        dd_dm0_max_p = dd[:, :, 4, :].max(axis=2)
        dd_curved_max_p = np.delete(dd, 4, axis=2).max(axis=(2, 3))
        dd_best_dm_abs = np.abs(DM_GRID_PHYS[np.argmax(dd.max(axis=3), axis=2)])

        dd_best_dm_idx = np.argmax(dd.max(axis=3), axis=2)
        dd_ts = dd[np.arange(b)[:, None], np.arange(6)[None, :], dd_best_dm_idx, :]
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
                cols[f"patch_{pview_name}_{sc_name}_std_diff"] = on_std.mean(axis=1) - off_std.mean(axis=1)
                cols[f"patch_{pview_name}_{sc_name}_on_p95_mean"] = on_p95.mean(axis=1)
                cols[f"patch_{pview_name}_{sc_name}_p95_diff"] = on_p95.mean(axis=1) - off_p95.mean(axis=1)
                cols[f"patch_{pview_name}_{sc_name}_on_min_max"] = on_max.min(axis=1)
                cols[f"patch_{pview_name}_{sc_name}_max_diff"] = on_max.mean(axis=1) - off_max.mean(axis=1)
                cols[f"patch_{pview_name}_{sc_name}_frac2_diff"] = on_frac2.mean(axis=1) - off_frac2.mean(axis=1)

        # --- 5. Bandpass Persistent & Zero-Drift RFI Features ---
        bp_sorted_p = np.sort(bp_res, axis=1)
        bp_panel_max = bp_res.max(axis=2)
        cols["bp_all6_min_max"] = bp_sorted_p[:, 0, :].max(axis=1)
        cols["bp_5of6_min_max"] = bp_sorted_p[:, 1, :].max(axis=1)
        cols["bp_4of6_min_max"] = bp_sorted_p[:, 2, :].max(axis=1)
        cols["bp_any_max"] = bp_panel_max.max(axis=1)
        cols["bp_n_panels_gt3"] = (bp_panel_max > 3.0).sum(axis=1).astype(np.float32)
        cols["bp_on_min_max"] = bp_res[:, 0::2, :].min(axis=1).max(axis=1)
        cols["bp_off_max_max"] = bp_res[:, 1::2, :].max(axis=(1, 2))
        cols["bp_on_minus_off_max"] = bp_on_off.max(axis=1)
        cols["bp_on_minus_off_min"] = bp_on_off.min(axis=1)

        # --- 6. Domain-Cleaned Differential & Relative Statistics ---
        # Differential ON-vs-OFF features cancel telescope-specific baseline skewness & jump variance
        zc_on = z_chan[:, 0::2]
        zc_off = z_chan[:, 1::2]
        cols["zc_on_minus_off_frac3"] = (zc_on > 3.0).mean(axis=(1, 2, 3)) - (zc_off > 3.0).mean(axis=(1, 2, 3))
        cols["zc_on_minus_off_frac4"] = (zc_on > 4.0).mean(axis=(1, 2, 3)) - (zc_off > 4.0).mean(axis=(1, 2, 3))
        cols["zc_on_max"] = zc_on.max(axis=(1, 2, 3))
        cols["zc_off_max"] = zc_off.max(axis=(1, 2, 3))
        cols["zc_on_minus_off_max"] = cols["zc_on_max"] - cols["zc_off_max"]

        mad_mean = mad.mean(axis=1) + 1e-3
        cols["on_minus_off_med_z"] = (p_med[:, 0::2].mean(axis=1) - p_med[:, 1::2].mean(axis=1)) / mad_mean
        cols["on_max_minus_off_med_z"] = (p_med[:, 0::2].max(axis=1) - p_med[:, 1::2].mean(axis=1)) / mad_mean
        cols["on_mad_minus_off_mad_rel"] = (mad[:, 0::2].mean(axis=1) - mad[:, 1::2].mean(axis=1)) / mad_mean

        chunks.append(pd.DataFrame(cols))
        if verbose and ((end % 4096 == 0) or end == n):
            print(f"  Featurized v2 {end}/{n} ({time.time() - t0:.1f}s)")

    df = pd.concat(chunks, ignore_index=True)
    return df.astype(np.float32)


def _worker_extract_v2(args):
    X_chunk, meta_chunk = args
    return extract_features_v2_df(X_chunk, meta_chunk, batch_size=len(X_chunk), verbose=False)


def extract_features_v2_parallel(
    X: np.ndarray,
    meta: pd.DataFrame,
    chunk_size: int = 512,
    n_workers: int = 6,
    verbose: bool = True,
) -> pd.DataFrame:
    t0 = time.time()
    n = len(X)
    if n <= chunk_size or n_workers <= 1:
        return extract_features_v2_df(X, meta, batch_size=chunk_size, verbose=verbose)

    tasks = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        tasks.append((np.array(X[start:end]), meta.iloc[start:end].reset_index(drop=True)))

    n_workers = min(n_workers, os.cpu_count() or 4, len(tasks))
    results = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for i, res in enumerate(ex.map(_worker_extract_v2, tasks), 1):
            results.append(res)
            if verbose and (i % 8 == 0 or i == len(tasks)):
                done = min(i * chunk_size, n)
                print(f"  Parallel featurized v2 {done}/{n} ({time.time() - t0:.1f}s)")

    return pd.concat(results, ignore_index=True).astype(np.float32)
