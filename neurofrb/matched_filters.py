"""
Provides matched filtering functions for use in cross-algorithm comparison.

Includes a matched filter that uses globally-measured noise statistics. The "fair"
matched filter is the one all SNN algorithms should be compared against, so
that differences in detection performance reflect algorithmic differences
and not normalisation artefacts.
"""

import numpy as np

def boxcar_matched_filter(
    dm_plane: np.ndarray,
    widths: tuple[int, ...] = (1, 2, 4, 8),
    noise_sigma: float | None = None,
) -> np.ndarray:
    """Multi-width boxcar matched filter, returns max-over-widths S/N plane.

    For each (DM, time) cell, returns the maximum significance over the
    boxcar widths, where significance = (boxcar_sum - mean) / (sigma * sqrt(W)).

    noise_sigma:
      - If None, measured per row from the dm_plane itself. This is what most
        production pipelines do but can be unfair when comparing algorithms
        whose per-row statistics differ.
      - If a scalar, used as the global sigma for all rows. The "fair" choice
        when comparing algorithms — pass the std of a separate noise-only
        run to enforce identical normalisation across methods.
    """
    n_dm, n_t = dm_plane.shape
    out = np.full((n_dm, n_t), -np.inf, dtype=np.float32)

    for W in widths:
        kernel = np.ones(W, dtype=np.float32)
        for k in range(n_dm):
            ts = dm_plane[k]
            valid = ~np.isnan(ts)
            if not valid.any():
                continue
            ts_clean = np.where(valid, ts, 0.0)
            mu = ts_clean[valid].mean()
            if noise_sigma is None:
                sigma = ts_clean[valid].std() + 1e-9
            else:
                sigma = noise_sigma
            mf = np.convolve(ts_clean, kernel, mode="same")
            mf = (mf - mu * W) / (sigma * np.sqrt(W))
            mf[~valid] = -np.inf
            out[k] = np.maximum(out[k], mf)
    return out

def boxcar_matched_filter_dm_scaled(
    dm_plane: np.ndarray,
    dm_grid: np.ndarray,
    instrument,
    base_widths: tuple[int, ...] = (1, 2, 4, 8),
    smearing_factor: float = 0.1,
    noise_sigma: float | None = None,
) -> np.ndarray:
    """Matched filter where boxcar widths grow with DM.

    At higher DMs the per-row dedispersed signal is spread over more output
    samples due to integer-delay rounding accumulating across the tree. This
    means a fixed boxcar width that captures the signal at low DM misses
    most of the energy at high DM.

    The DM-dependent width grows as:
        max_width(dm) = max(base_widths) + smearing_factor * sweep_samples(dm)
    where sweep_samples is the band-sweep length at that DM. The boxcar
    widths used at row k are the union of base_widths and a few extra values
    up to max_width(dm_grid[k]).

    smearing_factor=0.1 means the matched filter widths scale to capture
    ~10% of the band sweep, which empirically matches the integer-rounding
    accumulation in tree dedispersion. Tune as needed.
    """
    from .instrument import K_DM
    n_dm, n_t = dm_plane.shape
    out = np.full((n_dm, n_t), -np.inf, dtype=np.float32)

    # Compute per-DM widths
    sweep_per_dm = K_DM * (
        1.0 / instrument.f_bot_mhz**2 - 1.0 / instrument.f_top_mhz**2
    )
    base_widths_set = set(base_widths)

    for k in range(n_dm):
        dm = float(dm_grid[k])
        sweep_samples = int(round(dm * sweep_per_dm / instrument.dt_ms))
        max_width = max(max(base_widths), int(smearing_factor * sweep_samples))
        # Build a power-of-2 series from base_widths up to max_width
        widths_for_row = sorted(base_widths_set | {
            w for w in [16, 32, 64, 128, 256, 512, 1024]
            if w <= max_width
        })
        ts = dm_plane[k]
        valid = ~np.isnan(ts)
        if not valid.any():
            continue
        ts_clean = np.where(valid, ts, 0.0)
        mu = ts_clean[valid].mean()
        if noise_sigma is None:
            sigma = ts_clean[valid].std() + 1e-9
        else:
            sigma = noise_sigma
        for W in widths_for_row:
            if W > n_t:
                continue
            kernel = np.ones(W, dtype=np.float32)
            mf = np.convolve(ts_clean, kernel, mode="same")
            mf = (mf - mu * W) / (sigma * np.sqrt(W))
            mf[~valid] = -np.inf
            out[k] = np.maximum(out[k], mf)
    return out


def boxcar_matched_filter_dm_scaled_fast(
        dm_plane: np.ndarray,
        dm_grid: np.ndarray,
        instrument,
        base_widths: tuple[int, ...] = (1, 2, 4, 8),
        smearing_factor: float = 0.1,
        noise_sigma: float | None = None,
        noise_floor: float = 0.0,
        min_smearing_factor: float = 0.0,
        max_smearing_factor: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Matched filter where boxcar widths grow with DM, heavily optimized via Cython.

    Returns (snr_plane, best_width_plane) where best_width_plane[k, t] is the
    boxcar width in samples that produced the peak SNR at that (DM, time) pixel.

    noise_floor:
      Lower bound on the per-row sigma used in the SNR denominator.  For
      binary/sparse dm_planes (leaf_threshold > 0 or internal_threshold > 0)
      the natural per-row sigma is ~sqrt(p) << 1, making isolated single-fire
      events appear as high-SNR detections.  Setting noise_floor=0.15 (a
      typical value for binary mode) ensures a single fire in the widest
      boxcar window gives SNR < 1, while real FRB clusters (many fires) still
      produce large SNR well above any reasonable threshold.
      0.0 (default) disables the floor — pure per-row statistics used.

    min_smearing_factor:
      Lower bound on the boxcar width at each DM, expressed as a fraction of the
      intra-channel dispersion smearing at that DM.  A candidate with boxcar width
      smaller than the smearing floor is physically implausible — the pulse must be
      at least as wide as the channel's own smearing.  0.0 (default) disables the
      floor and leaves all base_widths available at every DM.  Recommended: 0.5–1.0
      for binary mode, where noise-driven narrow detections at high DM are common.

    max_smearing_factor:
      Upper bound on the boxcar width at each DM, expressed as a fraction of the
      total band sweep delay at that DM.  Caps the maximum boxcar at
      max_smearing_factor × sweep_samples, which is useful to suppress wide-boxcar
      RFI artifacts that the smearing_factor-driven upper limit would otherwise
      allow.  0.0 (default) disables the cap and leaves smearing_factor as the
      sole upper bound.  Only has an effect when max_smearing_factor < smearing_factor.
    """
    from neurofrb.cython.matched_filters import run_matched_filter_cython
    from .instrument import K_DM

    # Convert to float32
    dm_plane = np.ascontiguousarray(dm_plane, dtype=np.float32)

    n_dm, n_t = dm_plane.shape
    sweep_per_dm = K_DM * (
            1.0 / instrument.f_bot_mhz ** 2 - 1.0 / instrument.f_top_mhz ** 2
    )
    base_widths_set = set(base_widths)

    # Intra-channel smearing: K_DM * dm * delta_f / f_centre^3  (ms per pc/cm^3)
    delta_f_mhz = instrument.bw_mhz / instrument.n_chan
    channel_smear_per_dm = K_DM * delta_f_mhz / instrument.f_centre_mhz ** 3  # ms/(pc/cm^3)

    # Pre-calculate widths for all rows in Python
    row_widths = []
    for k in range(n_dm):
        dm = float(dm_grid[k])
        sweep_samples = int(round(dm * sweep_per_dm / instrument.dt_ms))
        max_width = max(max(base_widths), int(smearing_factor * sweep_samples))

        if min_smearing_factor > 0.0:
            channel_smear_samples = dm * channel_smear_per_dm / instrument.dt_ms
            min_width = max(1, int(min_smearing_factor * channel_smear_samples))
        else:
            min_width = 1

        if max_smearing_factor > 0.0:
            max_width = min(max_width, max(int(max_smearing_factor * sweep_samples), max(base_widths)))
        max_width = max(max_width, min_width)  # ensure at least one valid width
        widths_for_row = sorted(
            w for w in (base_widths_set | {
                w for w in [16, 32, 64, 128, 256, 512, 1024]
                if w <= max_width
            })
            if w >= min_width
        )
        if not widths_for_row:
            widths_for_row = [max_width]

        # Pack into a contiguous int32 array for fast Cython consumption
        row_widths.append(np.array(widths_for_row, dtype=np.int32))

    noise_sigma_val = -1.0 if noise_sigma is None else float(noise_sigma)

    # Create valid mask once in Python to avoid fast-math NaN issues in C
    valid_mask = (~np.isnan(dm_plane)).astype(np.uint8)

    return run_matched_filter_cython(dm_plane, valid_mask, row_widths, noise_sigma_val, float(noise_floor))


def measure_noise_sigma(noise_dm_plane: np.ndarray) -> float:
    """Measure the standard deviation of a noise-only DM-time plane.

    Uses the median absolute deviation as a robust estimator, then converts
    to Gaussian sigma. Skips NaN entries.
    """
    valid = noise_dm_plane[~np.isnan(noise_dm_plane)]
    if len(valid) == 0:
        return 1.0
    median = float(np.median(valid))
    mad = float(np.median(np.abs(valid - median)))
    return 1.4826 * mad


def detection_significance(
    dm_plane_signal: np.ndarray,
    dm_plane_noise: np.ndarray,
    target_dm_idx: int,
    target_t_idx: int,
    dm_window: int = 5,
    t_window: int = 20,
    widths: tuple[int, ...] = (1, 2, 4, 8),
) -> dict:
    """Standardised detection statistic for cross-algorithm comparison.

    Computes a globally-normalised matched filter response and returns:
      - peak_at_target: maximum S/N inside a (DM, t) window centred on target
      - global_noise_max: maximum S/N anywhere on the noise-only plane
      - significance: peak_at_target / global_noise_max (>1 means a detection
        stands above the noise floor)

    The global noise sigma is measured from dm_plane_noise via MAD and used
    to normalise both the signal and noise matched filters identically. This
    is the "fair" matched filter referred to in the design notes.
    """
    sigma = measure_noise_sigma(dm_plane_noise)

    mf_signal = boxcar_matched_filter(dm_plane_signal, widths=widths, noise_sigma=sigma)
    mf_noise = boxcar_matched_filter(dm_plane_noise, widths=widths, noise_sigma=sigma)

    n_dm, n_t = mf_signal.shape
    dm_lo = max(0, target_dm_idx - dm_window)
    dm_hi = min(n_dm, target_dm_idx + dm_window + 1)
    t_lo = max(0, target_t_idx - t_window)
    t_hi = min(n_t, target_t_idx + t_window + 1)

    valid_window = mf_signal[dm_lo:dm_hi, t_lo:t_hi]
    valid_window_finite = valid_window[np.isfinite(valid_window)]
    peak_at_target = float(valid_window_finite.max()) if len(valid_window_finite) else float("nan")

    finite_noise = mf_noise[np.isfinite(mf_noise)]
    global_noise_max = float(finite_noise.max()) if len(finite_noise) else float("nan")

    return {
        "peak_at_target": peak_at_target,
        "global_noise_max": global_noise_max,
        "significance": peak_at_target / global_noise_max if global_noise_max > 0 else float("nan"),
        "noise_sigma_used": sigma,
    }