"""Spike encoders for converting filterbank power streams to spike trains.

The basic delta_encode emits one binary spike per channel-sample crossing a
single threshold. The richer encoders below emit multiple parallel streams
per channel, capturing different aspects of the signal (multiple thresholds,
multiple time scales, peak-vs-extended structure). The downstream tree can
then operate on a stack of streams instead of a single binary one.
"""

import numpy as np


def _robust_z_score(spec: np.ndarray) -> np.ndarray:
    """Per-channel z-score using two-pass sigma-clipping.

    Filterbank data is non-Gaussian (power/chi-squared distribution with a
    heavy right tail from RFI).  A single mean/std pass inflates the noise
    estimate and allows outliers to clear the threshold spuriously.

    Two-pass approach:
      1. Compute initial mean and std.
      2. Clip each channel to ±5 initial σ (removes heavy-tail outliers).
      3. Recompute mean and std on the clipped array for a robust estimate.
      4. Apply to the *original* (unclipped) data.

    Cost: ~2× that of a single mean/std pass. Much cheaper than a full sort.
    """
    mu  = spec.mean(axis=1, keepdims=True)
    sg  = spec.std(axis=1, keepdims=True) + 1e-6
    clipped = np.clip(spec, mu - 5.0 * sg, mu + 5.0 * sg)
    mu2 = clipped.mean(axis=1, keepdims=True)
    sg2 = clipped.std(axis=1, keepdims=True) + 1e-6
    return (spec - mu2) / sg2


def float_encode(spec: np.ndarray) -> np.ndarray:
    """Per-channel z-score normalisation with no thresholding.

    Preserves the full analogue signal as float32. The SND tree then acts as a
    plain delay-and-add (Taylor-style), recovering the ~35% SNR that delta
    encoding loses. Use for sensitivity benchmarking or when neuromorphic
    hardware constraints do not apply.
    """
    return _robust_z_score(spec).astype(np.float32)


def delta_encode(spec: np.ndarray, threshold: float = 1.0) -> np.ndarray:
    """Per-channel z-score thresholding -> binary spike raster.

    Each channel is normalised using robust sigma-clipping (see _robust_z_score),
    then thresholded. Output shape matches input.

    threshold is in units of standard deviations. A value of 1.0 keeps roughly
    16% of samples; 1.5 keeps 7%; 2.0 keeps 2.5%.
    """
    z = _robust_z_score(spec)
    return (z > threshold).astype(np.float32)


def iaf_encode(
    spec: np.ndarray,
    threshold: float = 3.0,
    leak: float = 0.0,
) -> np.ndarray:
    """Integrate-and-fire encoder (rectified input, hard reset).

    Each channel accumulates only *positive* z-score excursions (rectified).
    When the accumulator reaches threshold, one spike fires and the accumulator
    resets to zero.  A leak factor in [0, 1) can be applied each step.

    Useful regime: wide, faint pulses where the per-sample per-channel z-score
    is well below 1 but the signal is sustained long enough that the channel
    accumulates enough charge to fire (required: a_per_sample × W_bins ≥ threshold).

    NOT useful for narrow high-DM pulses (W ≲ 2 scrunched bins) where the
    within-channel integration time is too short; use "thermo" mode instead.

    Threshold choice: for Gaussian noise the average step size is E[max(z,0)] =
    φ(0) ≈ 0.40σ, so firing rate ≈ 0.40/threshold.  threshold=3.0 gives ~0.13
    fires/sample (similar to delta at 1σ threshold); threshold=2.0 gives ~0.20.
    """
    z = _robust_z_score(spec)

    n_chan, n_t = z.shape
    out = np.zeros((n_chan, n_t), dtype=np.float32)
    v   = np.zeros(n_chan,        dtype=np.float64)

    for t in range(n_t):
        if leak > 0:
            v *= (1.0 - leak)
        v += np.maximum(z[:, t], 0.0)   # rectified: only accumulate positive z
        fired = v >= threshold
        out[fired, t] = 1.0
        v[fired] = 0.0                  # hard reset: no residual carry-over

    return out


def encode(spec: np.ndarray, mode: str = "delta", threshold: float = 1.0) -> np.ndarray:
    """Dispatch to the requested encoder.

    mode : "delta"  — 1-bit threshold (neuromorphic default)
           "iaf"    — integrate-and-fire
           "thermo" — thermometer code: sum of 5 binary streams at (0, 0.25, 0.5, 0.75, 1.0)σ
           "float"  — full z-score float (sensitivity ceiling)
    threshold only applies to "delta" and "iaf" modes.
    """
    if mode == "float":
        return float_encode(spec)
    if mode == "iaf":
        return iaf_encode(spec, threshold=threshold)
    if mode == "thermo":
        streams = multi_threshold_encode(spec, thresholds=(0.0, 0.25, 0.5, 0.75, 1.0))
        return streams.sum(axis=0)
    # default: "delta"
    return delta_encode(spec, threshold=threshold)


def graded_encode(
    spec: np.ndarray, threshold: float = 1.0, n_bits: int = 4
) -> np.ndarray:
    """Per-channel z-score with quantised graded output.

    Like delta_encode but produces multi-bit values where quantised z-scores
    above the threshold get values 1..2^n_bits-1, scaled by how far above the
    threshold they are. Useful for graded-spike experiments.
    """
    z = _robust_z_score(spec)
    excess = np.clip(z - threshold, 0, None)
    max_val = 2**n_bits - 1
    quantised = np.clip(np.floor(excess * max_val / 5.0), 0, max_val)
    return quantised.astype(np.float32)


def multi_threshold_encode(
    spec: np.ndarray, thresholds: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0)
) -> np.ndarray:
    """Multi-threshold delta encoder. Returns (n_thresholds, n_chan, n_samples).

    Each output stream is a binary spike raster from one threshold. A pulse
    that produces a 3.5σ excursion fires the 1σ, 2σ, and 3σ streams; a 1.2σ
    excursion fires only the 1σ stream. The streams add information about
    pulse strength without losing the binary-spike property.
    """
    z = _robust_z_score(spec)
    out = np.stack([(z > thr).astype(np.float32) for thr in thresholds], axis=0)
    return out


def multi_rate_encode(
    spec: np.ndarray,
    threshold: float = 1.0,
    integration_widths: tuple[int, ...] = (1, 4, 16),
) -> np.ndarray:
    """Multi-rate (multi-time-scale) encoder. Returns (n_widths, n_chan, n_samples).

    For each integration width W, each channel's data is convolved with a
    centred boxcar of width W, the result is z-scored using the *integrated*
    noise statistics (which scale as sqrt(W) for unit-Gaussian noise, so the
    effective noise threshold stays correctly scaled), and thresholded.

    A narrow bright pulse fires the small-W streams strongly; a broad faint
    pulse fires the large-W streams. This captures pulse-width information
    without paying the cost of a full multi-width matched filter at every
    pipeline stage.
    """
    out_streams = []
    for W in integration_widths:
        if W == 1:
            integrated = spec
        else:
            kernel = np.ones(W, dtype=np.float32) / W
            integrated = np.array([
                np.convolve(spec[c], kernel, mode="same")
                for c in range(spec.shape[0])
            ])
        z = _robust_z_score(integrated)
        out_streams.append((z > threshold).astype(np.float32))
    return np.stack(out_streams, axis=0)


def combined_multi_feature_encode(
    spec: np.ndarray,
    thresholds: tuple[float, ...] = (1.0, 2.5),
    integration_widths: tuple[int, ...] = (1, 8),
) -> np.ndarray:
    """Combined multi-threshold and multi-rate encoder.

    Returns (n_features, n_chan, n_samples) where n_features = n_thresholds * n_widths.
    Each feature stream is a binary spike raster for one (threshold, width) combination.

    The default settings give 4 streams: (low-threshold narrow), (low-threshold wide),
    (high-threshold narrow), (high-threshold wide) — a compact feature set covering
    both amplitude and time-scale dimensions.
    """
    streams = []
    for W in integration_widths:
        if W == 1:
            integrated = spec
        else:
            kernel = np.ones(W, dtype=np.float32) / W
            integrated = np.array([
                np.convolve(spec[c], kernel, mode="same")
                for c in range(spec.shape[0])
            ])
        z = _robust_z_score(integrated)
        for thr in thresholds:
            streams.append((z > thr).astype(np.float32))
    return np.stack(streams, axis=0)
