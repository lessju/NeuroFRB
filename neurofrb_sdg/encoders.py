"""Spike encoders for converting filterbank power streams to spike trains.

The basic delta_encode emits one binary spike per channel-sample crossing a
single threshold. The richer encoders below emit multiple parallel streams
per channel, capturing different aspects of the signal (multiple thresholds,
multiple time scales, peak-vs-extended structure). The downstream tree can
then operate on a stack of streams instead of a single binary one.
"""

import numpy as np


def delta_encode(spec: np.ndarray, threshold: float = 1.0) -> np.ndarray:
    """Per-channel z-score thresholding -> binary spike raster.

    Each channel is normalised to zero mean and unit standard deviation across
    its time axis, then thresholded. Output shape matches input.

    threshold is in units of standard deviations. A value of 1.0 keeps roughly
    16% of samples; 1.5 keeps 7%; 2.0 keeps 2.5%.
    """
    mean = spec.mean(axis=1, keepdims=True)
    std = spec.std(axis=1, keepdims=True) + 1e-6
    z = (spec - mean) / std
    return (z > threshold).astype(np.float32)


def graded_encode(
    spec: np.ndarray, threshold: float = 1.0, n_bits: int = 4
) -> np.ndarray:
    """Per-channel z-score with quantised graded output.

    Like delta_encode but produces multi-bit values where quantised z-scores
    above the threshold get values 1..2^n_bits-1, scaled by how far above the
    threshold they are. Useful for graded-spike experiments.
    """
    mean = spec.mean(axis=1, keepdims=True)
    std = spec.std(axis=1, keepdims=True) + 1e-6
    z = (spec - mean) / std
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
    mean = spec.mean(axis=1, keepdims=True)
    std = spec.std(axis=1, keepdims=True) + 1e-6
    z = (spec - mean) / std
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
        mean = integrated.mean(axis=1, keepdims=True)
        std = integrated.std(axis=1, keepdims=True) + 1e-6
        z = (integrated - mean) / std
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
    (high-threshold narrow), (high-threshold wide). This is the configuration we
    recommend for the gating front-end.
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
        mean = integrated.mean(axis=1, keepdims=True)
        std = integrated.std(axis=1, keepdims=True) + 1e-6
        z = (integrated - mean) / std
        for thr in thresholds:
            streams.append((z > thr).astype(np.float32))
    return np.stack(streams, axis=0)
