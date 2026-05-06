"""Pre-dedispersion RFI mitigation for filterbank data.

These functions operate on the raw (n_chan, n_t) power spectrogram *before*
encoding and dedispersion, keeping RFI out of the spike domain entirely.
"""

import numpy as np


def flag_channels(
    spec: np.ndarray,
    threshold_sigma: float = 5.0,
) -> np.ndarray:
    """Return a boolean mask of bad channels (True = bad).

    A channel is flagged when its time-averaged variance is an outlier relative
    to the population.  Robustness against a few very bad channels is achieved
    by using the median and MAD rather than mean and std.

    Parameters
    ----------
    spec : (n_chan, n_t) array
    threshold_sigma : number of scaled-MAD units above the median variance to
        flag.  Default 5.0 is conservative — only persistent, bright RFI.

    Returns
    -------
    bad : (n_chan,) bool array, True where the channel is flagged.
    """
    var = spec.var(axis=1)
    med = np.median(var)
    mad = np.median(np.abs(var - med))
    scaled_mad = mad * 1.4826  # consistent with Gaussian sigma
    return var > med + threshold_sigma * scaled_mad


def zero_dm_filter(spec: np.ndarray) -> np.ndarray:
    """Subtract the mean across all channels at each time sample.

    This removes any signal that is simultaneously present in all channels
    (DM = 0), which is the signature of broadband impulsive RFI.  A real
    dispersed pulse at DM > 0 is affected only at the time samples where it
    overlaps with other channels' copies of itself, so the effect on true
    FRBs is negligible for DM >> 0.

    Parameters
    ----------
    spec : (n_chan, n_t) array

    Returns
    -------
    (n_chan, n_t) array with the DM-0 component removed (copy, input unchanged).
    """
    out = spec - spec.mean(axis=0, keepdims=True)
    return out


def preprocess_filterbank(
    spec: np.ndarray,
    zero_dm: bool = True,
    channel_flag_sigma: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply channel flagging and zero-DM subtraction to a filterbank chunk.

    Intended to run on CPU immediately after reading each chunk, before the
    data reaches the encoder / neuromorphic chip.

    Order of operations
    -------------------
    1. Flag bad channels (high-variance outliers).
    2. Replace flagged channels with the per-time mean of the surviving
       channels so they contribute zero to the zero-DM component.
    3. Optionally subtract the zero-DM (mean-across-channels) time series.

    Parameters
    ----------
    spec : (n_chan, n_t) float array — raw filterbank chunk.
    zero_dm : apply zero-DM subtraction after channel masking.
    channel_flag_sigma : MAD threshold for channel flagging (0 to disable).

    Returns
    -------
    clean : (n_chan, n_t) cleaned array (copy of input).
    bad_mask : (n_chan,) bool array — True for flagged channels.
    """
    clean = spec.copy()
    bad_mask = np.zeros(spec.shape[0], dtype=bool)

    if channel_flag_sigma > 0:
        bad_mask = flag_channels(clean, threshold_sigma=channel_flag_sigma)
        if bad_mask.any():
            good_mean = clean[~bad_mask].mean(axis=0)
            clean[bad_mask] = good_mean

    if zero_dm:
        clean = zero_dm_filter(clean)

    return clean, bad_mask
