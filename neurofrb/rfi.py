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


def flag_channels_windowed(
    spec: np.ndarray,
    window_size: int,
    threshold_sigma: float = 5.0,
) -> np.ndarray:
    """Return a 2D (n_chan, n_t) bad mask by flagging channels per sub-window.

    Divides the time axis into non-overlapping windows of `window_size` samples.
    Within each window the per-channel variance is compared against the
    cross-channel population using MAD-based outlier detection, flagging both:
      • high-variance windows — short-duration RFI bursts
      • low-variance windows  — ADC saturation / dropout (anomalously constant power)

    Unlike `flag_channels`, this catches transient interference that does not
    dominate the full-chunk statistics and would therefore be missed by a
    global variance test.

    Parameters
    ----------
    spec : (n_chan, n_t) array
    window_size : number of time samples per sub-window.
    threshold_sigma : scaled-MAD threshold applied in both directions.

    Returns
    -------
    mask : (n_chan, n_t) bool array — True where (channel, sample) is flagged.
    """
    n_chan, n_t = spec.shape
    mask = np.zeros((n_chan, n_t), dtype=bool)
    for t0 in range(0, n_t, window_size):
        t1 = min(t0 + window_size, n_t)
        var = spec[:, t0:t1].var(axis=1)
        med = np.median(var)
        mad = np.median(np.abs(var - med))
        sigma = mad * 1.4826
        if sigma > 0:
            hi = med + threshold_sigma * sigma
            lo = max(0.0, med - threshold_sigma * sigma)
            bad = (var > hi) | (var < lo)
        else:
            bad = np.zeros(n_chan, dtype=bool)
        mask[:, t0:t1] = bad[:, np.newaxis]
    return mask


def thresholded_zero_dm_filter(
    spec: np.ndarray,
    threshold_sigma: float = 3.0,
) -> np.ndarray:
    """Subtract the zero-DM signal only where it is anomalously elevated.

    Unlike `zero_dm_filter`, this does NOT unconditionally subtract the mean
    channel power at every time sample.  Instead it:

    1. Computes the zero-DM time series: dm0[t] = mean_over_channels(spec[:, t]).
    2. Estimates the quiescent baseline and spread via median / MAD (robust).
    3. Only subtracts the *excess* above `baseline + threshold_sigma × sigma` at
       each sample.  Samples below the threshold contribute zero subtraction.

    Effect
    ------
    - Broadband impulsive RFI (DM ≈ 0, much brighter than the quiescent level):
      excess is large → most of it is removed.
    - Wide dispersed FRBs at low DM (power distributed across many channels but
      arriving at different times and at modest amplitude): dm0[t] barely
      exceeds the quiescent level → essentially nothing is subtracted.
    - Truly simultaneous, low-DM, narrow FRBs: small excess → small subtraction
      (only the amount that looks like broadband RFI is removed).

    This makes the filter substantially less aggressive than `zero_dm_filter`
    while still suppressing strong broadband impulsive RFI.

    Parameters
    ----------
    spec : (n_chan, n_t) array
    threshold_sigma : number of scaled-MAD units above the median dm0 level to
        start subtracting.  3.0 catches significant broadband bursts without
        touching normal background fluctuations.

    Returns
    -------
    (n_chan, n_t) array (copy) with the anomalous zero-DM excess removed.
    """
    dm0_ts = spec.mean(axis=0)          # (n_t,)
    mu = np.median(dm0_ts)
    mad = np.median(np.abs(dm0_ts - mu))
    sigma = mad * 1.4826
    if sigma > 0:
        excess = np.maximum(dm0_ts - (mu + threshold_sigma * sigma), 0.0)
    else:
        excess = np.zeros_like(dm0_ts)
    return spec - excess[np.newaxis, :]


def flag_high_occupancy_channels(
    spec: np.ndarray,
    encoder_threshold: float,
    max_occupancy: float,
) -> np.ndarray:
    """Return (n_chan,) bool mask of channels whose firing rate exceeds max_occupancy.

    A channel 'fires' when its z-scored value exceeds encoder_threshold.  Channels
    with firing rate > max_occupancy are persistently active RFI sources that
    variance-based flagging misses because their amplitude variance is not anomalous
    — only their threshold-crossing rate is.

    Parameters
    ----------
    spec : (n_chan, n_t) array — preprocessed filterbank chunk (any units).
    encoder_threshold : sigma threshold for a sample to 'fire' (same value as the
        delta encoder threshold).
    max_occupancy : maximum allowed firing rate in [0, 1].

    Returns
    -------
    (n_chan,) bool array — True for channels exceeding max_occupancy.
    """
    mean = spec.mean(axis=1, keepdims=True)
    std = np.maximum(spec.std(axis=1, keepdims=True), 1e-9)
    firing_rate = ((spec - mean) / std > encoder_threshold).mean(axis=1)
    return firing_rate > max_occupancy


def preprocess_filterbank(
    spec: np.ndarray,
    channel_flag_sigma: float = 5.0,
    window_size: int = 8192,
    zero_dm_threshold_sigma: float | None = None,
    encoder_threshold: float = 0.0,
    max_spike_occupancy: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply channel flagging and optional thresholded zero-DM subtraction.

    Intended to run on CPU immediately after reading each chunk, before the
    data reaches the encoder / neuromorphic chip.

    Order of operations
    -------------------
    1. Flag bad channels using windowed MAD variance test (flag_channels_windowed).
       Channels/windows whose variance is an outlier are replaced with the per-time
       mean of surviving channels in that window.  Using fixed-size sub-windows makes
       the test independent of chunk size — transient bursts that would not dominate
       the global variance are still caught in their own window.
    1b. If max_spike_occupancy > 0 and encoder_threshold > 0, flag channels whose
       per-sample firing rate exceeds max_spike_occupancy.  Targets narrowband RFI
       that is not a variance outlier but fires excessively after thresholding.
    2. If zero_dm_threshold_sigma is set, apply thresholded zero-DM subtraction:
       only subtracts the excess above baseline + N × sigma, leaving quiescent
       samples and wide dispersed FRBs essentially untouched.

    Parameters
    ----------
    spec : (n_chan, n_t) float array — raw filterbank chunk.
    channel_flag_sigma : MAD threshold for channel flagging (0 to disable).
    window_size : sub-window length in samples for the windowed MAD test.
        Default 8192 samples (~1.1 s at NC dt=0.138 ms).  Smaller values catch
        shorter-duration RFI bursts; larger values approach the whole-chunk test.
    zero_dm_threshold_sigma : if set, apply thresholded zero-DM subtraction at
        this sigma level.  None (default) disables it.  Recommended: 5.0.
    encoder_threshold : delta-encoder threshold in sigma units.  Required for
        occupancy flagging; ignored if max_spike_occupancy == 0.
    max_spike_occupancy : maximum allowed per-channel firing rate in [0, 1].
        0 (default) disables occupancy flagging.  Recommended: 0.20–0.25.

    Returns
    -------
    clean : (n_chan, n_t) cleaned array (copy of input).
    bad_mask : (n_chan, n_t) bool array — True for every flagged (channel, sample).
    """
    clean = spec.copy()
    n_chan, n_t = spec.shape

    # Step 1: windowed channel flagging — chunk-size-independent
    bad_mask = np.zeros((n_chan, n_t), dtype=bool)
    bad_1d   = np.zeros(n_chan, dtype=bool)
    if channel_flag_sigma > 0:
        win_mask = flag_channels_windowed(clean, window_size,
                                          threshold_sigma=channel_flag_sigma)
        bad_1d = win_mask.any(axis=1)
        if bad_1d.any():
            for t0 in range(0, n_t, window_size):
                t1 = min(t0 + window_size, n_t)
                bad_in_win  = win_mask[:, t0:t1].any(axis=1)
                good_in_win = ~bad_in_win
                if bad_in_win.any():
                    clean[bad_in_win, t0:t1] = (
                        clean[good_in_win, t0:t1].mean(axis=0)
                        if good_in_win.any() else 0.0
                    )
        bad_mask = win_mask

    # Step 1b: occupancy flagging
    if max_spike_occupancy > 0.0 and encoder_threshold > 0.0:
        occ_bad = flag_high_occupancy_channels(clean, encoder_threshold, max_spike_occupancy)
        occ_bad &= ~bad_1d
        if occ_bad.any():
            good_clean = ~bad_1d & ~occ_bad
            clean[occ_bad] = clean[good_clean].mean(axis=0) if good_clean.any() else 0.0
        bad_mask |= occ_bad[:, np.newaxis]

    # Step 2: thresholded zero-DM subtraction
    if zero_dm_threshold_sigma is not None:
        clean = thresholded_zero_dm_filter(clean, threshold_sigma=zero_dm_threshold_sigma)

    return clean, bad_mask
