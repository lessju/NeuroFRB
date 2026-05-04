"""Reference implementation

Provides direct per-DM dedispersion (the brute-force ground truth) and a
matched filter that uses globally-measured noise statistics. The "fair"
matched filter is the one all SNN algorithms should be compared against, so
that differences in detection performance reflect algorithmic differences
and not normalisation artefacts.
"""

import numpy as np
from .instrument import Instrument, channel_delays_samples


def direct_dedisperse(stream: np.ndarray, dm: float, instrument: Instrument) -> np.ndarray:
    """Brute-force incoherent dedispersion at a single trial DM.

    stream is (n_chan, n_samples). Returns 1D dedispersed time series of length
    n_samples - max_delay, normalised by sqrt(n_chan) so that for unit-Gaussian
    input the output has unit RMS.
    """
    delays = channel_delays_samples(dm, instrument)
    delays -= delays.min()
    max_d = int(delays.max())
    n_out = instrument.n_samples - max_d
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    out = np.zeros(n_out, dtype=np.float32)
    for c in range(instrument.n_chan):
        d = int(delays[c])
        out += stream[c, d : d + n_out]
    return out / np.sqrt(instrument.n_chan)


def direct_dedisperse_grid(
    stream: np.ndarray, dm_grid: np.ndarray, instrument: Instrument
) -> np.ndarray:
    """Direct dedispersion at every trial DM in a grid.

    Returns (n_dm, n_samples) array. Each row uses the maximum valid time
    range for that DM; positions beyond the row's valid length are NaN.
    """
    n_dm = len(dm_grid)
    n_t = instrument.n_samples
    out = np.full((n_dm, n_t), np.nan, dtype=np.float32)
    for k, dm in enumerate(dm_grid):
        ts = direct_dedisperse(stream, dm, instrument)
        out[k, : len(ts)] = ts
    return out
