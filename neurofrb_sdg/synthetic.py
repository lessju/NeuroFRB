"""Synthetic filterbank generation with injected dispersed pulses."""

import numpy as np
from .instrument import Instrument, K_DM


def inject_frb(
    spec: np.ndarray,
    t0_ms: float,
    dm: float,
    width_ms: float,
    snr: float,
    instrument: Instrument,
) -> np.ndarray:
    """Inject a Gaussian-shaped dispersed pulse in-place, return the spectrogram.

    snr is the integrated S/N of the pulse in the floating-point spectrogram
    (before any spike encoding). The per-channel-per-sample peak amplitude is
    scaled so that, after coherent summation across channels and integration
    over the pulse width, the resulting peak has S/N = snr standard deviations
    above the unit-RMS background noise.
    """
    width_samples = max(1, int(round(width_ms / instrument.dt_ms)))
    peak_amp = snr / np.sqrt(instrument.n_chan * width_samples)
    f_ref = instrument.f_top_mhz
    sigma = width_samples / 2.355  # FWHM = width_ms

    for c in range(instrument.n_chan):
        f = instrument.channel_freq_centre(c)
        delay_ms = K_DM * dm * (1.0 / f**2 - 1.0 / f_ref**2)
        idx = int((t0_ms + delay_ms) / instrument.dt_ms)
        if 0 <= idx < instrument.n_samples - width_samples:
            t_window = np.arange(width_samples) - width_samples / 2
            pulse = peak_amp * np.exp(-(t_window**2) / (2 * sigma**2))
            spec[c, idx : idx + width_samples] += pulse
    return spec


def make_filterbank(
    instrument: Instrument,
    include_frb: bool = True,
    dm_true: float = 100.0,
    snr: float = 30.0,
    t0_ms: float = 100.0,
    width_ms: float = 2.0,
    seed: int | None = None,
) -> np.ndarray:
    """Generate a noise filterbank with an optional injected FRB.

    Returns array of shape (n_chan, n_samples) with unit-Gaussian noise plus
    (if include_frb) a dispersed pulse.
    """
    rng = np.random.default_rng(seed)
    spec = rng.standard_normal((instrument.n_chan, instrument.n_samples)).astype(np.float32)
    if include_frb:
        spec = inject_frb(spec, t0_ms, dm_true, width_ms, snr, instrument)
    return spec
