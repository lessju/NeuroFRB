"""Northern Cross instrument parameters and dispersion math.

All algorithms in this package use these parameters by default. They can be
overridden by passing an Instrument instance to most functions.
"""

from dataclasses import dataclass
import numpy as np


# Cold-plasma dispersion constant in (ms * MHz^2) / (pc cm^-3)
K_DM = 4.148808e6


@dataclass
class Instrument:
    """Configuration for the receiver and digital back-end."""

    f_centre_mhz: float = 408.0
    bw_mhz: float = 16.0
    n_chan: int = 1024
    dt_ms: float = 0.138
    t_total_ms: float = 1400.0

    @property
    def f_top_mhz(self) -> float:
        return self.f_centre_mhz + self.bw_mhz / 2

    @property
    def f_bot_mhz(self) -> float:
        return self.f_centre_mhz - self.bw_mhz / 2

    @property
    def delta_f(self) -> float:
        """Width of one channel in MHz."""
        return self.bw_mhz / self.n_chan

    @property
    def n_samples(self) -> int:
        return int(self.t_total_ms / self.dt_ms)

    def channel_freq_top(self, c: int) -> float:
        """Top edge frequency of channel c, with channel 0 at top of band."""
        return self.f_top_mhz - c * self.delta_f

    def channel_freq_bot(self, c: int) -> float:
        return self.channel_freq_top(c) - self.delta_f

    def channel_freq_centre(self, c: int) -> float:
        return self.channel_freq_top(c) - self.delta_f / 2

    def channel_centre_freqs(self) -> np.ndarray:
        """Array of all channel centre frequencies, length n_chan."""
        return np.array([self.channel_freq_centre(c) for c in range(self.n_chan)])


def channel_delays_samples(dm: float, instrument: Instrument) -> np.ndarray:
    """Integer per-channel dispersive delays in samples, top-of-band reference.

    Channel 0 (top of band) has delay 0; lower-frequency channels have positive
    delays representing how much later their signal arrives.
    """
    freqs = instrument.channel_centre_freqs()
    delays_ms = K_DM * dm * (1.0 / freqs**2 - 1.0 / instrument.f_top_mhz**2)
    return np.round(delays_ms / instrument.dt_ms).astype(int)


def dispersive_delay_samples_subband(
    dm: float, c_top: int, c_bot: int, instrument: Instrument
) -> int:
    """Integer delay across a sub-band, in samples.

    c_top is the highest-frequency channel of the sub-band (lowest channel
    index), c_bot is the lowest-frequency channel.
    """
    f_top = instrument.channel_freq_top(c_top)
    f_bot = instrument.channel_freq_bot(c_bot)
    delay_ms = K_DM * dm * (1.0 / f_bot**2 - 1.0 / f_top**2)
    return int(round(delay_ms / instrument.dt_ms))


def dm_for_total_delay_samples(delta_samples: int, instrument: Instrument) -> float:
    """Inverse: DM that produces a given integer total band-sweep in samples."""
    sweep_per_dm = K_DM * (1.0 / instrument.f_bot_mhz**2 - 1.0 / instrument.f_top_mhz**2)
    return delta_samples * instrument.dt_ms / sweep_per_dm


def integer_delta_dm_grid(max_dm: float, instrument: Instrument) -> np.ndarray:
    """The natural FDMT-style DM grid: every integer band-sweep delay in samples.

    Returns a 1D array of DMs. delta=0 -> DM=0; the largest delta is the one
    whose corresponding DM is just below or equal to max_dm.
    """
    sweep_per_dm = K_DM * (1.0 / instrument.f_bot_mhz**2 - 1.0 / instrument.f_top_mhz**2)
    max_delta = int(np.floor(max_dm * sweep_per_dm / instrument.dt_ms))
    deltas = np.arange(max_delta + 1)
    return deltas * instrument.dt_ms / sweep_per_dm


def heimdall_dm_grid(
    max_dm: float,
    instrument: Instrument,
    min_dm: float = 0.0,
    dm_tol: float = 1.05,
    pulse_width_us: float = 40.0,
    f0_mhz: float | None = None,
    df_mhz: float | None = None,
    smear_tol: float | None = None,
) -> np.ndarray:
    """Generate the same widening DM trial list used by Heimdall/dedisp.

    Heimdall delegates DM-list generation to dedisp's ``generate_dm_list``
    helper. This is a direct Python port of that recurrence from
    ``dedisp/src/kernels.cuh``.

    Parameters
    ----------
    max_dm, min_dm:
        DM range in pc cm^-3. The returned list includes ``min_dm`` and may
        include one final trial above ``max_dm``, matching dedisp's
        ``while(last < dm_end) push(next)`` behaviour.
    dm_tol:
        Heimdall's ``-dm_tol`` value. The Heimdall default is 1.25.
    pulse_width_us:
        Heimdall's ``-dm_pulse_width`` value, in microseconds. The Heimdall
        default is 40.
    f0_mhz, df_mhz:
        dedisp channel convention: ``f0`` is the centre frequency of the
        highest-frequency channel and ``df`` is the channel step in MHz.
        Heimdall/dedisp force ``df`` negative. If omitted, these are derived
        from ``instrument``.
    smear_tol:
        Backwards-compatible alias for older code that used this name for
        ``dm_tol``.
    """
    if smear_tol is not None:
        dm_tol = smear_tol
    if dm_tol <= 1.0:
        raise ValueError("Heimdall/dedisp DM tolerance must be greater than 1")
    if max_dm < min_dm:
        raise ValueError("max_dm must be greater than or equal to min_dm")
    if instrument.n_chan <= 0:
        raise ValueError("instrument.n_chan must be positive")

    nchans = instrument.n_chan
    dt_us = instrument.dt_ms * 1000.0
    ti_us = float(pulse_width_us)
    f0 = instrument.channel_freq_centre(0) if f0_mhz is None else float(f0_mhz)
    df = -abs(instrument.delta_f if df_mhz is None else float(df_mhz))

    # dedisp computes at the band centre in GHz:
    #   f = (f0 + ((nchans / 2) - 0.5) * df) * 1e-3
    f_ghz = (f0 + ((nchans / 2.0) - 0.5) * df) * 1e-3
    tol2 = dm_tol * dm_tol
    a = 8.3 * df / (f_ghz * f_ghz * f_ghz)
    a2 = a * a
    b2 = a2 * (nchans * nchans / 16.0)
    c = (dt_us * dt_us + ti_us * ti_us) * (tol2 - 1.0)

    dms = [float(min_dm)]
    while dms[-1] < max_dm:
        prev = dms[-1]
        prev2 = prev * prev
        k = c + tol2 * a2 * prev2
        radicand = -a2 * b2 * prev2 + (a2 + b2) * k
        dm = (b2 * prev + np.sqrt(radicand)) / (a2 + b2)
        dms.append(float(dm))

    return np.array(dms, dtype=float)
