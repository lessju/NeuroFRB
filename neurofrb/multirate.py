"""Multi-rate (time-scrunching) orchestrator for SND dedispersion.

At high DMs, intra-channel dispersion smearing spreads each pulse over multiple
native time samples. Running SND at native time resolution then requires very
wide boxcars, accumulating excess noise. Instead we time-scrunch the input
before encoding — averaging N native samples into one scrunched sample — so the
smearing occupies O(1) scrunched samples, exactly as Heimdall does.

On neuromorphic hardware this maps naturally: encoding neurons for a scrunched
band have a longer integration window (membrane time constant ∝ scrunch_factor).
The raw data is broadcast to all encoder sets in parallel; each set feeds its
own SND tree.

Architecture
------------
Raw data ──broadcast──► encoder set S=1  ──► SND tree for DM [0,   DM_1)
                       ► encoder set S=4  ──► SND tree for DM [DM_1, DM_2)
                       ► encoder set S=16 ──► SND tree for DM [DM_2, DM_max]
                                    ↓
                          per-tree matched filter + candidate detection
                                    ↓
                          candidate merger (align to native sample indices)
"""

import copy
from dataclasses import dataclass
import math
import numpy as np

from .instrument import Instrument, K_DM, channel_delays_samples
from .snd import SNDPlan, make_cluster_partition
from .encoders import encode
from .matched_filters import boxcar_matched_filter_dm_scaled_fast
from .streaming import _detect_candidates_in_plane_ccl


# ---------------------------------------------------------------------------
# Neuron state sizing
# ---------------------------------------------------------------------------

def _round_to_hw_bits(n: int) -> int:
    """Round a bit-count up to the nearest hardware-natural width: 1, 2, 4, or 8."""
    for w in (1, 2, 4, 8):
        if n <= w:
            return w
    return 8  # cap; multi-byte handled by caller


def _bits_to_hw_bytes(n_bits: int) -> float:
    """Convert a bit-count to a hardware-natural storage size in bytes.

    For sub-byte widths uses the {1, 2, 4, 8}-bit grid (returnable as a
    fraction of a byte).  For wider values rounds up to the nearest whole byte.
    """
    if n_bits <= 1: return 1 / 8
    if n_bits <= 2: return 2 / 8
    if n_bits <= 4: return 4 / 8
    if n_bits <= 8: return 1
    return math.ceil(n_bits / 8)


def per_level_integer_bits(plan: "SNDPlan") -> list[int]:
    """Hardware-natural history-buffer bit widths for a delta-encoded SND tree.

    Since the delta encoder outputs binary {0, 1} per channel, partial sums at
    each tree level are bounded integers.  Returns the minimum hardware-natural
    storage width (in bits) per level (index 0 = leaf output, index n-1 = root
    output).  Storing these instead of float32 is lossless: the same integer
    values are produced regardless.

    For the NC pipeline (C=4, B=8, 1024 channels):
      level 0 max sum = 4   → 3 bits → 4-bit hw
      level 1 max sum = 32  → 6 bits → 8-bit hw
      level 2 max sum = 256 → 9 bits → 16-bit hw
      level 3 max sum = 1024 → 11 bits → 16-bit hw
    """
    result = []
    max_sum = max(n["chan_end"] - n["chan_start"] for n in plan.levels[0])
    for level_idx, level in enumerate(plan.levels):
        if level_idx > 0:
            max_fanin = 0
            for n in level:
                ct = n.get("combine_table")
                if ct:
                    entry = next(iter(ct.values()), None)
                    if entry is not None:
                        max_fanin = max(max_fanin, len(entry[0]))
            max_sum *= max_fanin
        n_bits = math.ceil(math.log2(max_sum + 1))
        hw_bits = (_round_to_hw_bits(n_bits) if n_bits <= 8
                   else math.ceil(n_bits / 8) * 8)
        result.append(hw_bits)
    return result


def _per_level_counts(plan: "SNDPlan") -> tuple[list[int], list[int]]:
    """Per-level (neuron-instance count, synapse count) for a SND tree.

    Returns (neuron_counts, synapse_counts), each a list of length n_levels.

    neuron_counts[l]  = number of (node × DM-trial) pairs at level l.
    synapse_counts[l] = number of ring-buffer reads performed by neurons at
                        level l (each reads from level l-1, or the encoder
                        ring buffer for l=0).
    """
    neuron_counts = [sum(len(n["configs"]) for n in level) for level in plan.levels]
    synapse_counts: list[int] = []
    # Level 0: each leaf cluster reads cluster_width encoder entries per DM trial.
    synapse_counts.append(sum(
        (n["chan_end"] - n["chan_start"]) * len(n["configs"])
        for n in plan.levels[0]
    ))
    for level in plan.levels[1:]:
        total = 0
        for n in level:
            ct = n.get("combine_table")
            if ct:
                entry = next(iter(ct.values()), None)
                arity = len(entry[0]) if entry is not None else 0
                total += arity * len(ct)
        synapse_counts.append(total)
    return neuron_counts, synapse_counts


def snd_synapse_bytes(
    max_delay: int,
    routing_key_bytes: int = 4,
) -> float:
    """Minimum per-synapse SRAM cost for an SND tree connection, in bytes.

    SND synapses have no learned weight (the accumulate-by-1 is implicit), so
    the only variable data per synapse is the ring-buffer read offset (delay).
    The delay field is sized to the actual maximum delay in the tree plan,
    rounded up to a hardware-natural bit width.

    Parameters
    ----------
    max_delay : maximum integer delay value across the full SND plan
        (from ``SNDPlan.max_delay_samples()``).
    routing_key_bytes : source-address overhead per synapse.
        SpiNNaker 2 uses 4-byte multicast routing keys (hardware floor).
        Loihi 2 local axon indices are 13 bits → 2 bytes.
        Default 4 (SpiNNaker 2 conservative).

    Returns
    -------
    bytes per synapse (may be fractional if delay fits in a nibble/2-bit field).
    """
    delay_bytes = _bits_to_hw_bytes(max_delay.bit_length())
    return routing_key_bytes + delay_bytes


def snd_neuron_state_bytes(
    binary_mode: bool,
    graded_cap: int,
    branching_factor: int,
    cluster_size: int,
) -> float:
    """Minimum per-neuron SRAM state for an SND tree node, in bytes.

    SND neurons use a hard reset (accumulator clears every timestep), so there
    is no leaky membrane potential to store.  The only persistent state is the
    accumulator register and the threshold constant.  Bit-widths are rounded to
    the nearest hardware-natural size {1, 2, 4, 8} bits, matching what both
    SpiNNaker 2 (software-defined Cortex-M4F neuron models, fully configurable)
    and Loihi 2 (configurable compartment precision, 8-bit minimum) can realise.

    Encoders and matched filters operate at full float32 precision and are NOT
    covered by this function.

    Returns
    -------
    bytes per neuron (may be fractional, e.g. 0.5 for two neurons packed per byte).
    """
    max_fanin = max(branching_factor, cluster_size)

    if binary_mode:
        # Accumulator: sum of B binary {0,1} inputs; max = branching_factor (or
        # cluster_size for leaf nodes).  Threshold K_I in the same range.
        acc_bits = _round_to_hw_bits(max_fanin.bit_length())   # e.g. 8→4 bits
        thr_bits = _round_to_hw_bits(max_fanin.bit_length())   # same range
        return (acc_bits + thr_bits) / 8                       # 1 byte for B=8

    if graded_cap > 0:
        # Accumulator: sum of B graded inputs each ≤ cap; max = B × cap.
        # Threshold constant stored at cap's natural bit width.
        # Use _bits_to_hw_bytes for the accumulator — it handles multi-byte fields
        # correctly (e.g. cap=255, B=8 → acc_max=2040 → 11 bits → 2 bytes).
        acc_max = max_fanin * graded_cap                       # e.g. 120 for B=8, cap=15
        acc_bytes = _bits_to_hw_bytes(acc_max.bit_length())    # 7 → 1 B; 11 → 2 B
        thr_bits  = _round_to_hw_bits(graded_cap.bit_length()) # 15 → 4 bits; 255 → 8 bits
        thr_bytes = _bits_to_hw_bytes(thr_bits)                # 4 bits → 0.5 B; 8 bits → 1 B
        return math.ceil(acc_bytes + thr_bytes)                # 2 B (cap≤15); 3 B (cap=255)

    # Float mode: float32 accumulator + float32 threshold = 8 bytes.
    return 8.0


# ---------------------------------------------------------------------------
# History buffer computation
# ---------------------------------------------------------------------------

def compute_neuron_history_depths(
    plan: "SNDPlan",
) -> tuple[list[list[np.ndarray]], int]:
    """Compute exact per-neuron inter-level buffer depth for pipelined hardware.

    In a pipelined SND implementation each level-L neuron must hold a ring
    buffer of its past output values so that level-(L+1) parents can read them
    with the required time shift.  The minimum buffer depth for a given neuron
    is the maximum shift any parent config will ever request from it.

    The cluster (level-0) input channels each need a ring buffer of depth
    cluster_input_depth — the largest offset read from the spike input by any
    cluster config.

    Parameters
    ----------
    plan : SNDPlan — the pre-built tree.

    Returns
    -------
    depths : list[level] of list[node] of np.ndarray[n_configs] (int64)
        depths[L][node_i][cid] = buffer depth in scrunched samples needed
        by the neuron at (level L, node node_i, config cid).
        Root-level neurons always have depth 0 (no parents consume them).
    cluster_input_depth : int
        Buffer depth needed per input channel (spike ring buffer).
    """
    depths: list[list[np.ndarray]] = [
        [np.zeros(len(node["configs"]), dtype=np.int64) for node in level]
        for level in plan.levels
    ]

    for L in range(1, plan.n_levels):
        for parent_node in plan.levels[L]:
            ct = parent_node.get("combine_table")
            if ct is None:
                continue
            for _parent_cid, (child_cids, child_shifts, child_indices) in ct.items():
                for child_node_idx, child_cid, shift in zip(
                    child_indices, child_cids, child_shifts
                ):
                    arr = depths[L - 1][child_node_idx]
                    if shift > arr[child_cid]:
                        arr[child_cid] = shift

    cluster_input_depth = max(
        (int(node["patterns_arr"].max()) if node["patterns_arr"].size > 0 else 0)
        for node in plan.levels[0]
    )
    return depths, cluster_input_depth


def history_buffer_bytes(
    plan: "SNDPlan",
    n_chan: int,
    output_bits: int = 16,
    input_bits: int = 8,
    per_level_output_bits: "list[int] | None" = None,
) -> tuple[int, int, int]:
    """Total history buffer memory for a pipelined SND tree.

    Parameters
    ----------
    plan : SNDPlan
    n_chan : int — number of input channels (for the spike ring buffer).
    output_bits : int — bits per sample in inter-level delay buffers.
        32 for float mode (float32 accumulation).
        1  for binary mode (1-bit packed; byte-rounded per ring buffer).
        N  for graded mode where N = _round_to_hw_bits(ceil(log2(graded_cap+1))):
           cap ≤ 15 → 4 bits; cap ≤ 127 → 8 bits.  Pass 4 for cap=15 legacy.
        Ignored when per_level_output_bits is supplied.
    input_bits : int — bits per channel per sample in the spike ring buffer.
        1 = bit-packed (default; encoder output is always 0/1, so 8 spikes per byte).
        8 = byte-aligned (conservative; 8× larger than bit-packed).
    per_level_output_bits : list[int] | None — if provided, overrides output_bits
        with a per-level bit width (index 0 = leaf level).  Use
        per_level_integer_bits(plan) to generate lossless integer-optimised widths.

    Returns
    -------
    (neuron_history_bytes, spike_input_bytes, total_bytes)
    """
    import math
    depths, cluster_input_depth = compute_neuron_history_depths(plan)
    neuron_bytes = 0
    for level_idx, level_depths in enumerate(depths):
        bits = (per_level_output_bits[level_idx]
                if per_level_output_bits is not None else output_bits)
        for node_depths in level_depths:
            neuron_bytes += sum(math.ceil(int(d) * bits / 8) for d in node_depths)
    spike_bytes = math.ceil(n_chan * cluster_input_depth * input_bits / 8)
    return neuron_bytes, spike_bytes, neuron_bytes + spike_bytes


# ---------------------------------------------------------------------------
# Smearing physics
# ---------------------------------------------------------------------------

def intra_channel_smearing_ms(dm: float, instrument: Instrument) -> float:
    """Intra-channel dispersion smearing at band centre, in ms.

    The smearing of a pulse *within* a single channel due to the channel's
    finite bandwidth df. Grows linearly with DM and cubically with 1/f.
    """
    return K_DM * dm * instrument.delta_f / (instrument.f_centre_mhz ** 3)


def _dm_at_smearing_samples(n_samples: float, instrument: Instrument) -> float:
    """DM at which intra-channel smearing equals n_samples native time steps."""
    return (n_samples * instrument.dt_ms * instrument.f_centre_mhz ** 3
            / (K_DM * instrument.delta_f))


# ---------------------------------------------------------------------------
# Band specification
# ---------------------------------------------------------------------------

def _dm_at_eff_width_samples(n_samples: float, instrument: Instrument,
                              min_pulse_width_ms: float = 0.0) -> float:
    """DM at which the effective pulse width equals n_samples native time steps.

    Effective width = sqrt(smearing(DM)^2 + min_pulse_width_ms^2) = n_samples * dt.
    Solving for smearing and then for DM.  Returns inf if the min_pulse_width
    alone already exceeds n_samples * dt (meaning all DMs qualify).
    """
    target_ms = n_samples * instrument.dt_ms
    radicand = target_ms ** 2 - min_pulse_width_ms ** 2
    if radicand <= 0.0:
        return math.inf
    smearing_ms = math.sqrt(radicand)
    return smearing_ms * instrument.f_centre_mhz ** 3 / (K_DM * instrument.delta_f)


def auto_scrunch_bands(
    dm_max: float,
    instrument: Instrument,
    min_pulse_width_ms: float = 0.0,
) -> list[tuple[int, float, float]]:
    """Derive (scrunch_factor, dm_lo, dm_hi) bands from the SND delay-quantisation criterion.

    For each DM the scrunch factor S is the **largest** power of 2 satisfying:

        S * dt  <=  sqrt(smearing(DM)^2 + min_pulse_width_ms^2)

    This ensures the SND integer-delay quantisation error (±S/2 native samples)
    does not exceed the effective pulse width, preventing signal loss when the
    pulse is narrow relative to the scrunched bin.

    With ``min_pulse_width_ms=0`` (default) the criterion reduces to
    ``S * dt <= smearing(DM)``, which halves the scrunch factor relative to the
    old smearing-only rule (``S * dt <= 2 * smearing``) and limits the
    quantisation error to ±25 % of the smearing at every band boundary.

    Parameters
    ----------
    min_pulse_width_ms : float
        Minimum expected intrinsic FRB pulse width in ms.  Setting this shifts
        the band boundaries for DMs where the intrinsic pulse dominates the
        smearing.  Default 0 is appropriate when the smearing dominates (typical
        for high-DM searches).

    Returns
    -------
    list of (scrunch_factor, dm_lo, dm_hi) sorted by ascending scrunch_factor.
    """
    W = min_pulse_width_ms
    dt = instrument.dt_ms

    # Starting S: largest power of 2 whose scrunched bin fits within W.
    # (If W=0 or W < dt, S starts at 1.)
    s = 1
    while s * 2 * dt <= W:
        s *= 2

    bands: list[tuple[int, float, float]] = []
    dm_lo = 0.0
    while dm_lo < dm_max and s <= 4096:
        # Transition to 2S when eff_width reaches 2S * dt, i.e. when
        # smearing = sqrt((2S*dt)^2 - W^2).
        dm_hi_natural = _dm_at_eff_width_samples(2 * s, instrument, W)
        if dm_hi_natural == math.inf:
            # 2S*dt <= W: always valid — skip straight to 2S.
            s *= 2
            continue
        dm_hi = min(dm_hi_natural, dm_max)
        if dm_hi > dm_lo:
            bands.append((s, dm_lo, dm_hi))
        dm_lo = dm_hi_natural
        s *= 2
    return bands


def manual_scrunch_bands(
    scrunch_factors: list[int],
    dm_max: float,
    instrument: Instrument,
    min_pulse_width_ms: float = 0.0,
) -> list[tuple[int, float, float]]:
    """Assign DM ranges to explicit scrunch factors.

    The boundary between S_i and S_{i+1} is placed at the DM where the
    effective pulse width equals S_i native samples (the quantisation boundary).
    The last factor covers up to dm_max.
    """
    factors = sorted(set(scrunch_factors))
    bands: list[tuple[int, float, float]] = []
    dm_lo = 0.0
    for i, s in enumerate(factors):
        if i < len(factors) - 1:
            dm_hi_natural = _dm_at_eff_width_samples(s, instrument, min_pulse_width_ms)
            dm_hi = min(dm_hi_natural if dm_hi_natural != math.inf else dm_max, dm_max)
        else:
            dm_hi = dm_max
        if dm_hi > dm_lo:
            bands.append((s, dm_lo, dm_hi))
        dm_lo_next = _dm_at_eff_width_samples(s, instrument, min_pulse_width_ms)
        dm_lo = dm_lo_next if dm_lo_next != math.inf else dm_max
        if dm_lo >= dm_max:
            break
    return bands


# ---------------------------------------------------------------------------
# ScrunchBand
# ---------------------------------------------------------------------------

@dataclass
class ScrunchBand:
    """One (scrunch_factor, DM_range) band in the multi-rate pipeline.

    The SNDPlan is built with a modified Instrument where dt_ms is multiplied
    by scrunch_factor, so the tree's internal delay calculations operate in
    scrunched-sample units.
    """
    scrunch_factor: int
    dm_min: float
    dm_max: float
    dm_grid: np.ndarray
    snd_plan: SNDPlan
    instrument_native: Instrument

    @property
    def instrument_scrunched(self) -> Instrument:
        instr = self.instrument_native
        return Instrument(
            f_centre_mhz=instr.f_centre_mhz,
            bw_mhz=instr.bw_mhz,
            n_chan=instr.n_chan,
            dt_ms=instr.dt_ms * self.scrunch_factor,
            t_total_ms=instr.t_total_ms,
        )

    def scrunch_spec(self, spec: np.ndarray) -> np.ndarray:
        """Average scrunch_factor native samples into one scrunched sample."""
        S = self.scrunch_factor
        if S == 1:
            return spec
        n_chan, n_t = spec.shape
        n_t_s = n_t // S
        return spec[:, :n_t_s * S].reshape(n_chan, n_t_s, S).mean(axis=2)

    def max_sweep_samples_native(self) -> int:
        """Max band sweep in native (un-scrunched) samples at this band's dm_max."""
        delays = channel_delays_samples(float(self.dm_grid.max()), self.instrument_native)
        return int(delays.max() - delays.min())

    def max_sweep_samples_scrunched(self) -> int:
        return self.max_sweep_samples_native() // self.scrunch_factor

    def encoder_neuron_count(self) -> int:
        """One integrating encoding neuron per input channel."""
        return self.instrument_native.n_chan

    def resource_report(self, output_bits: int = 16, bytes_per_neuron: float = 16,
                        bytes_per_synapse: float = 8) -> dict:
        plan_report = self.snd_plan.report_plan(bytes_per_neuron=bytes_per_neuron,
                                                bytes_per_synapse=bytes_per_synapse)
        n_chan = self.instrument_native.n_chan
        neuron_hist, spike_hist, total_hist = history_buffer_bytes(
            self.snd_plan, n_chan, output_bits=output_bits, input_bits=1
        )
        return {
            "scrunch_factor": self.scrunch_factor,
            "dt_scrunched_ms": self.instrument_native.dt_ms * self.scrunch_factor,
            "dm_min": self.dm_min,
            "dm_max": self.dm_max,
            "n_dm_trials": len(self.dm_grid),
            "snd_levels": self.snd_plan.n_levels,
            "encoder_neurons": self.encoder_neuron_count(),
            "snd_neurons": plan_report["total_neurons"],
            "snd_leaf_synapses": self.snd_plan.leaf_synapses(),
            "snd_internal_synapses": self.snd_plan.internal_synapses(),
            "snd_synapses": plan_report["total_synapses"],
            "history_neuron_bytes": neuron_hist,
            "history_spike_input_bytes": spike_hist,
            "history_buffer_bytes": total_hist,
            "snd_neuron_synapse_memory_bytes": plan_report["memory_bytes_estimate"],
        }


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class MultiRateOrchestrator:
    """Coordinates multiple SND trees, one per time-scrunch factor.

    Each tree covers a DM sub-range matched to its scrunch factor so that the
    dedispersed time resolution stays close to the intra-channel smearing at
    that DM. Encoding neurons for each band have an integration window equal to
    the scrunch factor (longer membrane time constant on neuromorphic hardware).

    Parameters
    ----------
    instrument : Instrument
        Native (un-scrunched) instrument config.
    dm_grid : np.ndarray
        Full DM trial grid (e.g. from heimdall_dm_grid). Each trial is assigned
        to the band whose scrunch factor matches the smearing at that DM, so
        higher-DM bands naturally receive fewer trials. dm_max is derived from
        dm_grid.max().
    scrunch_factors : list[int] or None
        Explicit powers-of-2 scrunch factors. None → auto-derived from the
        quantisation criterion (see auto_scrunch_bands).
    min_pulse_width_ms : float
        Minimum expected FRB pulse width in ms, used when auto-deriving bands.
        Shifts band boundaries so S stays small enough that the SND quantisation
        error does not exceed the effective (intrinsic + smearing) pulse width.
    max_scrunch_factor : int or None
        Hard cap on the scrunch factor.  Any auto-derived band with S >
        max_scrunch_factor is merged into a band at max_scrunch_factor instead.
        Useful when narrow high-DM pulses are expected: at large S the integer-
        delay quantisation error can exceed half the scrunched bin, causing many
        channels to contribute to the wrong time cell and sharply reducing SNR.
        None (default) applies no cap and uses auto-derived or manual bands as-is.
    minimum_members : int
        Minimum number of pixels in a CCL island to be reported as a candidate.
        The default (10) is intentionally low so that narrow high-DM pulses
        (which produce small islands of 2-3 time bins × a few DM trials) are
        not filtered out.  Increase to reduce false positives from isolated noise.
    cluster_size, branching_factor : int
        Passed to SNDPlan.
    graded_cap : int
        Graded tree mode cap value (mode B).  Each SND node emits
        min(sum_of_inputs, graded_cap) as an integer count; 0 = disabled.
        15 (4-bit) is recommended.  Mutually exclusive with leaf/internal
        thresholds (binary mode).
    encoder_threshold : float
        Sigma threshold for the delta encoder.
    detection_threshold : float
        Matched-filter S/N threshold for candidate emission.
    boxcar_widths_base : tuple[int]
        Base boxcar widths for the matched filter.
    boxcar_smearing_factor : float
        DM-scaled smearing factor for the matched filter.
    dm_cluster_radius, t_cluster_radius : int
        Candidate clustering radii in scrunched samples.
    noise_sigma : float or None
        Fixed noise sigma; None = measure per chunk.
    binary_noise_floor : float
        Per-row sigma floor applied only when binary intermediate mode is
        active (leaf_threshold > 0 or internal_threshold > 0).  For binary
        planes the natural per-row sigma is ~sqrt(p) << 1, so isolated
        single-fire noise events produce SNR >> threshold.  The floor raises
        the effective denominator so that a single fire cannot trigger a
        detection: with floor=0.15 a lone fire in a W=64 window gives
        SNR ≈ 0.8, while a real FRB cluster of ~25 fires gives SNR ≈ 21.
        Default 0.15.  Set to 0.0 to disable.
    """

    def __init__(
        self,
        instrument: Instrument,
        dm_grid: np.ndarray,
        scrunch_factors: list[int] | None = None,
        min_pulse_width_ms: float = 0.0,
        max_scrunch_factor: int | None = None,
        cluster_size: int = 4,
        branching_factor: int = 4,
        encoder_threshold: float = 1.0,
        encode_mode: str = "delta",
        leaf_threshold: int | list[int] = 0,
        internal_threshold: int | list[int] = 0,
        graded_cap: int | list[int] = 0,
        detection_threshold: float = 6.0,
        boxcar_widths_base: tuple = (1, 2, 4, 8),
        boxcar_smearing_factor: float = 0.1,
        dm_cluster_radius: int = 30,
        t_cluster_radius: int = 8,
        minimum_members: int = 10,
        noise_sigma: float | None = None,
        binary_noise_floor: float = 0.15,
        max_spike_occupancy: float = 0.0,
        min_boxcar_smearing_factor: float = 0.0,
        max_boxcar_smearing_factor: float = 0.0,
        min_pulse_width_samples: int = 0,
    ):
        self.instrument = instrument
        self.dm_min = float(dm_grid.min())
        self.dm_max = float(dm_grid.max())
        self.encoder_threshold = encoder_threshold
        self.encode_mode = encode_mode
        # scalar stored for backward-compat; per-band lists set after band construction
        self.leaf_threshold = leaf_threshold if isinstance(leaf_threshold, int) else leaf_threshold[0]
        self.internal_threshold = internal_threshold if isinstance(internal_threshold, int) else internal_threshold[0]
        self.graded_cap = graded_cap if isinstance(graded_cap, int) else graded_cap[0]
        # keep raw arguments to normalise into per-band lists after bands are built
        self._leaf_threshold_arg = leaf_threshold
        self._internal_threshold_arg = internal_threshold
        self._graded_cap_arg = graded_cap
        self.detection_threshold = detection_threshold
        self.boxcar_widths_base = boxcar_widths_base
        self.boxcar_smearing_factor = boxcar_smearing_factor
        self.dm_cluster_radius = dm_cluster_radius
        self.t_cluster_radius = t_cluster_radius
        self.minimum_members = minimum_members
        self.noise_sigma = noise_sigma
        self.binary_noise_floor = binary_noise_floor
        self.max_spike_occupancy = max_spike_occupancy
        self.min_boxcar_smearing_factor = min_boxcar_smearing_factor
        self.max_boxcar_smearing_factor = max_boxcar_smearing_factor
        self.min_pulse_width_samples = min_pulse_width_samples

        if scrunch_factors is None:
            bands_spec = auto_scrunch_bands(self.dm_max, instrument, min_pulse_width_ms)
        else:
            bands_spec = manual_scrunch_bands(scrunch_factors, self.dm_max, instrument,
                                              min_pulse_width_ms)

        # Cap scrunch factors: merge any band with S > max_scrunch_factor into
        # the preceding band at max_scrunch_factor so high-DM trials keep
        # finer time resolution and smaller integer-delay quantisation error.
        if max_scrunch_factor is not None:
            capped: list[tuple[int, float, float]] = []
            for s, lo, hi in bands_spec:
                s_eff = min(s, max_scrunch_factor)
                if capped and capped[-1][0] == s_eff:
                    capped[-1] = (s_eff, capped[-1][1], hi)
                else:
                    capped.append((s_eff, lo, hi))
            bands_spec = capped

        self.bands: list[ScrunchBand] = []
        for idx, (s_factor, dm_lo, dm_hi) in enumerate(bands_spec):
            # Assign DM trials whose values fall within this band's range.
            # The last band takes everything from dm_lo upward so no trial is lost.
            is_last = idx == len(bands_spec) - 1
            if is_last:
                band_dm_grid = dm_grid[dm_grid >= dm_lo]
            else:
                band_dm_grid = dm_grid[(dm_grid >= dm_lo) & (dm_grid < dm_hi)]

            if len(band_dm_grid) == 0:
                continue

            instr_s = Instrument(
                f_centre_mhz=instrument.f_centre_mhz,
                bw_mhz=instrument.bw_mhz,
                n_chan=instrument.n_chan,
                dt_ms=instrument.dt_ms * s_factor,
                t_total_ms=instrument.t_total_ms,
            )
            partition = make_cluster_partition(
                instrument.n_chan, cluster_size, balanced=True
            )
            plan = SNDPlan(
                instr_s, band_dm_grid,
                cluster_partition=partition,
                branching_factor=branching_factor,
            )
            self.bands.append(ScrunchBand(
                scrunch_factor=s_factor,
                dm_min=float(band_dm_grid.min()),
                dm_max=float(band_dm_grid.max()),
                dm_grid=band_dm_grid,
                snd_plan=plan,
                instrument_native=instrument,
            ))

        # Normalise threshold arguments into per-band lists.
        n_bands = len(self.bands)
        self._leaf_thresholds: list[int] = self._normalise_threshold(
            self._leaf_threshold_arg, n_bands, "leaf_threshold")
        self._internal_thresholds: list[int] = self._normalise_threshold(
            self._internal_threshold_arg, n_bands, "internal_threshold")
        self._graded_caps: list[int] = self._normalise_threshold(
            self._graded_cap_arg, n_bands, "graded_cap")

    @staticmethod
    def _normalise_threshold(value: int | list[int], n_bands: int, name: str) -> list[int]:
        if isinstance(value, int):
            return [value] * n_bands
        if len(value) != n_bands:
            raise ValueError(
                f"{name} list length {len(value)} does not match n_bands {n_bands}"
            )
        return list(value)

    @property
    def min_chunk_samples(self) -> int:
        """Minimum native chunk size: max band sweep across all bands + 100."""
        if not self.bands:
            return 8000
        return max(b.max_sweep_samples_native() for b in self.bands) + 100

    # ------------------------------------------------------------------
    # Resource accounting
    # ------------------------------------------------------------------

    def _band_mode(self, band_idx: int) -> str:
        """Return 'binary', 'graded', or 'float' for a specific band.

        graded_cap > 0 takes priority: a band with gcap > 0 is always graded
        even if the stored leaf/internal thresholds are non-zero (which happens
        when a scalar threshold was expanded to a uniform per-band list for a
        mixed-mode configuration).
        """
        if self._graded_caps[band_idx] > 0:
            return "graded"
        if self._leaf_thresholds[band_idx] > 0 or self._internal_thresholds[band_idx] > 0:
            return "binary"
        return "float"

    def _band_output_bits(self, band_idx: int) -> int:
        """Return the history-buffer bit-width for a specific band."""
        mode = self._band_mode(band_idx)
        if mode == "binary":
            return 1
        if mode == "graded":
            return _round_to_hw_bits(math.ceil(math.log2(self._graded_caps[band_idx] + 1)))
        return 32

    def _any_binary(self) -> bool:
        return any(self._band_mode(i) == "binary" for i in range(len(self.bands)))

    def _any_graded(self) -> bool:
        return any(self._band_mode(i) == "graded" for i in range(len(self.bands)))

    def _all_same_mode(self) -> bool:
        return len({self._band_mode(i) for i in range(len(self.bands))}) <= 1

    @staticmethod
    def encoding_resource_params(encode_mode: str) -> dict:
        """Return hardware cost parameters for the given encoding mode."""
        return {
            "delta": dict(streams_per_channel=1, bits_per_leaf_synapse=1,  encoder_state_bytes=0),
            "iaf":   dict(streams_per_channel=1, bits_per_leaf_synapse=1,  encoder_state_bytes=8),
            "thermo":dict(streams_per_channel=5, bits_per_leaf_synapse=1,  encoder_state_bytes=0),
            "float": dict(streams_per_channel=1, bits_per_leaf_synapse=32, encoder_state_bytes=4),
        }.get(encode_mode, dict(streams_per_channel=1, bits_per_leaf_synapse=1, encoder_state_bytes=0))

    def resource_summary(self, verbose: bool = False) -> dict:
        """Return per-band and aggregate resource counts.

        Memory breakdown:
          - encoder_memory:         state per encoding neuron (accumulator + threshold);
                                    encoders and matched filters always use full float32.
          - snd_neuron_synapse_mem: SND neuron state + synapse routing (mode-dependent);
                                    neuron state uses tight bit-width bounds — binary=1 B,
                                    graded=2 B, float=8 B — rounded to {1,2,4,8}-bit widths.
          - history_buffer:         delay-line ring buffers; bit-width depends on tree
                                    mode (A binary=1-bit, B graded=4-bit, C float=32-bit).

        Leaf synapses (channel → SND level-0) scale with encoder streams_per_channel.
        Internal synapses (SND level-1+) are independent of the encoding mode.
        """
        # Three tree modes, each with a different history-buffer bit-width and
        # per-neuron state size.  SND neurons hard-reset every timestep (no leaky
        # integration), so the per-neuron state is just the working accumulator
        # plus a threshold constant — far smaller than a generic LIF neuron.
        if self.bands:
            first_plan = self.bands[0].snd_plan
            branching_factor = first_plan.branching_factor
            cluster_size = (first_plan.cluster_partition[0][1]
                            - first_plan.cluster_partition[0][0])
        else:
            branching_factor, cluster_size = 8, 4
        # Neuron state bytes: use the most expensive mode present for a conservative bound.
        # Priority: float > graded > binary (to avoid underestimating mixed configs).
        any_float  = any(self._band_mode(i) == "float"  for i in range(len(self.bands)))
        any_graded = self._any_graded()
        any_binary = self._any_binary()
        rep_cap = (max(self._graded_caps) if any_graded and not any_float else 0)
        neuron_bytes = snd_neuron_state_bytes(
            binary_mode=(any_binary and not any_graded and not any_float),
            graded_cap=rep_cap,
            branching_factor=branching_factor,
            cluster_size=cluster_size,
        )
        band_reports = [
            b.resource_report(
                output_bits=self._band_output_bits(idx),
                bytes_per_neuron=neuron_bytes,
                bytes_per_synapse=snd_synapse_bytes(b.snd_plan.max_delay_samples()),
            )
            for idx, b in enumerate(self.bands)
        ]
        # Representative history_output_bits for the summary dict (first band's value).
        history_output_bits = self._band_output_bits(0) if self.bands else 32
        enc_params = self.encoding_resource_params(self.encode_mode)
        streams = enc_params["streams_per_channel"]

        total_enc_neurons    = sum(r["encoder_neurons"]  for r in band_reports) * streams
        total_snd_neurons    = sum(r["snd_neurons"]      for r in band_reports)
        total_leaf_syn       = sum(r["snd_leaf_synapses"]     for r in band_reports) * streams
        total_internal_syn   = sum(r["snd_internal_synapses"] for r in band_reports)
        total_synapses       = total_leaf_syn + total_internal_syn
        total_hist_neuron_b  = sum(r["history_neuron_bytes"]       for r in band_reports)
        total_hist_spike_b   = sum(r["history_spike_input_bytes"]  for r in band_reports)
        total_history_b      = sum(r["history_buffer_bytes"]       for r in band_reports)
        total_snd_mem_b      = sum(r["snd_neuron_synapse_memory_bytes"] for r in band_reports)
        total_enc_mem_b      = total_enc_neurons * max(8, enc_params["encoder_state_bytes"])
        total_mem_b          = total_snd_mem_b + total_history_b + total_enc_mem_b

        summary = {
            "encode_mode": self.encode_mode,
            "leaf_threshold": self.leaf_threshold,
            "internal_threshold": self.internal_threshold,
            "leaf_thresholds": self._leaf_thresholds,
            "internal_thresholds": self._internal_thresholds,
            "graded_cap": self.graded_cap,
            "graded_caps": self._graded_caps,
            "history_output_bits": history_output_bits,
            "snd_neuron_state_bytes": neuron_bytes,
            "snd_synapse_bytes_per_synapse": [
                snd_synapse_bytes(b.snd_plan.max_delay_samples()) for b in self.bands
            ],
            "encoder_streams_per_channel": streams,
            "encoder_bits_per_leaf_synapse": enc_params["bits_per_leaf_synapse"],
            "bands": band_reports,
            "n_bands": len(self.bands),
            "total_encoder_neurons": total_enc_neurons,
            "total_snd_neurons": total_snd_neurons,
            "total_leaf_synapses": total_leaf_syn,
            "total_internal_synapses": total_internal_syn,
            "total_snd_synapses": total_synapses,
            "total_history_neuron_bytes": total_hist_neuron_b,
            "total_history_spike_input_bytes": total_hist_spike_b,
            "total_history_buffer_bytes": total_history_b,
            "total_snd_neuron_synapse_memory_bytes": total_snd_mem_b,
            "total_encoder_memory_bytes": total_enc_mem_b,
            "total_memory_bytes": total_mem_b,
        }

        if verbose:
            self._print_resource_summary(summary)
        return summary

    def _print_resource_summary(self, summary: dict) -> None:
        def _fmt(b: int) -> str:
            if b >= 1 << 30: return f"{b / (1 << 30):.2f} GB"
            if b >= 1 << 20: return f"{b / (1 << 20):.2f} MB"
            if b >= 1 << 10: return f"{b / (1 << 10):.2f} KB"
            return f"{b} B"

        def _chips(total_mem_b: int, n_neurons: int, n_syn: int) -> float:
            return max(n_neurons / 152_000, n_syn / 152_000_000, total_mem_b / (19 << 20))

        instr  = self.instrument
        s       = summary
        streams = s["encoder_streams_per_channel"]
        mode    = s["encode_mode"]
        lthr    = s["leaf_threshold"]
        ithr    = s["internal_threshold"]
        lthrs   = s.get("leaf_thresholds", [lthr])
        ithrs   = s.get("internal_thresholds", [ithr])
        gcap    = s.get("graded_cap", 0)
        gcaps   = s.get("graded_caps", [gcap] * len(lthrs))
        bits    = s["encoder_bits_per_leaf_synapse"]

        # Determine per-band modes for display
        def _mode_of(l, i, g):
            if l > 0 or i > 0: return "binary"
            if g > 0: return "graded"
            return "float"

        band_modes = [_mode_of(l, i, g) for l, i, g in zip(lthrs, ithrs, gcaps)]
        unique_modes = list(dict.fromkeys(band_modes))  # ordered unique
        is_mixed = len(unique_modes) > 1

        if is_mixed:
            tree_mode = "mixed  [" + ", ".join(
                f"S{s['bands'][j]['scrunch_factor']}:{m}" if j < len(s['bands']) else m
                for j, m in enumerate(band_modes)
            ) + "]"
            hist_bits = max(
                1 if m == "binary" else
                _round_to_hw_bits(math.ceil(math.log2(g + 1))) if m == "graded" else 32
                for m, g in zip(band_modes, gcaps)
            )
        elif band_modes and band_modes[0] == "binary":
            per_band = (len(set(lthrs)) > 1 or len(set(ithrs)) > 1)
            if per_band:
                l_str = "-".join(str(v) for v in lthrs)
                i_str = "-".join(str(v) for v in ithrs)
                tree_mode = f"A — binary  (leaf=[{l_str}], int=[{i_str}])"
            else:
                tree_mode = f"A — binary  (leaf≥{lthr}, int≥{ithr})"
            hist_bits = 1
        elif band_modes and band_modes[0] == "graded":
            graded_bits = _round_to_hw_bits(math.ceil(math.log2(gcap + 1)))
            tree_mode = f"B — graded  (cap={gcap}, {graded_bits}-bit)"
            hist_bits = graded_bits
        else:
            tree_mode = "C — float"
            hist_bits = 32

        # ── Header ───────────────────────────────────────────────────────────
        print(f"\nMultiRateOrchestrator  —  {len(self.bands)} bands  |  "
              f"DM [{self.dm_min:.0f}, {self.dm_max:.0f}] pc/cm³  |  "
              f"dt={instr.dt_ms:.3f} ms  |  "
              f"encoder={mode} ({streams}×/chan)  |  tree={tree_mode}")

        # ── Per-band table ────────────────────────────────────────────────────
        mode_col = "mode" if is_mixed else ""
        print(f"  {'#':>2} {'S':>4} {'dt(ms)':>7} {'DM range':>16}  "
              f"{'#DM':>5} {'neurons':>8} {'synapses':>9} {'ring buf':>9}"
              + (f"  {'mode':<7}" if is_mixed else ""))
        print("  " + "─" * (72 + (10 if is_mixed else 0)))
        for i, r in enumerate(s["bands"]):
            n_syn = r["snd_leaf_synapses"] * streams + r["snd_internal_synapses"]
            bmode = band_modes[i] if i < len(band_modes) else ""
            print(f"  {i:>2d} {r['scrunch_factor']:>4d} {r['dt_scrunched_ms']:>7.3f} "
                  f"[{r['dm_min']:>5.0f},{r['dm_max']:>6.0f}]  "
                  f"{r['n_dm_trials']:>5d} "
                  f"{r['encoder_neurons']*streams + r['snd_neurons']:>8d} "
                  f"{n_syn:>9d} "
                  f"{_fmt(r['history_buffer_bytes']):>9}"
                  + (f"  {bmode:<7}" if is_mixed else ""))
        print("  " + "─" * (72 + (10 if is_mixed else 0)))

        # ── Neuron / synapse totals ───────────────────────────────────────────
        n_total = s["total_encoder_neurons"] + s["total_snd_neurons"]
        print(f"  Neurons   : {s['total_encoder_neurons']:>7d} enc + "
              f"{s['total_snd_neurons']:>7d} SND  =  {n_total:>7d} total")
        print(f"  Synapses  : {s['total_leaf_synapses']:>7d} leaf ({bits}-bit, ×{streams}) + "
              f"{s['total_internal_synapses']:>7d} internal  =  {s['total_snd_synapses']:>7d} total")
        snd_mem = s["total_snd_neuron_synapse_memory_bytes"] + s["total_encoder_memory_bytes"]
        print(f"  SND+enc memory (neurons & synapses): {_fmt(snd_mem)}")

        # ── History ring-buffer comparison across all three tree modes ────────
        _on_chip  = 19 << 20   # SpiNNaker 2 on-chip SRAM
        spike_b   = s["total_history_spike_input_bytes"]
        # Scale from the current mode's reported neuron bytes to a 32-bit baseline,
        # then scale each comparison row from that baseline (approximate for rounding).
        neuron_b_32 = s["total_history_neuron_bytes"] * 32 // hist_bits

        # Graded bit-width for the comparison row: use the actual cap if set,
        # otherwise default to cap=255 (full 8-bit, as used in the paper).
        _gcap = gcap if gcap > 0 else 255
        _graded_bits = _round_to_hw_bits(math.ceil(math.log2(_gcap + 1)))
        _graded_lbl  = f"B — graded  ({_graded_bits}-bit, cap={_gcap})"

        print(f"\n  History ring-buffer  (spike input: {_fmt(spike_b)}, mode-independent)")
        print(f"  {'Tree mode':<36}  {'ring buf':>9}  {'total mem':>10}  "
              f"{'SpiNNaker 2':>11}")
        print("  " + "─" * 76)
        for _lbl, _bits in [("A — binary  (1-bit packed)", 1),
                             (_graded_lbl, _graded_bits),
                             ("C — float   (32-bit)", 32)]:
            nb       = neuron_b_32 * _bits // 32
            hist_tot = nb + spike_b
            tot_mem  = hist_tot + snd_mem
            c        = _chips(tot_mem, n_total, s["total_snd_synapses"])
            c_str    = "1 chip ✓" if c <= 1.0 else f"~{int(np.ceil(c))} chips"
            sram_str = "on-chip ✓" if hist_tot <= _on_chip else f"DRAM (+{_fmt(hist_tot - _on_chip)})"
            cur      = " ◀" if _bits == hist_bits else ""
            print(f"  {_lbl:<36}  {_fmt(nb):>9}  {_fmt(tot_mem):>10}  "
                  f"{c_str:>8}  {sram_str}{cur}")

    def register_history_buffers(
        self,
        power_tracker,
        output_bits: int | None = None,
        per_band_output_bits: list[int] | None = None,
    ) -> None:
        """Register each band's history ring-buffer in the power tracker.

        Uses 1-bit for binary mode, ceil(log2(cap+1)) bits (hw-rounded) for graded
        mode, and 32-bit for float mode.  Idempotent.

        output_bits: scalar override applied to all bands.
        per_band_output_bits: per-band override list (one entry per band, in band
          order).  Takes precedence over output_bits.  Use in a parameter sweep
          where each band may have a different tree mode.
        """
        for idx, band in enumerate(self.bands):
            if per_band_output_bits is not None:
                bits = per_band_output_bits[idx]
            elif output_bits is not None:
                bits = output_bits
            else:
                bits = self._band_output_bits(idx)
            S = band.scrunch_factor
            rr = band.resource_report(output_bits=bits)
            dt_scrunched_ms = band.instrument_native.dt_ms * S
            power_tracker.record_dram_buffer(
                f"History (S={S})",
                rr["history_buffer_bytes"],
                dt_scrunched_ms,
                n_synapses=rr["snd_synapses"],
                n_neurons=rr["snd_neurons"],
                n_channels=rr["encoder_neurons"],
                output_bits=bits,
            )

    # ------------------------------------------------------------------
    # Chunk processing
    # ------------------------------------------------------------------

    def run_chunk(
        self,
        spec: np.ndarray,
        chunk_sample_offset: int,
        chunk_idx: int,
        native_overlap: int,
        merge_bands: bool = True,
        dm_tol: float = 20.0,
        t_tol_ms: float = 200.0,
        power_tracker=None,
    ) -> list:
        """Process one native-rate filterbank chunk across all bands.

        Returns candidates with sample_number, time_s, first_sample, last_sample
        expressed in native (un-scrunched) sample units.

        Parameters
        ----------
        spec : (n_chan, n_t_native) — native-rate filterbank chunk.
        chunk_sample_offset : native sample index of this chunk's start in file.
        chunk_idx : 0 for the first chunk (no leading overlap to skip).
        native_overlap : overlap with previous chunk in native samples.
        merge_bands : if True (default), run merge_multiband_candidates to
            deduplicate cross-band sidelobe detections before returning.
        dm_tol, t_tol_ms : tolerances forwarded to merge_multiband_candidates.
        """
        from neurofrb.cython.snd import run_snd

        all_candidates = []

        for band_idx, band in enumerate(self.bands):
            gcap      = self._graded_caps[band_idx]
            band_mode = self._band_mode(band_idx)
            # Binary thresholds only apply to binary-mode bands; graded/float bands
            # must receive zero thresholds even if a scalar value was expanded uniformly.
            eff_leaf_thr = self._leaf_thresholds[band_idx] if band_mode == "binary" else 0
            eff_int_thr  = self._internal_thresholds[band_idx] if band_mode == "binary" else 0
            S = band.scrunch_factor
            scrunched = band.scrunch_spec(spec)
            n_t_s = scrunched.shape[1]

            spikes = encode(scrunched, mode=self.encode_mode, threshold=self.encoder_threshold)

            if power_tracker is not None:
                power_tracker.record(
                    f"Encoder (S={S})", spikes,
                    band.instrument_native.n_chan,
                    band.instrument_native.dt_ms * S,
                )

            plane = run_snd(spikes, band.snd_plan,
                            leaf_threshold=eff_leaf_thr,
                            internal_threshold=eff_int_thr,
                            graded_cap=gcap,

                            power_tracker=power_tracker,
                            stage_prefix=f"SND (S={S})")
            del spikes

            if power_tracker is not None:
                n_boxcar = len(self.boxcar_widths_base)
                n_dm = len(band.dm_grid)
                dt_scrunched_ms = band.instrument_native.dt_ms * S
                mf_spikes = int(np.count_nonzero(plane)) * n_boxcar
                mf_neuron_ts = n_dm * n_boxcar * plane.shape[1]
                power_tracker.record_counts(
                    f"MF (S={S})", mf_spikes, mf_neuron_ts,
                    n_dm * n_boxcar, dt_scrunched_ms,
                )

            instr_s = band.instrument_scrunched
            noise_floor = self.binary_noise_floor if band_mode == "binary" else 0.0
            mf, best_w = boxcar_matched_filter_dm_scaled_fast(
                plane, band.dm_grid, instr_s,
                base_widths=self.boxcar_widths_base,
                smearing_factor=self.boxcar_smearing_factor,
                noise_sigma=self.noise_sigma,
                noise_floor=noise_floor,
                min_smearing_factor=self.min_boxcar_smearing_factor,
                max_smearing_factor=self.max_boxcar_smearing_factor,
            )
            del plane

            # Compute the per-band valid output range.
            # For chunk 0: skip the band's own warm-up region (SND delay lines need
            # to be fully loaded before the first output is reliable).
            # For subsequent chunks: native_overlap is the global overlap (set by the
            # widest band).  This band's own sweep is shorter, so (native_overlap -
            # band_max_sweep) native samples at the start are already covered by the
            # previous chunk and must be skipped to avoid duplicate candidates.
            band_max_sweep_native = band.max_sweep_samples_native()
            if chunk_idx == 0:
                valid_lo_s = band_max_sweep_native // S
            else:
                valid_lo_s = max(0, (native_overlap - band_max_sweep_native) // S)
            valid_hi_s = n_t_s

            # Chunk start expressed in scrunched sample units.
            chunk_offset_s = chunk_sample_offset // S

            cands = _detect_candidates_in_plane_ccl(
                mf, best_w, band.dm_grid, self.detection_threshold,
                instr_s, chunk_offset_s, (valid_lo_s, valid_hi_s),
                minimum_members=self.minimum_members,
                min_pulse_width_samples=self.min_pulse_width_samples,
            )
            del mf, best_w

            # Convert all time fields from scrunched → native sample indices.
            for c in cands:
                c.sample_number       *= S
                c.first_sample        *= S
                c.last_sample         *= S
                c.pulse_width_samples *= S
                c.boxcar_log2 = int(round(np.log2(max(1, c.pulse_width_samples))))
                c.time_s = c.sample_number * self.instrument.dt_ms * 1e-3

            all_candidates.extend(cands)

        if merge_bands and len(self.bands) > 1:
            all_candidates = merge_multiband_candidates(
                all_candidates, dm_tol=dm_tol, t_tol_ms=t_tol_ms
            )

        return all_candidates


# ---------------------------------------------------------------------------
# Cross-band candidate deduplication
# ---------------------------------------------------------------------------

def merge_multiband_candidates(
    candidates: list,
    dm_tol: float = 20.0,
    t_tol_ms: float = 200.0,
) -> list:
    """Deduplicate candidates from multiple bands that correspond to the same event.

    A bright pulse can produce off-DM sidelobe detections in bands adjacent to
    the one containing the true DM, because the SND tree response is not perfectly
    localised in DM.  This function groups candidates that are close in (DM, time)
    and keeps only the highest-S/N representative of each group, summing the member
    counts of absorbed candidates into the survivor.

    Parameters
    ----------
    candidates : list of Candidate
        All candidates from all bands (all times in native sample units).
    dm_tol : float
        Maximum DM separation (pc/cm³) to consider two candidates the same event.
        Default 20 pc/cm³ is roughly twice the typical Heimdall DM spacing at
        high DM — wide enough to absorb inter-band sidelobes, tight enough not to
        merge genuinely distinct bursts.
    t_tol_ms : float
        Maximum time separation (ms) to group candidates.  Default 200 ms covers
        pulse widths up to ~scrunch_factor × native dt × 50 samples.

    Returns
    -------
    list of Candidate — one per unique event, highest-S/N representative kept,
    members = sum of all grouped candidates' members.
    """
    if len(candidates) <= 1:
        return list(candidates)

    # Sort descending by S/N: we always retain the brightest representative.
    sorted_cands = sorted(candidates, key=lambda c: c.snr, reverse=True)
    absorbed = [False] * len(sorted_cands)
    result = []

    for i, seed in enumerate(sorted_cands):
        if absorbed[i]:
            continue
        absorbed[i] = True
        group_members = seed.members

        for j in range(i + 1, len(sorted_cands)):
            if absorbed[j]:
                continue
            other = sorted_cands[j]
            if (abs(other.dm - seed.dm) <= dm_tol
                    and abs(other.time_s - seed.time_s) * 1000.0 <= t_tol_ms):
                absorbed[j] = True
                group_members += other.members

        best = copy.copy(seed)
        best.members = group_members
        result.append(best)

    return result


# ---------------------------------------------------------------------------
# RFI mitigation
# ---------------------------------------------------------------------------

def temporal_coincidence_veto(
    candidates: list,
    window_ms: float = 100.0,
    min_dm_span_pc: float = 500.0,
) -> list:
    """Remove candidates that are likely broadband RFI.

    Broadband RFI is detected across the full DM axis simultaneously.
    The veto triggers when candidates within a time window span a wide range
    of DM values (max_dm - min_dm >= min_dm_span_pc pc/cm³), which is the
    signature of truly broadband emission.

    Using physical DM values (pc/cm³) rather than per-band indices makes the
    threshold independent of the number of DM trials per band and works
    correctly after multi-band merging, where each band's candidates carry
    local (per-band) dm_idx values that are not comparable across bands.

    Parameters
    ----------
    candidates : list of Candidate
        Input candidates (any order).
    window_ms : float
        Width of the sliding time window in milliseconds.
    min_dm_span_pc : float
        Minimum DM span (max_dm - min_dm, in pc/cm³) within the window to
        trigger a veto.  500 pc/cm³ ≈ 17% of a 0–3000 pc/cm³ search range.
        Real FRBs cluster within ~50 pc/cm³; broadband RFI spans >1000 pc/cm³.

    Returns
    -------
    list of Candidate — candidates that survived the veto.
    """
    if len(candidates) <= 1:
        return list(candidates)

    window_s = window_ms / 1000.0
    times  = np.array([c.time_s for c in candidates])
    dms    = np.array([c.dm     for c in candidates])

    vetoed = np.zeros(len(candidates), dtype=bool)

    for i in range(len(candidates)):
        in_window = np.abs(times - times[i]) <= window_s / 2.0
        dm_span = float(dms[in_window].max()) - float(dms[in_window].min())
        if dm_span >= min_dm_span_pc:
            vetoed[in_window] = True

    return [c for c, v in zip(candidates, vetoed) if not v]


# ---------------------------------------------------------------------------
# Streaming entry point
# ---------------------------------------------------------------------------

def process_filterbank_stream_multirate(
    sigproc_reader,
    orchestrator: MultiRateOrchestrator,
    chunk_samples: int | None = None,
    progress: bool = True,
    channel_flag_sigma: float = 5.0,
    channel_flag_window: int = 8192,
    veto_window_ms: float = 100.0,
    veto_min_dm_span_pc: float = 500.0,
    zero_dm_threshold_sigma: float | None = None,
    power_tracker=None,
) -> list:
    """Run the multi-rate SND pipeline on a filterbank stream.

    Parameters
    ----------
    sigproc_reader : SigprocReader
    orchestrator : MultiRateOrchestrator — pre-built orchestrator.
    chunk_samples : native chunk size; defaults to 8 × min_chunk_samples.
    progress : print per-chunk progress.
    channel_flag_sigma : MAD threshold for windowed channel flagging (0 to disable).
    channel_flag_window : sub-window size in samples for the MAD channel flagging
        test.  Default 8192 (~1.1 s at NC).  Smaller values catch shorter-duration
        RFI bursts; larger values reduce sensitivity to transients.
    veto_window_ms : time window for temporal coincidence veto (ms).
    veto_min_dm_span_pc : min DM span (max-min, pc/cm³) within the window to
        trigger veto.  500 pc/cm³ ≈ 17% of a 0–3000 range — catches full-band
        RFI while leaving FRB sidelobes (clustered within ~50 pc/cm³) alone.
    zero_dm_threshold_sigma : if set, apply thresholded zero-DM subtraction before
        encoding.  Only subtracts the excess above baseline + N × sigma, leaving
        dispersed pulses essentially untouched.  Recommended value: 5.0.

    Returns list of Candidate objects with all times in native sample units.
    """
    from .rfi import preprocess_filterbank

    native_overlap = orchestrator.min_chunk_samples
    if chunk_samples is None:
        chunk_samples = max(8 * native_overlap, 8000)
    stride = chunk_samples - native_overlap
    if stride <= 0:
        raise ValueError(
            f"chunk_samples={chunk_samples} must exceed "
            f"min_chunk_samples={native_overlap}"
        )

    if power_tracker is not None:
        orchestrator.register_history_buffers(power_tracker)

    all_candidates = []
    chunk_idx = 0
    for sample_start, spec in sigproc_reader.iter_chunks(
        chunk_samples=chunk_samples, overlap_samples=native_overlap,
    ):
        n_t = spec.shape[1]
        if n_t < native_overlap + 100:
            break

        # Pre-dedispersion RFI mitigation (CPU, before encoding)
        spec, _ = preprocess_filterbank(spec,
                                        channel_flag_sigma=channel_flag_sigma,
                                        window_size=channel_flag_window,
                                        zero_dm_threshold_sigma=zero_dm_threshold_sigma,
                                        encoder_threshold=orchestrator.encoder_threshold,
                                        max_spike_occupancy=orchestrator.max_spike_occupancy)

        cands = orchestrator.run_chunk(spec, sample_start, chunk_idx, native_overlap,
                                       power_tracker=power_tracker)
        all_candidates.extend(cands)

        if progress:
            instr = orchestrator.instrument
            t_s = sample_start * instr.dt_ms / 1000.0
            print(f"  chunk {chunk_idx:>3d} sample {sample_start:>8d} "
                  f"({t_s:>6.2f}s): {len(cands):>4d} candidates")
        chunk_idx += 1

    # Post-pipeline: temporal coincidence veto across all chunks
    if veto_window_ms > 0 and veto_min_dm_span_pc > 0:
        all_candidates = temporal_coincidence_veto(
            all_candidates,
            window_ms=veto_window_ms,
            min_dm_span_pc=veto_min_dm_span_pc,
        )

    return all_candidates
