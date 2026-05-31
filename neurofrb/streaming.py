"""Chunked SND processing for filterbank data, with Heimdall-format candidate output.

Processes a filterbank stream in time chunks of a configurable size, with
each chunk overlapping the previous by enough samples to dedisperse the
maximum trial DM. Emits candidates in a structured format compatible with
Heimdall's .cand schema for direct comparison.

The chunking is a deployment compromise: a real neuromorphic system would
consume the spike stream natively without any buffering. On a CPU we cannot
hold the full file plus all dedispersion state in memory, so we chunk.

Candidate schema (matching Heimdall, see Section 4 of the methods paper):
    snr               # detection S/N (matched filter peak)
    sample_number     # sample index of detection in file (high-freq channel)
    time_s            # time in seconds from file start
    boxcar_log2       # log2 of matched filter width in samples
    dm_idx            # index into dm_grid
    dm                # dispersion measure in pc/cm^3
    members           # number of (DM, t, W) trials clustered into this event
    first_sample      # first sample of the event
    last_sample       # last sample of the event
"""

from dataclasses import dataclass, field
from scipy.ndimage import label, find_objects, binary_closing
import numpy as np

from .instrument import Instrument, channel_delays_samples
from .encoders import encode
from .matched_filters import boxcar_matched_filter_dm_scaled_fast
from .rfi import preprocess_filterbank
from .snd import SNDPlan
from neurofrb.cython.snd import run_snd


@dataclass
class Candidate:
    """One detected event."""
    snr: float
    sample_number: int
    time_s: float
    boxcar_log2: int
    dm_idx: int
    dm: float
    members: int = 1
    first_sample: int = 0
    last_sample: int = 0
    pulse_width_samples: int = 0  # best matched-filter width in samples


@dataclass
class StreamingPipelineConfig:
    """Configuration for the streaming SND pipeline."""
    instrument: Instrument
    dm_grid: np.ndarray
    chunk_samples: int = 8000
    encoder_threshold: float = 1.0
    encode_mode: str = "delta"
    leaf_threshold: int = 0
    internal_threshold: int = 0
    graded_cap: int = 0
    detection_threshold: float = 6.0
    boxcar_widths_base: tuple = (1, 2, 4, 8)
    boxcar_smearing_factor: float = 0.1
    cluster_size: int = 4
    branching_factor: int = 4
    snd_plan: SNDPlan | None = field(default=None)
    noise_sigma: float | None = None  # if None, measured per-chunk
    binary_noise_floor: float = 0.15  # sigma floor for sparse binary dm_planes
    min_pulse_width_samples: int = 0  # drop candidates narrower than this (0 = off)

    def __post_init__(self):
        if self.snd_plan is None:
            from .snd import make_cluster_partition
            partition = make_cluster_partition(
                self.instrument.n_chan, self.cluster_size, balanced=True,
            )
            self.snd_plan = SNDPlan(self.instrument, self.dm_grid,
                                    cluster_partition=partition,
                                    branching_factor=self.branching_factor)
        # Maximum dispersive sweep across the band (defines required overlap)
        max_dm = float(self.dm_grid.max())
        delays = channel_delays_samples(max_dm, self.instrument)
        self.max_sweep_samples = int(delays.max() - delays.min())
        if self.chunk_samples <= self.max_sweep_samples + 100:
            raise ValueError(
                f"chunk_samples ({self.chunk_samples}) must exceed max sweep "
                f"({self.max_sweep_samples}) by a healthy margin"
            )


def _detect_candidates_in_plane_ccl(
        mf_plane: np.ndarray,
        best_width_plane: np.ndarray,
        dm_grid: np.ndarray,
        threshold: float,
        instrument: Instrument,
        chunk_sample_offset: int,
        valid_sample_range: tuple,
        minimum_members: int = 100,
        min_pulse_width_samples: int = 0,
) -> list:
    """Find candidates using Connected Component Labeling (CCL)."""

    candidates = []
    n_dm, n_t = mf_plane.shape
    lo, hi = valid_sample_range

    with np.errstate(invalid='ignore'):
        above = mf_plane > threshold

    if not above.any():
        return candidates

    # Bridge small gaps in the detection mask before labeling
    bridge_structure = np.ones((9, 9), dtype=int)
    above_closed = binary_closing(above, structure=bridge_structure)

    # Group contiguous pixels into numbered features; diagonal connections count
    labeled_array, num_features = label(above_closed, structure=np.ones((3, 3), dtype=int))

    # Get bounding box slices for every feature
    slices = find_objects(labeled_array)

    for i, slc in enumerate(slices):
        feature_idx = i + 1

        box_mask = labeled_array[slc] == feature_idx

        # Pull actual values from the raw mf_plane (not the closed mask)
        box_vals = mf_plane[slc].copy()
        box_vals[~box_mask] = -np.inf

        # Find the local peak within this island
        local_k, local_t = np.unravel_index(np.argmax(box_vals), box_vals.shape)

        # Translate local coordinates back to global plane coordinates
        k = slc[0].start + int(local_k)
        t = slc[1].start + int(local_t)

        if t < lo or t >= hi:
            continue

        members = int(box_mask.sum())
        if members < minimum_members:
            continue

        first_t = slc[1].start
        last_t = slc[1].stop - 1

        snr = float(mf_plane[k, t])
        sample_number = chunk_sample_offset + t

        W = int(best_width_plane[k, t])
        if min_pulse_width_samples > 0 and W < min_pulse_width_samples:
            continue
        boxcar_log2 = int(round(np.log2(max(1, W))))

        candidates.append(Candidate(
            snr=snr,
            sample_number=sample_number,
            time_s=sample_number * instrument.dt_ms * 1e-3,
            boxcar_log2=boxcar_log2,
            dm_idx=k,
            dm=float(dm_grid[k]),
            members=members,
            first_sample=chunk_sample_offset + first_t,
            last_sample=chunk_sample_offset + last_t,
            pulse_width_samples=W,
        ))

    return candidates

def process_filterbank_stream(
    sigproc_reader,
    config: StreamingPipelineConfig,
    progress: bool = True,
    channel_flag_sigma: float = 5.0,
    channel_flag_window: int = 8192,
    zero_dm_threshold_sigma: float | None = None,
    power_tracker=None,
) -> list:
    """Run the SND pipeline on a streaming filterbank, return all candidates.

    sigproc_reader is a SigprocReader instance. The reader's instrument
    parameters should match config.instrument (we do not re-validate this
    here; check before calling).
    """
    overlap = config.max_sweep_samples + 100  # small safety margin
    chunk_samples = config.chunk_samples
    stride = chunk_samples - overlap
    if stride <= 0:
        raise ValueError(
            f"chunk_samples={chunk_samples} insufficient for overlap={overlap}"
        )

    if power_tracker is not None:
        import math as _math
        from .multirate import history_buffer_bytes as _history_buffer_bytes, _round_to_hw_bits
        _binary = config.leaf_threshold > 0 or config.internal_threshold > 0
        if _binary:
            _out_bits = 1
        elif config.graded_cap > 0:
            _out_bits = _round_to_hw_bits(_math.ceil(_math.log2(config.graded_cap + 1)))
        else:
            _out_bits = 32
        _, _, hist_bytes = _history_buffer_bytes(
            config.snd_plan, config.instrument.n_chan, output_bits=_out_bits
        )
        power_tracker.record_dram_buffer("History", hist_bytes, config.instrument.dt_ms)

    all_candidates = []
    chunk_idx = 0
    for sample_start, spec in sigproc_reader.iter_chunks(
        chunk_samples=chunk_samples, overlap_samples=overlap,
    ):
        n_t = spec.shape[1]
        if n_t < overlap + 100:
            # Final fragment too small to dedisperse usefully
            break

        # Pre-dedispersion RFI mitigation (CPU, before encoding)
        spec, _ = preprocess_filterbank(spec,
                                        channel_flag_sigma=channel_flag_sigma,
                                        window_size=channel_flag_window,
                                        zero_dm_threshold_sigma=zero_dm_threshold_sigma)

        # Encode -> spike raster
        spikes = encode(spec, mode=config.encode_mode, threshold=config.encoder_threshold)

        if power_tracker is not None:
            power_tracker.record(
                "Encoder", spikes,
                config.instrument.n_chan, config.instrument.dt_ms,
            )

        # Run SND
        plane = run_snd(spikes, config.snd_plan,
                        leaf_threshold=config.leaf_threshold,
                        internal_threshold=config.internal_threshold,
                        graded_cap=config.graded_cap,
                        power_tracker=power_tracker,
                        stage_prefix="SND")
        del spikes

        if power_tracker is not None:
            n_boxcar = len(config.boxcar_widths_base)
            n_dm = len(config.dm_grid)
            mf_spikes = int(np.count_nonzero(plane)) * n_boxcar
            mf_neuron_ts = n_dm * n_boxcar * plane.shape[1]
            power_tracker.record_counts(
                "MF", mf_spikes, mf_neuron_ts,
                n_dm * n_boxcar, config.instrument.dt_ms,
            )

        # Matched filter — returns (snr_plane, best_width_plane)
        binary_mode = config.leaf_threshold > 0 or config.internal_threshold > 0
        mf, best_w = boxcar_matched_filter_dm_scaled_fast(
            plane, config.dm_grid, config.instrument,
            base_widths=config.boxcar_widths_base,
            smearing_factor=config.boxcar_smearing_factor,
            noise_sigma=config.noise_sigma,
            noise_floor=config.binary_noise_floor if binary_mode else 0.0,
        )
        del plane

        # Determine valid sample range for emission within this chunk.
        # Non-first chunks: skip the overlap region with the previous chunk.
        # Final chunk: emit up to the end.
        if chunk_idx == 0:
            valid_lo = 0
            valid_hi = n_t
        else:
            valid_lo = overlap
            valid_hi = n_t

        cands = _detect_candidates_in_plane_ccl(
            mf, best_w, config.dm_grid, config.detection_threshold,
            config.instrument, sample_start, (valid_lo, valid_hi),
            min_pulse_width_samples=config.min_pulse_width_samples,
        )
        all_candidates.extend(cands)

        if progress:
            print(
                f"  chunk {chunk_idx:>3d} starting at sample {sample_start:>8d} "
                f"({sample_start * config.instrument.dt_ms / 1000.0:>6.2f}s): "
                f"{len(cands):>4d} candidates ({n_t} samples)"
            )
        chunk_idx += 1

    return all_candidates


def write_candidates_cand_format(candidates: list, path: str) -> None:
    """Write candidates in Heimdall-compatible .cand format.

    Column order:
        snr  sample_number  time_s  boxcar_log2  dm_idx  dm
        members  first_sample  last_sample  pulse_width_samples
    """
    with open(path, "w") as fh:
        for c in candidates:
            fh.write(
                f"{c.snr:.4f}\t{c.sample_number}\t{c.time_s:.6f}\t"
                f"{c.boxcar_log2}\t{c.dm_idx}\t{c.dm:.6f}\t"
                f"{c.members}\t{c.first_sample}\t{c.last_sample}\t"
                f"{c.pulse_width_samples}\n"
            )


def read_candidates_cand_format(path: str) -> list:
    """Read a .cand file (Heimdall format or our own)."""
    candidates = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 6:
                continue
            try:
                cand = Candidate(
                    snr=float(parts[0]),
                    sample_number=int(parts[1]),
                    time_s=float(parts[2]),
                    boxcar_log2=int(parts[3]),
                    dm_idx=int(parts[4]),
                    dm=float(parts[5]),
                    members=int(parts[6]) if len(parts) > 6 else 1,
                    first_sample=int(parts[7]) if len(parts) > 7 else int(parts[1]),
                    last_sample=int(parts[8]) if len(parts) > 8 else int(parts[1]),
                    pulse_width_samples=int(parts[9]) if len(parts) > 9 else 0,
                )
                candidates.append(cand)
            except (ValueError, IndexError):
                continue
    return candidates