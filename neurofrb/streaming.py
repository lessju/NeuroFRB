"""Chunked SDG processing for filterbank data, with Heimdall-format candidate output.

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
from .encoders import delta_encode
from .matched_filters import boxcar_matched_filter_dm_scaled
from .sdg import SDGPlan # , run_sdg
from neurofrb.cython.sdg import run_sdg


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


@dataclass
class StreamingPipelineConfig:
    """Configuration for the streaming SDG pipeline."""
    instrument: Instrument
    dm_grid: np.ndarray
    chunk_samples: int = 8000
    encoder_threshold: float = 1.0
    detection_threshold: float = 6.0
    boxcar_widths_base: tuple = (1, 2, 4, 8)
    boxcar_smearing_factor: float = 0.1
    dm_cluster_radius: int = 30,
    t_cluster_radius: int = 8,
    cluster_size: int = 4
    branching_factor: int = 4
    sdg_plan: SDGPlan | None = field(default=None)
    noise_sigma: float | None = None  # if None, measured per-chunk

    def __post_init__(self):
        if self.sdg_plan is None:
            from .sdg import make_cluster_partition
            partition = make_cluster_partition(
                self.instrument.n_chan, self.cluster_size, balanced=True,
            )
            self.sdg_plan = SDGPlan(self.instrument, self.dm_grid,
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


def _detect_candidates_in_plane(
        mf_plane: np.ndarray,
        dm_grid: np.ndarray,
        threshold: float,
        instrument: Instrument,
        chunk_sample_offset: int,
        valid_sample_range: tuple,
        dm_cluster_radius: int = 30,
        t_cluster_radius: int = 8,
) -> list:
    candidates = []
    n_dm, n_t = mf_plane.shape
    lo, hi = valid_sample_range

    # Suppress warnings temporarily in case mf_plane contains NaNs
    with np.errstate(invalid='ignore'):
        above = mf_plane > threshold

    if not above.any():
        return candidates

    # OPTIMIZATION 1: Extract indices and values instantly using the boolean mask
    flat_idx = np.argwhere(above)
    flat_vals = mf_plane[above]

    # Sort descending
    order = np.argsort(-flat_vals)
    suppressed = np.zeros((n_dm, n_t), dtype=bool)

    for rank in order:
        k, t = flat_idx[rank]

        if suppressed[k, t] or t < lo or t >= hi:
            continue

        # Define cluster bounding box limits
        kk_lo = max(0, k - dm_cluster_radius)
        kk_hi = min(n_dm, k + dm_cluster_radius + 1)
        tt_lo = max(0, t - t_cluster_radius)
        tt_hi = min(n_t, t + t_cluster_radius + 1)

        # OPTIMIZATION 2: Extract views to avoid repeatedly typing slices
        box_above = above[kk_lo:kk_hi, tt_lo:tt_hi]
        box_suppressed = suppressed[kk_lo:kk_hi, tt_lo:tt_hi]

        # Count members (above-threshold cells in cluster, not yet suppressed)
        cluster_mask = box_above & ~box_suppressed
        members = int(cluster_mask.sum())

        # Find first/last sample in cluster
        cluster_t_indices = np.where(cluster_mask.any(axis=0))[0]
        if len(cluster_t_indices) > 0:
            first_t = tt_lo + int(cluster_t_indices[0])
            last_t = tt_lo + int(cluster_t_indices[-1])
        else:
            first_t = last_t = int(t)

        snr = float(mf_plane[k, t])
        sample_number = chunk_sample_offset + int(t)

        candidates.append(Candidate(
            snr=snr,
            sample_number=sample_number,
            time_s=sample_number * instrument.dt_ms * 1e-3,
            boxcar_log2=-1,
            dm_idx=int(k),
            dm=float(dm_grid[k]),
            members=members,
            first_sample=chunk_sample_offset + first_t,
            last_sample=chunk_sample_offset + last_t,
        ))

        # Suppress entire cluster region
        suppressed[kk_lo:kk_hi, tt_lo:tt_hi] = True

    return candidates


def _detect_candidates_in_plane_ccl(
        mf_plane: np.ndarray,
        dm_grid: np.ndarray,
        threshold: float,
        instrument: Instrument,
        chunk_sample_offset: int,
        valid_sample_range: tuple,
) -> list:
    """Find candidates using Connected Component Labeling (CCL)."""

    candidates = []
    n_dm, n_t = mf_plane.shape
    lo, hi = valid_sample_range

    with np.errstate(invalid='ignore'):
        above = mf_plane > threshold

    if not above.any():
        return candidates

    # NEW: Bridge small gaps in the detection mask
    # A 5x5 structure will bridge gaps up to ~4 pixels wide.
    # Adjust this size based on how fragmented your streaks typically get.
    bridge_structure = np.ones((5, 5), dtype=int)
    above_closed = binary_closing(above, structure=bridge_structure)

    # 1. Group contiguous pixels into numbered features (islands)
    # A 3x3 structure of ones means diagonal connections count as the same feature
    labeled_array, num_features = label(above, structure=np.ones((3, 3), dtype=int))

    # 2. Get the bounding box slices for every feature instantly
    slices = find_objects(labeled_array)

    for i, slc in enumerate(slices):
        feature_idx = i + 1

        # Extract the local bounding box for this feature
        box_mask = labeled_array[slc] == feature_idx

        # CRITICAL: We still pull the actual values from the raw mf_plane!
        box_vals = mf_plane[slc].copy()
        box_vals[~box_mask] = -np.inf

        # Find the local peak within this specific island
        local_k, local_t = np.unravel_index(np.argmax(box_vals), box_vals.shape)

        # Translate local coordinates back to global plane coordinates
        k = slc[0].start + int(local_k)
        t = slc[1].start + int(local_t)

        if t < lo or t >= hi:
            continue

        members = int(box_mask.sum())

        # The time slice directly gives us the footprint duration
        first_t = slc[1].start
        last_t = slc[1].stop - 1

        snr = float(mf_plane[k, t])
        sample_number = chunk_sample_offset + t

        candidates.append(Candidate(
            snr=snr,
            sample_number=sample_number,
            time_s=sample_number * instrument.dt_ms * 1e-3,
            boxcar_log2=-1,  # Or derive from your base_widths logic
            dm_idx=k,
            dm=float(dm_grid[k]),
            members=members,
            first_sample=chunk_sample_offset + first_t,
            last_sample=chunk_sample_offset + last_t,
        ))

    return candidates

def process_filterbank_stream(
    sigproc_reader,
    config: StreamingPipelineConfig,
    progress: bool = True,
) -> list:
    """Run the SDG pipeline on a streaming filterbank, return all candidates.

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

    all_candidates = []
    chunk_idx = 0
    for sample_start, spec in sigproc_reader.iter_chunks(
        chunk_samples=chunk_samples, overlap_samples=overlap,
    ):
        n_t = spec.shape[1]
        if n_t < overlap + 100:
            # Final fragment too small to dedisperse usefully
            break

        # Encode -> spike raster
        spikes = delta_encode(spec, threshold=config.encoder_threshold)

        # Run SDG
        from neurofrb.cython.sdg import run_sdg
        plane = run_sdg(spikes, config.sdg_plan)

        # Matched filter
        # mf = boxcar_matched_filter_dm_scaled(
        #     plane, config.dm_grid, config.instrument,
        #     base_widths=config.boxcar_widths_base,
        #     smearing_factor=config.boxcar_smearing_factor,
        #     noise_sigma=config.noise_sigma
        # )
        from neurofrb.matched_filters import boxcar_matched_filter_dm_scaled_fast
        mf = boxcar_matched_filter_dm_scaled_fast(
            plane, config.dm_grid, config.instrument,
            base_widths=config.boxcar_widths_base,
            smearing_factor=config.boxcar_smearing_factor, noise_sigma=config.noise_sigma
        )

        # Determine valid sample range for emission within this chunk.
        # Non-first chunks: skip the overlap region with the previous chunk.
        # Final chunk: emit up to the end.
        if chunk_idx == 0:
            valid_lo = 0
            valid_hi = n_t
        else:
            valid_lo = overlap
            valid_hi = n_t

        # cands = _detect_candidates_in_plane(
        #     mf, config.dm_grid, config.detection_threshold,
        #     config.boxcar_widths_base, config.boxcar_smearing_factor,
        #     config.instrument, sample_start, (valid_lo, valid_hi),
        # )
        cands = _detect_candidates_in_plane_ccl(mf, config.dm_grid, config.detection_threshold,
                                                config.instrument, sample_start, (valid_lo, valid_hi),)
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

    Heimdall column order:
        snr  sample_number  time_s  boxcar_log2  dm_idx  dm
        members  first_sample  last_sample
    """
    with open(path, "w") as fh:
        for c in candidates:
            fh.write(
                f"{c.snr:.4f}\t{c.sample_number}\t{c.time_s:.6f}\t"
                f"{c.boxcar_log2}\t{c.dm_idx}\t{c.dm:.6f}\t"
                f"{c.members}\t{c.first_sample}\t{c.last_sample}\n"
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
                )
                candidates.append(cand)
            except (ValueError, IndexError):
                continue
    return candidates
