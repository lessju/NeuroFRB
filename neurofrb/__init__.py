"""neurofrb: spike-based FRB dedispersion on neuromorphic hardware.

Core pipeline:
    SigprocReader → preprocess_filterbank → encode → run_snd
    → boxcar_matched_filter_dm_scaled_fast → Candidate list

Key classes:
    MultiRateOrchestrator — multi-band (time-scrunching) pipeline
    StreamingPipelineConfig — single-rate streaming pipeline
    SNDPlan — pre-computed tree structure for SND dedispersion
    Instrument — telescope / filterbank parameters

Reference algorithms (for comparison):
    TaylorPlan / run_taylor — Taylor tree dedispersion
    FDMTPlan   / run_fdmt   — FDMT dedispersion
"""

from .instrument import (
    Instrument,
    K_DM,
    channel_delays_samples,
    heimdall_dm_grid,
    integer_delta_dm_grid,
)
from .synthetic import make_filterbank, inject_frb
from .encoders import (
    encode,
    delta_encode,
    float_encode,
    iaf_encode,
    graded_encode,
    multi_rate_encode,
)
from .matched_filters import (
    boxcar_matched_filter,
    boxcar_matched_filter_dm_scaled,
    boxcar_matched_filter_dm_scaled_fast,
    measure_noise_sigma,
    detection_significance,
)
from .direct import direct_dedisperse, direct_dedisperse_grid
from .taylor import TaylorPlan, run_taylor
from .fdmt import FDMTPlan, run_fdmt
from .snd import SNDPlan, make_log_dm_grid, make_uniform_dm_grid, make_cluster_partition
from .cython.snd import run_snd
from .sigproc import SigprocHeader, SigprocReader, read_sigproc_header
from .rfi import (
    preprocess_filterbank,
    flag_channels,
    flag_channels_windowed,
    flag_high_occupancy_channels,
    thresholded_zero_dm_filter,
)
from .streaming import (
    Candidate,
    StreamingPipelineConfig,
    process_filterbank_stream,
    write_candidates_cand_format,
    read_candidates_cand_format,
)
from .power import PowerTracker, StageFireStats, PowerModel, GpuReference
from .multirate import (
    MultiRateOrchestrator,
    ScrunchBand,
    auto_scrunch_bands,
    manual_scrunch_bands,
    intra_channel_smearing_ms,
    compute_neuron_history_depths,
    history_buffer_bytes,
    per_level_integer_bits,
    _per_level_counts,
    snd_neuron_state_bytes,
    snd_synapse_bytes,
    merge_multiband_candidates,
    temporal_coincidence_veto,
    process_filterbank_stream_multirate,
)

__version__ = "0.1.0"
