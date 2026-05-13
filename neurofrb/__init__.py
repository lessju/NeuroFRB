"""neurofrb: spike-based FRB dedispersion algorithms.

Provides three SNN dedispersion algorithms for comparison:
    - Taylor tree (taylor.py)
    - FDMT (fdmt.py)
    - SDG: Sparse Delay-line Graph (sdg.py) — the new SNN-optimal algorithm
Plus reference utilities (reference.py) and synthetic data (synthetic.py).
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
    multi_threshold_encode,
    multi_rate_encode,
    combined_multi_feature_encode,
)
from .matched_filters import (
    boxcar_matched_filter,
    boxcar_matched_filter_dm_scaled,
    measure_noise_sigma,
    detection_significance,
)
from .direct import direct_dedisperse, direct_dedisperse_grid
from .taylor import TaylorPlan, run_taylor
from .fdmt import FDMTPlan, run_fdmt
from .sdg import SDGPlan, run_sdg, make_log_dm_grid, make_uniform_dm_grid, make_cluster_partition
from .sdg_gated import GatedSDGPlan, build_gated_plan, run_gated_sdg
from .sigproc import SigprocHeader, SigprocReader, read_sigproc_header
from .rfi import preprocess_filterbank, flag_channels, flag_channels_windowed, zero_dm_filter, thresholded_zero_dm_filter
from .streaming import (
    Candidate,
    StreamingPipelineConfig,
    process_filterbank_stream,
    write_candidates_cand_format,
    read_candidates_cand_format,
)
from .multirate import (
    MultiRateOrchestrator,
    ScrunchBand,
    auto_scrunch_bands,
    manual_scrunch_bands,
    intra_channel_smearing_ms,
    compute_neuron_history_depths,
    history_buffer_bytes,
    merge_multiband_candidates,
    temporal_coincidence_veto,
    process_filterbank_stream_multirate,
)

__version__ = "0.1.0"
