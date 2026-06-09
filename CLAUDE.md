# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install (includes building the Cython extensions)
pip install -e .

# Build Cython extensions only (required after editing .pyx files)
python setup.py build_ext --inplace

# Run all tests
pytest tests/

# Run a single test
pytest tests/test_correctness.py::test_snd_matches_taylor

# Run the full streaming pipeline on a filterbank file
python scripts/filterbank/run_pipeline_on_fil.py <input.fil> <output.cand> \
    --max-dm 3000 --threshold 6.0 --multi-rate

# Batch processing (multiprocessing, single-rate or multi-rate)
python scripts/filterbank/batch_run_pipeline.py <input_dir> <output_dir> --multi-rate

# Compare SND candidates against Heimdall across a dataset
python scripts/comparisons/compare_pipelines.py <dataset_dir> \
    --output-json comparison.json --output-png comparison.png
```

## Architecture

### Package layout (`neurofrb/`)

The package is a pure-NumPy reference implementation of spike-based dedispersion. No neuromorphic hardware dependencies. The two Cython extensions (`neurofrb/cython/`) provide the performance-critical inner loops; the Python modules are the algorithmic reference.

**Core data flow:**
```
filterbank [n_chan × n_t]
  → preprocess_filterbank()      rfi.py         CPU, optional
  → delta_encode() / multi_rate_encode()  encoders.py    → binary spike raster
  → run_snd()                    cython/snd.py  → DM-time plane [n_dm × n_t]
  → boxcar_matched_filter_dm_scaled_fast()  cython/matched_filters.pyx  → SNR plane
  → _detect_candidates_in_plane_ccl()  streaming.py  → Candidate list
  → temporal_coincidence_veto()  multirate.py   CPU, optional post-filter
```

**Key modules:**

| Module | Role |
|---|---|
| `instrument.py` | `Instrument` dataclass (f_centre, bw, n_chan, dt), `K_DM` constant, `channel_delays_samples()`, `heimdall_dm_grid()` |
| `snd.py` | `SNDPlan` (pre-computed tree tables), Python `run_snd()` — delegates to Cython |
| `cython/snd.py` | Cython-backed `run_snd()` — the fast path called at runtime |
| `cython/snd_kernels.pyx` | `run_cluster_layer_cython`, `combine_node_cython` — leaf and tree combine |
| `cython/matched_filters.pyx` | `run_matched_filter_cython` — O(N) cumsum boxcar over all DM × width |
| `multirate.py` | `MultiRateOrchestrator`, `ScrunchBand`, `auto_scrunch_bands()`, `snd_neuron_state_bytes()`, `snd_synapse_bytes()`, `merge_multiband_candidates()`, `temporal_coincidence_veto()`, `process_filterbank_stream_multirate()` |
| `streaming.py` | `StreamingPipelineConfig`, `process_filterbank_stream()`, `Candidate`, `.cand` I/O |
| `rfi.py` | `preprocess_filterbank()` — MAD channel flagging + zero-DM subtraction |
| `sigproc.py` | `SigprocReader` — chunked `.fil` reader with `iter_chunks()` |
| `encoders.py` | `delta_encode()`, `multi_rate_encode()`, `graded_encode()` |
| `taylor.py` / `fdmt.py` | Reference implementations for comparison; `run_taylor()` / `run_fdmt()` |
| `direct.py` | Brute-force direct dedispersion (ground truth reference) |
| `synthetic.py` | Filterbank generation with injectable dispersed pulses |
| `matched_filters.py` | Reference matched filter for cross-algorithm comparison |
| `power.py` | `PowerModel`, `PowerTracker` — per-stage energy/memory estimation |

### The SND algorithm

SND is a hierarchical delay-and-add tree that computes incoherent dedispersion on binary spike inputs without smearing. The key design constraint is that each spike must contribute to exactly one output (DM, time) cell — unlike FDMT's cumulative-sum initialisation, which spreads a single spike across multiple delta rows and degrades sensitivity on spike inputs.

**Plan construction (`SNDPlan`).** During planning, channels are partitioned into clusters (`cluster_size`, default 4) and the tree structure is pre-computed. The tree levels are stored in `plan.levels` as a list of node dicts, each containing pre-computed integer shift patterns for every DM trial. This is compute-intensive but done once per pipeline configuration.

**Two-layer execution.** `run_snd()` in `cython/snd.py` executes in two phases: (1) leaf clusters — each cluster node sums its `C` channels at their per-DM integer offsets, (2) tree levels — each internal node combines `B` child outputs with DM-specific integer delays via `combine_node_cython`. The ring buffer / history buffer is the `prev_data` list of float32 arrays passed level-to-level.

**Multi-rate pipeline (`multirate.py`).** The `MultiRateOrchestrator` runs one independent SND tree per scrunch band in parallel. Band boundaries are derived from the DM at which intra-channel smearing = S × δt (`auto_scrunch_bands()`). Each band processes a time-scrunched copy of the filterbank at resolution S × δt. After per-band candidate extraction, `merge_multiband_candidates()` deduplicates cross-band sidelobes and `temporal_coincidence_veto()` removes RFI candidates whose DM-index span exceeds a threshold.

### Streaming pipeline

`process_filterbank_stream()` and `process_filterbank_stream_multirate()` process a `.fil` file in overlapping chunks. The overlap size must exceed `max_sweep_samples` (the dispersive delay across the band at max DM). At 408 MHz and DM=3000, this is ~42,500 samples (~5.9 s); chunk sizes of 60,000–100,000 samples are typical. The first chunk is emitted in full; subsequent chunks skip the overlap region to avoid duplicate candidates.

### Candidate format

`.cand` files follow Heimdall's column schema:
```
snr  sample_number  time_s  boxcar_log2  dm_idx  dm  members  first_sample  last_sample  pulse_width_samples
```
Use `write_candidates_cand_format()` / `read_candidates_cand_format()` in `streaming.py`.

### Scripts layout

```
scripts/
  filterbank/
    run_pipeline_on_fil.py   # Main entry point: .fil → .cand
    batch_run_pipeline.py    # Multiprocessing batch runner
    parameter_sweep.py       # Sweep encoding + tree parameters
  comparisons/
    compare_pipelines.py     # SND vs Heimdall aggregate metrics
    _analysis_utils.py       # match_candidates_to_injections() (one-to-one greedy)
    aggregate_comparisons.py
    match_candidates_to_injections.py
    plot_candidates.py
  demos/
    run_demo.py                        # End-to-end demo, all four algorithms
    snd_scrunching_pipeline_demo.ipynb # Multi-rate pipeline walkthrough
    plot_sdg_resource_scaling.py       # Neuron/synapse count scaling plots
  paper/                               # Figure/table generation scripts
```

### Hardware resource model

`MultiRateOrchestrator.resource_summary()` returns per-band and aggregate resource counts. Key design decisions encoded in the model:

**Neuron state** (`snd_neuron_state_bytes()`): SND neurons hard-reset every timestep (no leaky membrane), so persistent state = accumulator + threshold constant only. Bit widths are rounded to hardware-natural sizes {1, 2, 4, 8} bits:
- Binary (Mode A): 4 bits accumulator + 4 bits threshold = **1 byte/neuron**
- Graded (Mode B, cap ≤ 15): 8 bits accumulator + 4 bits threshold = **2 bytes/neuron**
- Float (Mode C): float32 accumulator + float32 threshold = **8 bytes/neuron**

Encoders and matched filters always use full float32 and are NOT covered by this function.

**Synapse** (`snd_synapse_bytes()`): SND synapses carry no learned weight (always accumulate by 1). The only variable field is the ring-buffer read offset (delay index). Bit width is sized to `SNDPlan.max_delay_samples()`, rounded to hardware-natural bytes:
- Delay field: max delay ~12 bits → **2 bytes** for the NC configuration
- Routing key: **4 bytes** (SpiNNaker 2 hardware floor; Loihi 2 is ~2 bytes)
- Total: **6 bytes/synapse** (vs 8 for a generic SNN synapse with weight)

`report_plan(bytes_per_neuron, bytes_per_synapse)` and `resource_report(output_bits, bytes_per_neuron, bytes_per_synapse)` accept these values directly for custom estimates.

**History buffer** (`history_buffer_bytes()`): the dominant memory cost. Bit width set by tree mode:
- Binary: 1 bit/entry
- Graded: 4 bits/entry
- Float: 32 bits/entry

### Cython rebuild

After editing any `.pyx` file, rebuild with `python setup.py build_ext --inplace`. The `.so` files and generated `.c` files live in `neurofrb/cython/`.

### Default instrument

`Instrument()` defaults to the Northern Cross (Medicina, Italy): 408 MHz centre, 16 MHz bandwidth, 1024 channels, 0.138 ms sampling. The DM search range is 10–3000 pc cm⁻³ with 3435 Heimdall-spaced trials. For quick tests, use `Instrument(n_chan=64, t_total_ms=200)`.

### Injection truth format

Injection files for evaluation are JSON with keys `dm` (pc cm⁻³), `t0_s` (seconds from file start), `width_ms`, `snr`. Either a bare list or `{"injections": [...]}`. Passed to `match_candidates_to_injections()` which uses one-to-one greedy assignment by candidate SNR.
