# neurofrb

Spike-based incoherent dedispersion pipeline for real-time FRB detection on neuromorphic hardware. Implements SND (Sparse Delay-line Graph), a new tree-based dedispersion algorithm designed for spike inputs, alongside reference implementations of Taylor tree and FDMT for comparison. All compute runs in NumPy — no neuromorphic hardware dependencies.

---

## Install

```bash
# Install with Cython extensions (required for performance)
pip install -e .

# Rebuild Cython extensions after editing any .pyx file
python setup.py build_ext --inplace

# Verify
pytest tests/
```

Python ≥ 3.10, NumPy ≥ 1.24, SciPy, Matplotlib. Cython ≥ 3.0 for the fast path.

---

## Quick start

```bash
# Run the full streaming pipeline on a SIGPROC filterbank
python scripts/filterbank/run_pipeline_on_fil.py input.fil output.cand \
    --max-dm 3000 --threshold 6.0 --multi-rate

# Batch processing across a directory
python scripts/filterbank/batch_run_pipeline.py input_dir/ output_dir/ --multi-rate

# Basic algorithm demo (all four methods, synthetic injection, comparison plot)
python scripts/demos/run_demo.py
```

---

## What's in the box

**Core library (`neurofrb/`)**

| Module | Role |
|---|---|
| `instrument.py` | `Instrument` dataclass, dispersion math, `heimdall_dm_grid()` |
| `snd.py` | `SNDPlan` construction and Python `run_snd()` |
| `cython/snd.py`, `snd_kernels.pyx` | Cython-backed fast path (leaf clusters + tree combine) |
| `cython/matched_filters.pyx` | O(N) cumsum boxcar matched filter over full DM × width plane |
| `multirate.py` | Multi-rate orchestrator: auto scrunch bands, per-band SND, candidate merge + veto |
| `streaming.py` | `StreamingPipelineConfig`, `process_filterbank_stream()`, `.cand` I/O |
| `encoders.py` | `delta_encode()`, `multi_rate_encode()`, `graded_encode()` |
| `rfi.py` | `preprocess_filterbank()` — MAD channel flagging + zero-DM subtraction |
| `sigproc.py` | `SigprocReader` — chunked `.fil` reader |
| `power.py` | `PowerModel`, `PowerTracker` — per-stage energy/memory estimation |
| `taylor.py` / `fdmt.py` | Reference Taylor tree and FDMT (two initialisation modes) |
| `direct.py` | Brute-force direct dedispersion (ground truth) |
| `synthetic.py` | Filterbank generation with injectable dispersed pulses |
| `matched_filters.py` | Reference matched filter for cross-algorithm comparison |

**Scripts**

| Script | Purpose |
|---|---|
| `scripts/filterbank/run_pipeline_on_fil.py` | Main entry point: `.fil` → `.cand` |
| `scripts/filterbank/batch_run_pipeline.py` | Multiprocessing batch runner |
| `scripts/filterbank/parameter_sweep.py` | Sweep encoding + tree parameters over a dataset |
| `scripts/comparisons/compare_pipelines.py` | SND vs Heimdall aggregate comparison |
| `scripts/comparisons/_analysis_utils.py` | `match_candidates_to_injections()` |
| `scripts/comparisons/aggregate_comparisons.py` | Aggregate statistics across comparison runs |
| `scripts/comparisons/plot_candidates.py` | Visualise candidate DM–time planes |
| `scripts/demos/run_demo.py` | End-to-end demo of all four algorithms |
| `scripts/demos/snd_scrunching_pipeline_demo.ipynb` | Multi-rate pipeline walkthrough notebook |
| `scripts/demos/plot_sdg_resource_scaling.py` | SND neuron/synapse count scaling plots |
| `scripts/paper/` | Figure and table generation for the accompanying paper |

**Tests**

`tests/test_correctness.py` — verifies SND matches Taylor tree and FDMT no-smear on identical spike inputs; correctness of multi-rate pipeline and candidate format.

---

## The SND algorithm

Incoherent dedispersion computes, for each DM trial $d$ and time $t$:

$$y_d(t) = \sum_{c=0}^{N_\text{chan}-1} x_c\!\left(t - \delta_c(d)\right)$$

where $\delta_c(d)$ is the integer dispersive delay at channel $c$ and DM $d$. Direct evaluation is $O(N_\text{chan} \times N_\text{DM})$ per timestep.

**SND reduces this to $O(N_\text{chan} \log N_\text{chan})$** by factoring the sum through a hierarchical tree of delay-and-add nodes — the same structure as a Taylor tree, but with two key properties suited to neuromorphic deployment:

1. **Arbitrary DM grids.** SND supports any DM grid (including Heimdall's quasi-geometric spacing) without interpolation. The required integer delays at each tree level are pre-computed during plan construction and stored as configurable per-synapse delays — a native primitive on both SpiNNaker 2 and Loihi 2.

2. **No smearing.** Each input spike contributes to exactly one output (DM, time) cell at every tree level. FDMT's cumulative-sum initialisation spreads a single spike across multiple output bins; for spike inputs this degrades sensitivity. SND avoids this by construction.

**Plan construction** (`SNDPlan`): channels are grouped into clusters (default $C=4$, matching SpiNNaker 2's QPE tile). Per-cluster delay tables are pre-computed for every DM trial. Tree levels ($B=8$ branching factor by default) are built above the leaf clusters.

**Multi-rate pipeline** (`MultiRateOrchestrator`): intra-channel smearing broadens pulses at high DM. Rather than using a single time resolution, the pipeline runs one independent SND tree per scrunch band. Each band covers the DM range where its scrunched resolution $S \times \delta t$ matches the effective pulse width. The scrunch factor doubles at each band boundary, recovering $\sqrt{S}$ in SNR relative to native-rate processing.

For the Northern Cross (408 MHz, 1024 channels, $\delta t = 0.138$ ms), the 5-band pipeline covers DM 10–3000 pc cm⁻³ with scrunch factors $S \in \{1, 2, 4, 8, 16\}$.

**Hardware mapping:** The SND tree maps onto standard SNN primitives with no approximation — ring-buffer neuron state, configurable per-synapse integer delays, hard-reset accumulation. In binary mode (1-bit history buffers), the full 5-band pipeline for the Northern Cross fits in ~10.5 MB, within SpiNNaker 2's 19 MB on-chip SRAM. See `docs/pipeline_architecture.md` for the complete hardware map and power model.

---

## Candidate format

`.cand` files follow Heimdall's column schema for direct comparison:

```
snr  sample_number  time_s  boxcar_log2  dm_idx  dm  members  first_sample  last_sample  pulse_width_samples
```

Use `write_candidates_cand_format()` / `read_candidates_cand_format()` in `streaming.py`.

---

## Comparing against Heimdall

Run Heimdall on each filterbank, then use the comparison scripts:

```bash
# Step 1: SND
python scripts/filterbank/batch_run_pipeline.py dataset/ results/ --multi-rate

# Step 2: Aggregate SND vs Heimdall comparison
python scripts/comparisons/compare_pipelines.py results/ \
    --output-json comparison.json --output-png comparison.png
```

For trial-by-trial comparability, pass `--dm-grid-from-file <heimdall.cand>` to align DM grids.

---

## Documentation

- [`docs/pipeline_architecture.md`](docs/pipeline_architecture.md) — full pipeline description: algorithm, multi-rate design, hardware mapping, power model, Northern Cross configuration
- [`docs/encoding_and_binary_intermediates.md`](docs/encoding_and_binary_intermediates.md) — analysis of encoding modes, binary intermediate activations, noise cascade, operating point recommendations

---

## Default instrument

`Instrument()` defaults to the Northern Cross (Medicina, Italy): 408 MHz centre, 16 MHz bandwidth, 1024 channels, 0.138 ms sampling. For quick tests use `Instrument(n_chan=64, t_total_ms=200)`.
