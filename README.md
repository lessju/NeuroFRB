# neurofrb_sdg

Spike-based dedispersion algorithms for FRB detection on neuromorphic hardware. Provides a clean reference implementation of Taylor tree, FDMT (with two initialisation modes), and SDG — a new Sparse Delay-line Graph algorithm designed for spike inputs from the ground up.

This package is the supporting code for the NEURO-FRB methods paper. It is intentionally `numpy`-only, no PyTorch, no neuromorphic-hardware dependencies — the goal is a clean reference any reviewer can install, run, and reason about.

## Quick start

```bash
git clone <wherever-you-put-this>
cd neurofrb_sdg
pip install -e .
pip install pytest matplotlib

# Verify everything is wired up
pytest tests/

# Run the basic demo
python scripts/run_demo.py

# Activity gating demonstration
python scripts/run_activity_gating_demo.py

# Full sensitivity sweep (10-20 minutes on a laptop)
python scripts/run_sensitivity_sweep.py
```

## What's in the box

| File | What it does |
|---|---|
| `neurofrb_sdg/instrument.py` | Northern Cross parameters, dispersion math, integer-δ DM grid |
| `neurofrb_sdg/synthetic.py` | Filterbank generation with injectable dispersed FRB pulses |
| `neurofrb_sdg/encoders.py` | Spike encoders (delta, graded, multi-threshold, multi-rate) |
| `neurofrb_sdg/reference.py` | Direct dedispersion + fixed and DM-scaled matched filter |
| `neurofrb_sdg/taylor.py` | Taylor tree dedispersion (graded mode) |
| `neurofrb_sdg/fdmt.py` | FDMT with both `cumsum` and `no_smear` initialisation |
| `neurofrb_sdg/sdg.py` | SDG: the new algorithm |
| `neurofrb_sdg/sdg_gated.py` | Activity-gated SDG (research direction; see methods paper §8) |
| `neurofrb_sdg/sigproc.py` | SIGPROC `.fil` reader (header parser + chunked reader) |
| `neurofrb_sdg/streaming.py` | Streaming SDG processor with Heimdall-format `.cand` output |
| `tests/test_correctness.py` | Unit tests |
| `scripts/run_pipeline_on_fil.py` | **Main entry point**: `.fil` → `.cand` |
| `scripts/run_demo.py` | End-to-end demo of all four algorithms (matched-filter plots) |
| `scripts/run_sensitivity_sweep.py` | Multi-realisation S/N sweep |
| `scripts/run_roc.py` | ROC curves: TP rate vs FP rate, sweeping detection threshold |
| `scripts/run_dm_time_accuracy.py` | DM and time recovery accuracy |
| `scripts/run_subgrid_sensitivity.py` | Sensitivity penalty when injection DM falls between trial DMs |
| `scripts/run_width_recovery.py` | Pulse width recovery |
| `scripts/run_rfi_sweep.py` | Detection vs FP rate as synthetic RFI severity increases |
| `scripts/match_candidates_to_injections.py` | TP/FP labelling against an injection truth file |
| `scripts/compare_pipelines.py` | Aggregate SDG vs Heimdall metrics across a dataset |
| `scripts/run_activity_gating_demo.py` | Quiet-sky vs FRB compute usage demonstration |
| `scripts/_sensitivity_one_run.py` | Subprocess helper for the sweep |
| `scripts/_analysis_utils.py` | Shared helpers for the analysis scripts |

---

## Running the comparison against Heimdall

The expected dataset layout for `compare_pipelines.py` is one directory containing one trio per filterbank:

```
dataset/
  obs_001.fil
  obs_001.injections.json
  obs_001_heimdall.cand    # produced by Heimdall (run separately)
  obs_001_sdg.cand         # produced by run_pipeline_on_fil.py
  obs_002.fil
  ...
```

The injection truth file is JSON, either a list of dicts or a `{"injections": [...]}` wrapper, with keys `dm` (pc cm⁻³), `t0_s` (seconds from file start), `width_ms`, and `snr`. See `scripts/_analysis_utils.py`.

End-to-end:

```bash
# Step 1: Heimdall on each file
for f in dataset/*.fil; do
  base=${f%.fil}
  heimdall -f "$f" -dm 0 3000 -boxcar_max 512 -output_dir "$(dirname $f)"
  mv "${base}.cand" "${base}_heimdall.cand"
done

# Step 2: SDG on each file
for f in dataset/*.fil; do
  base=${f%.fil}
  python scripts/run_pipeline_on_fil.py "$f" "${base}_sdg.cand" \
    --max-dm 3000 --threshold 6.0
done

# Step 3: Aggregate comparison
python scripts/compare_pipelines.py dataset/ \
  --output-json comparison.json --output-png comparison.png
```

If you want SDG to use Heimdall's exact DM grid for trial-by-trial comparability, run one Heimdall pass first, then pass `--dm-grid-from-file`:

```bash
python scripts/run_pipeline_on_fil.py obs_001.fil obs_001_sdg.cand \
  --dm-grid-from-file obs_001_heimdall.cand
```

---

## What is SDG?

**Sparse Delay-line Graph** dedispersion. It is a hierarchical tree of LIF-style neurons connected by synapses with programmable per-connection delays, designed specifically for spike inputs and neuromorphic hardware. The core data flow is "shift and add" all the way down — exactly what the per-synapse-delay feature on SpiNNaker2 and Loihi 2 is built for.

Concretely:

1. Each input channel produces a spike stream via a delta encoder. **No cumulative sum, no smearing.** A spike at (channel c, time t) stays at (c, t).
2. Channels are grouped into clusters (default 4-channel, matching SpiNNaker2's QPE structure). Each cluster has a small bank of neurons, one per distinct intra-cluster delay pattern, summing the cluster's channels with the appropriate alignment.
3. Cluster outputs propagate up a binary tree (or higher branching factor) of merge nodes, each of which combines two children with a single inter-child time shift.
4. The root produces a (DM, time) plane.
5. Optionally, the tree is split into a coarse always-on trunk and several fine activate-on-demand branches.

It looks similar to Taylor tree from the outside, but with five concrete differences derived from the experimental work that led here.

### Difference 1: no smearing of discrete spikes

Standard FDMT initialises iteration 0 with a **cumulative sum**: `slab[c, δ, t] = sum over k=0..δ of input[c, t+k]`. For continuous filterbank power this is the optimal matched filter for intra-channel dispersive smearing — a feature.

For binary spike inputs from a delta encoder, the same operation is a bug. A single spike at `(c, t)` ends up replicated across `(δ+1)` output time bins for each δ row in that channel's slab. The replicated copies later contribute to multiple output (DM, time) cells, spreading the signal energy. The peak at the right (DM, time) is significantly lower than it should be.

We verified this by experiment: side-by-side comparison of FDMT cumsum vs no-smear inits on identical spike inputs shows the cumsum init detecting at roughly 2× lower S/N than no-smear at the same injection.

**SDG never integrates spikes within a channel.** Each spike contributes to exactly one output (DM, time) cell after dedispersion. This is one place where SDG diverges from continuous-data thinking — but it's the right move for spike inputs.

### Difference 2: configurable cluster size

Taylor tree pairs adjacent channels (cluster size 2). FDMT iterations conceptually have cluster size 2 as well. SDG allows clusters of arbitrary size, and the default is 4 because SpiNNaker2 cores are organised in QPE groups of 4 — fitting one cluster per core makes the routing trivial.

Larger clusters → fewer levels in the tree → less pipeline latency → potentially less compute saving across DM trials. The optimum is empirical and depends on the hardware's per-core fan-in limits versus the routing fabric's bandwidth. The default of 4 is a reasonable starting point.

### Difference 3: imbalanced clustering option

The dispersion law is 1/f², which is steeply varying at the bottom of the band and shallow at the top. So the bottom-of-band channel pairs see much larger relative delays per pair than top-of-band ones for the same DM range.

A balanced binary tree treats them all equally, which means the bottom-of-band cluster nodes need many more sub-DM configurations than the top-of-band ones. SDG offers an optional **imbalanced partition** where bottom-of-band clusters are smaller (fewer channels, fewer sub-DM configs needed) and top-of-band clusters are larger (more channels per cluster, but each handles a smaller relative-delay range).

This equalises per-cluster neuron counts across the band, which is helpful for hardware mapping. We tested this in `make_cluster_partition(balanced=False)` and validated channel coverage in the test suite.

### Difference 4: logarithmic-style DM grids supported natively

Operational FRB pipelines use roughly logarithmic DM spacing because detection sensitivity is approximately constant per ΔDM/DM, not per ΔDM. SDG accepts an arbitrary DM grid as input and figures out the unique sub-DM patterns that grid requires at each cluster.

We provide `make_log_dm_grid()` for log-spaced DMs, `make_uniform_dm_grid()` for uniform, and `integer_delta_dm_grid()` for FDMT's natural integer-delta grid. Use any of them depending on what you want to compare.

### Difference 5: activity-gated tree depth

The most distinctive feature, and the one that exists *only* because of neuromorphic hardware.

A coarse-DM SDG plan with sparse DM trials covering the full range runs always. Several fine-DM SDG plans, each covering a small DM sub-range with dense DM trials, sit dormant. When the coarse output indicates activity in some DM region (matched-filter S/N above a configurable threshold), only the fine plan covering that DM region activates.

On quiet sky, only the coarse trunk runs — neurons in the fine branches consume zero power because event-driven cores sleep when they have no input. On bursting sky, the relevant fine branch lights up briefly, then sleeps again.

For the configuration in `run_activity_gating_demo.py`:
- Coarse trunk: ~3,500 neurons
- Each fine branch: 2,000–8,000 neurons
- Worst case (all branches running): ~50,000 neurons
- Quiet-sky always-on: ~3,500 neurons (~7% of worst case)

This is genuinely impossible on GPU pipelines because conditional execution kills SIMD throughput.

---

## Will it detect low-S/N pulses? Sensitivity vs FDMT?

The honest answer:

**SDG is structurally equivalent to Taylor tree on the same DM grid.** The test `test_sdg_matches_taylor` proves this — running both on identical spike inputs at multiple DMs produces identical DM-time planes to floating-point precision. So whatever Taylor tree's sensitivity is at any given S/N, SDG's is the same.

**SDG is therefore better than FDMT-cumsum** for spike inputs, by the smearing argument above. We measured this in a previous experiment: FDMT cumsum detected at roughly 2× lower S/N than Taylor on identical injections. SDG ≡ Taylor structurally, so SDG inherits Taylor's higher sensitivity.

**SDG should match FDMT-no-smear** at the matched-DM-grid case. Both eliminate the smearing problem; the only differences are the per-iteration combine rule (Taylor pairs channels then sub-bands; FDMT splits sub-bands then merges), and these are arithmetically equivalent for spike inputs.

The included `scripts/run_sensitivity_sweep.py` tests all four methods (Taylor, FDMT cumsum, FDMT no-smear, SDG) on identical input data using the **fair matched filter** in `reference.py` — globally-measured noise sigma applied uniformly to every trial DM, no per-row normalisation that would bias one method against another. Run it locally and you'll see:

- All four methods detect injected pulses correctly at high S/N.
- FDMT cumsum's detection significance is ~2× lower than the others at every S/N.
- Taylor, FDMT no-smear, and SDG track each other closely at every S/N.

This is the central empirical finding: **the choice of initialisation matters more than the algorithmic family**. Cumsum smears spikes across δ rows and loses sensitivity; no-smear preserves the discrete spike location and detects at the optimal level. SDG simply commits to no-smear by design.

### What about *very* low S/N?

The detection threshold of any of these algorithms on spike-encoded inputs is set by the **encoder's signal loss**, not the dedispersion algorithm. The delta encoder at threshold=1.0σ keeps roughly the upper 16% of the signal samples, which already discards most of the signal in low-S/N regimes. To detect pulses below S/N ~10, you would want a more sophisticated encoder — graded encoding (which we provide as `graded_encode`), surrogate-gradient-trained learnable encoders, or coherent dedispersion before encoding.

Within the constraints of binary spike encoding, SDG matches the best available algorithm (Taylor or FDMT no-smear) at every S/N. Whether that's enough for your science case depends on the science case.

---

## What this is not

A few things are out of scope for this implementation, deliberately:

- **No actual neuromorphic deployment.** Everything runs in `numpy` on CPU. The mapping to SpiNNaker2/Loihi 2 is a separate piece of work. The compute metrics here (neuron count, synapse count, activation patterns) are what would be deployed, but the deployment itself isn't included.
- **No surrogate-gradient training.** All thresholds and weights are hand-set. Learned per-node thresholds (the path to true binary-mode propagation) are a research direction not covered here.
- **No binary-mode propagation.** Graded mode only. The compounding-sparsity issue we found in earlier experiments means binary mode needs learned thresholds to work, and that needs a separate ML stack.
- **No real Northern Cross data.** Synthetic noise + injected pulses only. Real-data validation is part of Phase A of the proposed CoG project.
- **No coherent dedispersion.** Incoherent dedispersion only. For high-DM galactic-plane sources where intra-channel smearing is severe, coherent dedispersion is preferable but is a separate step before this pipeline.
- **No shape classifier.** Just dedispersion + matched filter detection. The classifier head is an add-on, not part of this baseline.

---

## Configuration knobs you'll likely want to tune

In `Instrument`:
- `n_chan`: must be a power of 2. 512 is the default; 64 is convenient for testing.
- `t_total_ms`: must be long enough to contain the dispersed pulse at the maximum DM you search. For DM=300 at Northern Cross parameters, you need at least ~2 seconds.
- `f_centre_mhz`, `bw_mhz`, `dt_ms`: instrument parameters; defaults are Northern Cross.

In `SDGPlan`:
- `cluster_partition`: pass a custom partition from `make_cluster_partition` for non-default cluster sizes or imbalanced clustering.
- `dm_grid`: pass any 1-D array of trial DMs.

In `build_gated_plan`:
- `n_coarse`: number of trial DMs in the always-on coarse trunk. More → finer coarse-DM resolution → fewer false-positive activations, but more always-on compute.
- `n_fine_branches`: number of fine branches. The DM range is partitioned logarithmically among them.
- `n_fine_per_branch`: trial DMs per fine branch.
- `activation_threshold`: matched-filter S/N above which a fine branch activates. Default 6.0.

In `run_sensitivity_sweep.py`:
- `--snr-values 10 20 40 80 120`: injected S/N values.
- `--n-realisations 5`: number of noise realisations per S/N point. More → tighter error bars, more wall time.
- `--n-chan 512 --t-total-ms 600 --max-dm 300`: instrument and search range.

---

## Performance

On a modern laptop (Apple M2 Pro / Intel i7), with default `n_chan=512`, `t_total_ms=600`:
- Plan build: SDG and Taylor ~10s each at 1175-DM grid; FDMT ~0.05s.
- One forward pass: SDG ~0.3s, Taylor ~0.5s, FDMT ~0.1s, FDMT-cumsum ~0.2s.
- Full sensitivity sweep (5 SNR × 5 realisations × 4 methods, with subprocess startup): ~10–20 minutes.
- Activity gating demo: ~1 minute.

The subprocess pattern in the sweep is for memory safety, not speed — the Taylor tree's intermediate storage can grow large, and reclaiming memory between runs matters when each run uses ~1GB.

If you want to run a smaller sweep for a quick check:
```bash
python scripts/run_sensitivity_sweep.py --snr-values 20 80 --n-realisations 2 --n-chan 256 --max-dm 150
```

---

## On the design philosophy

This package is the result of a sequence of experiments that started with porting Taylor tree to SNNs and ended with designing a different algorithm. The path looked like:

1. **Build Taylor tree as SNN.** Works, validates exactly against direct dedispersion. Synapse savings ~6× over flat bank.
2. **Build FDMT as SNN.** Works at DM=0, but at non-zero DMs detects ~2× worse than Taylor on identical inputs.
3. **Investigate why.** The FDMT cumulative-sum initialisation, optimal for continuous filterbank power, smears single spikes across δ rows for binary inputs.
4. **Try FDMT with no-smear init.** Closes the sensitivity gap.
5. **Realise both Taylor and FDMT were designed for substrates of their era.** Neither makes optimal use of programmable per-synapse delays, multicast routing, or activity-driven sleep.
6. **Design SDG.** Configurable cluster size, imbalanced clustering, log-DM grids, no smearing, activity gating. Each feature exists because the hardware demanded it or the experiment found it.

The methods paper writes itself once you have all the pieces above with experimental support. Each design choice has both a positive justification (here's what it gives us) and a negative one (here's the failure mode it avoids, with a measurement). That's the structure of a good methods paper, and this package is the supporting code.

---

## How to extend / modify

The architecture is intentionally small. If you want to:

- **Try a different cluster partition**: write a function that returns a list of `(c_start, c_end)` tuples and pass it to `SDGPlan`.
- **Try a different DM grid**: pass any monotonic 1-D array as `dm_grid`.
- **Add a new dedispersion algorithm**: copy `sdg.py` as a template and replace `run_sdg`. Match the (n_dm, n_t) output shape with `np.nan` for invalid samples.
- **Add a new encoder**: add a function to `encoders.py`. The downstream code only requires that it returns `(n_chan, n_samples)` arrays.
- **Add binary-mode propagation**: this is non-trivial — the compounding-sparsity problem applies — but the place to hook it in is the run functions in `taylor.py`, `fdmt.py`, and `sdg.py`. Each iteration's output would be thresholded with calibrated thresholds. See the previous experiments documented in the methods paper.

---

## Tests

Run `pytest tests/` from the package root. The test suite covers:

- DM grid construction (monotonicity, zero-DM start)
- Zero-DM correctness for all four algorithms (must match direct dedispersion exactly)
- Non-zero DM correctness for Taylor (must match direct dedispersion at every trial DM)
- SDG-Taylor structural equivalence (identical DM-time planes)
- The smearing finding: cumsum init replicates a single spike across `δ+1` time bins, no-smear preserves the spike's discrete location
- Imbalanced cluster partition channel coverage
- All plans produce non-zero neuron and synapse counts

All 10 tests pass in about 1 second.

---

## Caveats and known issues

- **The fair matched filter uses a globally-estimated noise sigma**, measured via MAD on a separate noise-only run. This is the right thing for cross-algorithm comparison but isn't quite what an operational pipeline would use (which would estimate sigma per-row from buffered noise statistics). The choice doesn't affect the relative ordering of methods.
- **The activity-gating threshold is matched-filter S/N units, not the raw coarse-output amplitude.** This is more principled than the raw-amplitude threshold I tried first but adds the cost of an extra matched-filter step on the coarse output. On real hardware this would be the LIF detection neurons firing — essentially free.
- **The DM grid for the FDMT plan is the integer-δ grid by construction.** When comparing FDMT to Taylor/SDG, we use the same grid for everyone. When comparing FDMT to itself across its two init modes, the grid is identical so the only difference is the smearing.
- **Test scope is correctness, not performance.** The tests don't measure compute usage or sensitivity — those are in the demo scripts.

---

## License & attribution

This package was written as part of the NEURO-FRB project (PI: Alessio Magro, Institute of Space Sciences and Astronomy, University of Malta). When citing, please reference the forthcoming methods paper.
