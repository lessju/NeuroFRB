# Paper TODO: Analyses, Runs, and Figures

Tracks every placeholder (`[X]`, `[N]`, etc.), figure, and table that still needs data.
Items are ordered so that earlier results feed later ones.

---

## 1. Calculations from existing code (no new runs needed)

### 1.1 Resource table (tab:resourcesXX)

Call `MultiRateOrchestrator.resource_summary()` for three NC configurations (binary / graded / float mode) and record the values directly — tight bit-width bounds are now computed automatically:

- `total_encoder_neurons`, `total_snd_neurons`, `total_snd_synapses` (per band and total)
- `total_history_buffer_bytes` — history buffer at the mode-appropriate precision (1 / 4 / 32 bits/entry)
- `total_snd_neuron_synapse_memory_bytes` — uses tight neuron state (1 / 2 / 8 B/neuron) and tight synapse cost (6 B/synapse: 4 B routing key + 2 B delay field, no weight)
- `total_memory_bytes` — total on-chip SRAM required; compare to SpiNNaker 2 19 MB limit
- SpiNNaker 2 chip count: bottleneck of neuron/152k, synapse/152M, memory/19 MB

The mode-appropriate bit widths are encapsulated in `snd_neuron_state_bytes()` and `snd_synapse_bytes()` (both in `multirate.py`). See CLAUDE.md §Hardware resource model for the derivation.

Fills: `tab:resourcesXX` · abstract `[A]` neurons · abstract `[B]` synapses · abstract `[C MB]` memory · Results `[N]` bands

Script to write: `scripts/paper/compute_resources.py`

### 1.2 Float history buffer without scrunching (Discussion placeholder)

Compute the total history-buffer size for a *single-rate* (S=1 everywhere) NC pipeline at float precision.
Use the formula: `sum over DM trials of max_delay_samples × n_chan × 4 bytes`.
Compare to the 19 MB SpiNNaker 2 SRAM limit.

Fills: Discussion `[X MB] float history without scrunching`

Can be added to `scripts/paper/compute_resources.py`.

### 1.3 DM threshold D for hardware-rate limitation (Methods placeholder)

The text says: "For DMs where intra-channel smearing ≥ S_hw × Δt, this is consistent..." with `[D] pc/cm³`.
D is the DM at which `intra_channel_smearing_ms(DM, inst) = 8 × 0.138 ms = 1.104 ms`.
Solve analytically or numerically with `neurofrb.instrument.channel_delays_samples`.

Fills: Methods `[D] pc/cm³`

One-liner; add to `scripts/paper/compute_resources.py`.

### 1.4 Hardware comparison table (tab:hardware)

Known values — just write the LaTeX table. Parameters to include:

| Parameter | SpiNNaker 2 | Loihi 2 |
|---|---|---|
| Process node | GF 22nm FD-SOI | Intel 4 (7nm EUV) |
| Processing elements | 152 ARM Cortex-M4F | 128 neuromorphic cores |
| On-chip SRAM | 19 MB/chip | ~1 MB/chip (neurocore SRAM) |
| Neurons/chip | ~152 k (s/w configurable) | ~1 M |
| Synapse delay range | 1–1000+ ms (s/w) | 1–63 timesteps |
| Spike payload | 1-bit | 32-bit (graded) |
| Energy/spike | ~10 pJ | ~23 pJ (estimated) |
| Power/chip | ~0.5 W idle | ~1 W |
| Board | SpiNNcloud (48 chips, ~100 W) | Hala Point (1152 chips, 2.6 kW) |

Verify Loihi 2 numbers against Intel Loihi 2 whitepaper before committing.

---

## 2. Analytical tables (small simulation, ≤1 min each)

### 2.1 Fire-rate table (tab:firerateXX)

Compute p(θ) for thresholds θ ∈ {0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0} σ.

- Theoretical: `p = 1 - Φ(θ)` where Φ is the standard Gaussian CDF (after sigma-clipping normalisation)
- Empirical: run `delta_encode` on a short real NC filterbank chunk (or on synthetic Gaussian noise) and measure fraction of ones per threshold

Verify that empirical matches theoretical to within ~2–3% (as claimed in the paper).

Script to write: `scripts/paper/fire_rate_table.py`

### 2.2 Cascade noise table (tab:cascadeXX)

For the NC tree (C=4, B=8, B_root=4, 4 levels), compute:

- Noise fire rate at the root: `p_root_noise(θ, K_I)` via the binomial cascade formula `p_{ℓ+1} = P(Bin(B, p_ℓ) ≥ K_I)`
- Predicted MF S/N at a representative W (e.g., W=8 samples): `(p_root_sig - p_root_noise) × W / sqrt(p_root_noise × (1-p_root_noise) × W)`
- Empirical root fire rate from a short simulation with injected FRBs

Vary θ ∈ {1.0, 1.5, 2.0} and K_I ∈ {1, 2, 3, 4} with K_L = 1 fixed.

Confirm K_I ≥ 5 → zero output.

Script to write: `scripts/paper/cascade_table.py`

---

## 3. Short simulation runs (minutes to ~1 hour)

### 3.1 FDMT sensitivity loss figure (Figure 2)

Show the DM-time plane for a synthetic pulse, comparing:
- Standard FDMT initialisation (cumulative-sum, smears spikes)
- SND (no-smear initialisation)
- Taylor tree (reference)

Use a bright synthetic pulse (SNR ~20, width ~4 samples) on NC-like instrument (512 channels for speed).
Plot the DM-time plane at the correct DM, and a 1D slice through the peak.

Existing script to adapt: `scripts/demos/snd_scrunching_pipeline_demo.ipynb`
New script: `scripts/paper/fdmt_sensitivity_loss.py`

### 3.2 Width-floor table (tab:widthXX)

For binary mode (θ=1.5σ, K_I=3, K_L=1), inject FRBs at representative (DM, width) combinations:

| DM [pc/cm³] | Width [ms] | Expected scrunch band | Expected W [samples] |
|---|---|---|---|
| 50   | 5.0  | S=1 | ~36 |
| 200  | 2.0  | S=2 | ~7  |
| 800  | 1.0  | S=4 | ~2  |
| 2000 | 0.5  | S=8 | ~1  |

For each: record predicted p_root_noise, predicted S/N, and measured S/N from the matched-filter output.
Float mode S/N at same DM/width as sensitivity reference.

N ≈ 20 injections (5 per row, average S/N). Runtime: ~5 min.

Script to write: `scripts/paper/width_floor_table.py`

### 3.3 Per-band memory figure (Figure 4)

Plot per-band history-buffer memory (float / graded / binary) as a function of DM for NC.
Use `resource_summary()` output directly — no new simulation needed, just plotting.

x-axis: DM band boundary (e.g., [10–200], [200–600], [600–1500], [1500–3000] pc/cm³)
y-axis: history buffer in MB, stacked by band
Horizontal line at 19 MB (SpiNNaker 2 SRAM limit)

Script to write: `scripts/paper/plot_memory.py`

### 3.4 Per-mode memory breakdown figure (Figure 5)

Bar chart: history buffer broken down by tree level (leaf, level 1, level 2, root) and scrunch band.
Three grouped bars per band: float / graded / binary.

Can reuse `resource_summary()` output if it exposes per-level memory, otherwise compute from plan.levels.

Add to `scripts/paper/plot_memory.py`.

---

## 4. Power table (tab:powerXX)

Compute estimated power at the SpiNNaker 2 operating point using the model already in Methods:

```
P_dyn  = N × r × f_S × E_spike
P_stat = N × f_S × (E_leak + E_SRAM)
P_hist = W_buf × f_S × E_mem          (float mode only; zero in binary mode)
```

Parameters:
- E_spike = 10 pJ, E_leak = 0.2 pJ/neuron/step, E_SRAM = 0.5 pJ/neuron/step
- E_mem (DRAM) ≈ 10 nJ/access (DDR4 typical) or cite a value
- f_S per band = 1 / (S × Δt); N, W_buf from resource_summary()
- r = empirical fire rate from §2.1 above (at θ = 1.5σ: r ≈ 7%)

GPU baseline: duty-cycle-adjusted 20.6 W (already measured: 80.8 W × 30.5 s / 130 s).

Fills: tab:powerXX · abstract `[N×]` power ratio · Results `[X] mW`, `[Y] mW`, `[Z] mW`, `[N]×`, `[X'] mW`, `[N']×`

Script to write: `scripts/paper/power_table.py`

---

## 5. Major injection campaign (validation section + Figure 6)

This is the largest task and should be done last, after all analysis is confirmed.

### 5.1 Campaign design

- **N filterbanks**: 20–50 × 130 s NC noise files (real or synthetic via `make_filterbank`)
- **M injections**: 200–500 total; roughly 5–10 per file
- **DM distribution**: log-uniform in [10, 3000] pc/cm³
- **Width distribution**: log-uniform in [0.5, 20] ms (intrinsic)
- **SNR distribution**: uniform in [6, 30] peak S/N
- **Minimum separation**: 5 s between injections in the same file

### 5.2 Pipeline runs

For each filterbank, run:
1. Heimdall (reference; record candidates and matched injections)
2. SND float mode (θ=1.0σ, Mode C)
3. SND binary mode (θ=1.5σ, K_I=3, K_L=1, Mode A)

Match candidates to injections using `match_candidates_to_injections()` (|ΔDM| ≤ 10, |Δt| ≤ 0.5 W_eff).

Measure:
- Detection completeness by SNR bin: `[%]` float recovery at `SNR ≥ [X]` (e.g., X=8)
- Overall completeness across the full injected-SNR range
- Median |ΔDM| and |Δt| for matched pairs → fills `[ΔDM]` and `[Δt]`
- Binary vs float completeness ratio → fills binary `[%]` in abstract and Results
- False-positive rate on injection-free chunks (compare to `docs/comparison_runs.md` baselines)

Fills: Validation section · abstract `[%]` completeness × 3 · `[N]` filterbanks · `[M]` injections · `[X]` SNR threshold · `[ΔDM]` · `[Δt]`

Also fills the `[Z ms]` width floor in the abstract (the minimum width above which binary completeness is comparable to float).

Adapt existing scripts:
- `scripts/filterbank/batch_run_pipeline.py` for SND
- `scripts/comparisons/compare_pipelines.py` for Heimdall comparison
- `scripts/comparisons/match_candidates_to_injections.py` for matching

New script needed: `scripts/paper/run_validation_campaign.py`

### 5.3 Heimdall flags to document

Record the exact Heimdall flags used (dm_min, dm_max, threshold, etc.) to fill `[flags]` in Methods.

### 5.4 Injection distributions to document

Record the exact distributions used to fill `[distributions]` in Methods.

### 5.5 Figure 6

Two-panel figure:
- Left: Detection completeness vs injected SNR (float vs binary vs Heimdall; binned)
- Right: ΔDM vs Δt scatter for matched pairs

Script to write: `scripts/paper/plot_validation.py`

---

## 6. Remaining figures

### 6.1 Figure 1 — Pipeline architecture schematic

Block-flow diagram: filterbank → preprocess → encode → multi-rate SND bands → matched filter → candidates.
Show the scrunch-by-S path for each band, and the candidate merge step.

This is a hand-drawn or TikZ/Inkscape figure. No code needed; just create the LaTeX TikZ or import an SVG.

### 6.2 Figure 3 — SND architecture diagram

Show the two-layer structure: leaf clusters (C channels → one leaf node) and tree levels (B children → one parent node).
Annotate with the ring-buffer history depth and the integer-delay shift K(d, ℓ).

Again a TikZ or external figure. No simulation needed.

---

## 7. Summary of placeholder → task mapping

| Placeholder | Section | Task |
|---|---|---|
| `[A]` neurons | Abstract | §1.1 resource_summary |
| `[B]` synapses | Abstract | §1.1 resource_summary |
| `[C MB]` memory | Abstract | §1.1 resource_summary |
| `[N×]` power savings | Abstract | §4 power table |
| `[%]` completeness reduction | Abstract | §5 injection campaign |
| `[Z ms]` width floor | Abstract | §5 injection campaign |
| `[%]` completeness | Abstract | §5 injection campaign |
| `[N]` bands | Results §resources | §1.1 resource_summary |
| `[X] mW` total (float) | Results §power | §4 power table |
| `[Y] mW` dynamic | Results §power | §4 power table |
| `[Z] mW` DRAM | Results §power | §4 power table |
| `[N]×` vs GPU (float) | Results §power | §4 power table |
| `[X'] mW` (binary) | Results §power | §4 power table |
| `[N']×` vs GPU (binary) | Results §power | §4 power table |
| `[N]` filterbanks | Results §validation | §5 injection campaign |
| `[M]` injections | Results §validation | §5 injection campaign |
| `[X]` SNR threshold | Results §validation | §5 injection campaign |
| `[%]` float recovery (high SNR) | Results §validation | §5 injection campaign |
| `[%]` float recovery (all) | Results §validation | §5 injection campaign |
| `[ΔDM]` | Results §validation | §5 injection campaign |
| `[Δt]` | Results §validation | §5 injection campaign |
| `[%]` binary recovery | Results §validation | §5 injection campaign |
| `[X MB]` no-scrunch history | Discussion | §1.2 compute_resources |
| `[D] pc/cm³` | Methods §hardware | §1.3 compute_resources |
| `[distributions]` | Methods §validation | §5.4 document |
| `[flags]` | Methods §validation | §5.3 document |
| `tab:hardware` | Methods §hardware | §1.4 write table |
| `tab:firerateXX` | Results / Methods | §2.1 fire_rate_table |
| `tab:cascadeXX` | Results §cascade | §2.2 cascade_table |
| `tab:widthXX` | Results §cascade | §3.2 width_floor_table |
| `tab:resourcesXX` | Results §resources | §1.1 resource_summary |
| `tab:powerXX` | Results §power | §4 power_table |
| Figure 1 | Intro/Results | §6.1 TikZ schematic |
| Figure 2 | Results §FDMT | §3.1 fdmt_sensitivity_loss |
| Figure 3 | Results §SND | §6.2 TikZ SND diagram |
| Figure 4 | Results §multirate | §3.3 plot_memory |
| Figure 5 | Results §resources | §3.4 plot_memory |
| Figure 6 | Results §validation | §5.5 plot_validation |

---

## 8. Execution order

```
1.1, 1.2, 1.3  →  write scripts/paper/compute_resources.py  [~1 hour]
2.1             →  write scripts/paper/fire_rate_table.py    [~30 min]
2.2             →  write scripts/paper/cascade_table.py      [~30 min]
3.2             →  write scripts/paper/width_floor_table.py  [~1 hour]
3.3 + 3.4       →  write scripts/paper/plot_memory.py        [~1 hour]
4               →  write scripts/paper/power_table.py        [~1 hour]
5               →  design + run injection campaign            [~1 day]
6.1 + 6.2       →  TikZ figures                              [~2 hours]
```

Once §1–4 are done, all abstract/text/table placeholders except the validation numbers can be filled in.
The injection campaign (§5) is the longest task and determines the completeness/power/width-floor numbers in the abstract.
