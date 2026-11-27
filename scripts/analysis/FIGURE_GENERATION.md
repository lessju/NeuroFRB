# Figure Generation — Configuration Reference

Records the exact data directories, pipeline settings, and script invocations used
to produce the figures and tables in the paper submission (commit `b2c353b`).

---

## Data directories

All under `comparisons/` (git-ignored, stored locally).
Each subdirectory is one NC observation `CUT_AA_NNN_inj_13_processed` with 13
injected pulses.

| Directory | Mode | Files | JSON key |
|---|---|---|---|
| `comparisons/delta_channel5/` | Float (Mode C) | 954 | `sdg` |
| `comparisons/binary/` | Binary (Mode A) | 954 | `snd` |
| `comparisons/graded_delta/` | Graded (Mode B) | 951 | `snd` |
| `comparisons/parameter_sweep/param_test.csv` | Full sweep | 29 400 rows | — |

---

## Pipeline configuration per mode

All runs use `--multi-rate` (5 scrunch bands: S = 1, 2, 4, 8, 16),
`--cluster-size 4`, `--branching-factor 8`, NC instrument
(1024 ch, 408 MHz, 16 MHz BW, dt = 0.138 ms), DM range 10–3000 pc cm⁻³.

### Binary (`comparisons/binary/`)
```
--encode-mode delta  --encoder-thr 1.5
--leaf-threshold 2   --internal-threshold 2
--threshold 7.0      --binary-noise-floor 0.2
--zero-dm-threshold 5.0
--min-pulse-width 4
--multi-rate
```

### Float (`comparisons/delta_channel5/`)
```
--encode-mode delta  --encoder-thr 1.5
--leaf-threshold 0   --internal-threshold 0
--multi-rate
```

### Graded (`comparisons/graded_delta/`)
```
--encode-mode delta  --graded-cap 255
--leaf-threshold 0   --internal-threshold 0
--multi-rate
```

### Parameter sweep (`comparisons/parameter_sweep/param_test.csv`)
- `encoder_threshold` ∈ {0.75, 1.0, 1.5} σ
- `(leaf_threshold, internal_threshold)` pairs from `LEAF_INT_PAIRS` in
  [scripts/filterbank/parameter_sweep.py](../filterbank/parameter_sweep.py)
- `graded_cap` = 255 (Mode B sweeps)
- `detection_threshold` ∈ {5.0, 6.0, 7.0}
- `binary_noise_floor` swept (0.0 – 0.3)
- `min_pulse_width` ∈ {1, 2, 4}
- `max_spike_occupancy` and `max_smearing_factor` confirmed inert (see parameter
  sweep memory)

---

## Script → figure / table mapping

| Script | Output | Input data |
|---|---|---|
| `injection_statistics.py` | Validation figure: completeness curves, 2D sensitivity map, DM residuals, FP violin | `delta_channel5/`, `binary/`, `graded_delta/` |
| `pareto_figure.py` | Power–completeness Pareto | Same three dirs + `param_test.csv` |
| `plot_sweep.py` | Per-band completeness heatmap + Pareto curves | `param_test.csv`; heatmap slice at enc=1.5, det=6.0, floor=0.15 |
| `cascade_width_figure.py` | Cascade noise suppression + W-sensitivity panels | Hardcoded measured values (no files) |
| `fig_w_floor.py` | W-floor sensitivity figure | Hardcoded Table 1 data (no files) |
| `snd_mode_comparison.py` | S/N planes for three modes | Synthetic: 64-ch NC, DM=200, SNR=25, width=4 samples |
| `width_floor_table.py` | Table 1 (width floor measurements) | Synthetic: NC 1024-ch, DM=50/400/800/2000, `--n-inject 5` |
| `compute_resources.py` | Resource table | Analytic |
| `plot_memory.py` | Memory figures | Analytic |
| `power_table.py` | Power table | Analytic; optionally `--sweep-csv param_test.csv` |
| `cascade_table.py` | Cascade noise table | Analytic |
| `fire_rate_table.py` | Fire-rate table | Synthetic Gaussian noise |

---

## Default output location

All scripts write PDFs to `scripts/paper/` (via `--out-dir`, default `scripts/paper`).
Run each script from the **repo root**.
