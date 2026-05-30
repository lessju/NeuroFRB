#!/usr/bin/env python3
"""§3.3 / §3.4 — Per-band and per-mode memory figures (Figures 4 & 5).

Figure 4: Per-band history-buffer memory (float / graded / binary) as a
function of scrunch band, with a horizontal line at 19 MB (SpiNNaker 2 limit).

Figure 5: Bar chart of history-buffer memory broken down by tree level
(leaf clusters, level 1, level 2, …, root) and by scrunch band.
Three grouped bars per band: float / graded / binary.

All values come from resource_summary() and history_buffer_bytes() — no
simulation needed.

Usage:
  python scripts/paper/plot_memory.py [--no-plot] [--out-dir DIR]
"""

import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np

from neurofrb import (
    Instrument,
    heimdall_dm_grid,
    MultiRateOrchestrator,
)
from neurofrb.multirate import history_buffer_bytes, compute_neuron_history_depths

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--no-plot", action="store_true")
parser.add_argument("--out-dir", default="scripts/paper",
                    help="Directory for output PDFs")
args = parser.parse_args()

NC = Instrument(n_chan=1024, dt_ms=0.138)
DM_MIN, DM_MAX = 10.0, 3000.0
dm_grid = heimdall_dm_grid(DM_MAX, NC, min_dm=DM_MIN)
SRAM_LIMIT = 19 * 1024 * 1024  # 19 MB

def build(mode: str) -> MultiRateOrchestrator:
    common = dict(instrument=NC, dm_grid=dm_grid, cluster_size=4, branching_factor=8,
                  encode_mode="delta")
    if mode == "binary":
        return MultiRateOrchestrator(**common, leaf_threshold=1, internal_threshold=3)
    if mode == "graded":
        return MultiRateOrchestrator(**common, graded_cap=128)
    return MultiRateOrchestrator(**common)

MODES = ["float", "graded", "binary"]
COLORS = {"float": "#e07b54", "graded": "#5b8db8", "binary": "#6db86b"}
HIST_BITS = {"float": 32, "graded": 8, "binary": 1}

# ─────────────────────────────────────────────────────────────────────────────
# Gather resource data
# ─────────────────────────────────────────────────────────────────────────────

print("Building orchestrators …", flush=True)
orchs = {m: build(m) for m in MODES}
summaries = {m: orchs[m].resource_summary(verbose=False) for m in MODES}

n_bands = summaries["float"]["n_bands"]
bands_float = summaries["float"]["bands"]
band_labels = [
    f"S={b['scrunch_factor']}\n[{b['dm_min']:.0f}–{b['dm_max']:.0f}]"
    for b in bands_float
]

# Per-band history buffer bytes per mode
hist_per_band = {}  # mode -> list[bytes] per band
for mode in MODES:
    orch = orchs[mode]
    bits = HIST_BITS[mode]
    hist_per_band[mode] = []
    for band in orch.bands:
        _, _, total = history_buffer_bytes(band.snd_plan, NC.n_chan,
                                           output_bits=bits, input_bits=1)
        hist_per_band[mode].append(total)

# ─────────────────────────────────────────────────────────────────────────────
# Print tables
# ─────────────────────────────────────────────────────────────────────────────

def _mb(b: float) -> str:
    return f"{b / (1<<20):.2f} MB"

print()
print("=" * 72)
print("Figure 4 — Per-band history buffer memory")
print("=" * 72)
print(f"  {'Band':>30}  {'Float':>10}  {'Graded':>10}  {'Binary':>10}")
print("  " + "-" * 64)
for i, label in enumerate(band_labels):
    lbl1 = label.replace("\n", " ")
    print(f"  {lbl1:>30}  "
          f"{_mb(hist_per_band['float'][i]):>10}  "
          f"{_mb(hist_per_band['graded'][i]):>10}  "
          f"{_mb(hist_per_band['binary'][i]):>10}")
print("  " + "-" * 64)
for mode in MODES:
    tot = sum(hist_per_band[mode])
    print(f"  {'TOTAL ' + mode:>30}  {_mb(tot):>10}")
print(f"  {'SpiNNaker 2 SRAM limit':>30}  {'19.00 MB':>10}")

# ─────────────────────────────────────────────────────────────────────────────
# Per-level breakdown (Figure 5)
# ─────────────────────────────────────────────────────────────────────────────

print()
print("=" * 72)
print("Figure 5 — Per-level history buffer breakdown (neuron delay buffers)")
print("=" * 72)

def per_level_bytes(orch: MultiRateOrchestrator, bits: int):
    """Return list of total bytes per tree level, summed across all bands.

    Uses per-config byte rounding (ceil(d * bits / 8) per DM config), matching
    the model in history_buffer_bytes() — each DM config has its own ring buffer
    pointer and cannot share padding bytes with adjacent configs.
    """
    import math
    level_bytes = None
    for band in orch.bands:
        depths, cluster_depth = compute_neuron_history_depths(band.snd_plan)
        n_levels = len(depths)
        if level_bytes is None:
            level_bytes = [0] * (n_levels + 1)   # +1 for cluster (level 0) inputs

        # Cluster-level spike ring buffer (1-bit per channel-sample, bit-packed)
        cluster_spike_b = math.ceil(NC.n_chan * cluster_depth * 1 / 8)
        level_bytes[0] += cluster_spike_b

        for L, level_nodes in enumerate(depths):
            # Per-config rounding: sum ceil(d * bits / 8) across every (node, config) pair
            lvl_b = sum(
                math.ceil(int(d) * bits / 8)
                for arr in level_nodes
                for d in arr
            )
            level_bytes[L + 1] += lvl_b
    return level_bytes or []

for mode in MODES:
    bits = HIST_BITS[mode]
    lvl_b = per_level_bytes(orchs[mode], bits)
    print(f"\n  Mode: {mode}  ({bits} bits/entry)")
    for L, b in enumerate(lvl_b):
        print(f"    Level {L}: {_mb(b)}")
    print(f"    Total: {_mb(sum(lvl_b))}")

# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────

if args.no_plot:
    sys.exit(0)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    from matplotlib.ticker import AutoMinorLocator
except ImportError:
    print("\nmatplotlib not available; skipping plots.")
    sys.exit(0)

matplotlib.rcParams.update({
    "font.family":       "serif",
    "font.size":         9,
    "axes.labelsize":    9,
    "axes.titlesize":    9,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
    "legend.fontsize":   8,
    "axes.linewidth":    0.7,
    "lines.linewidth":   0.9,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.direction":   "in",
    "ytick.direction":   "in",
    "xtick.top":         True,
    "ytick.right":       True,
})

os.makedirs(args.out_dir, exist_ok=True)

MODE_LABELS = {"float": "Float (32-bit)", "graded": "Graded (8-bit, cap=128)", "binary": "Binary (1-bit)"}
sram_mb     = SRAM_LIMIT / (1 << 20)

# ── Per-level data (dropping near-zero levels) ───────────────────────────────
level_data   = {}
n_levels_max = 0
for mode in MODES:
    bits             = HIST_BITS[mode]
    lvl_b            = per_level_bytes(orchs[mode], bits)
    level_data[mode] = np.array(lvl_b) / (1 << 20)
    n_levels_max     = max(n_levels_max, len(lvl_b))

for mode in MODES:
    arr = level_data[mode]
    if len(arr) < n_levels_max:
        level_data[mode] = np.concatenate([arr, np.zeros(n_levels_max - len(arr))])

all_vals  = np.stack([level_data[m] for m in MODES])
keep_idx  = np.where(all_vals.max(axis=0) >= 0.05)[0]
kept_data = {m: level_data[m][keep_idx] for m in MODES}
kept_labels = [("Input\nbuffer" if k == 0 else f"Level {k}") for k in keep_idx]

# ── Combined figure: left = per-band, right = per-level ──────────────────────
fig, (ax4, ax5) = plt.subplots(1, 2, figsize=(6.97, 3.0),
                                constrained_layout=True)

# ── Left panel: per-band history buffer ──────────────────────────────────────
x        = np.arange(n_bands)
group_w4 = 0.75
bar_w4   = group_w4 / len(MODES)
band_labels_short = [
    f"S={b['scrunch_factor']}\n{b['dm_min']:.0f}–{b['dm_max']:.0f}"
    for b in summaries["float"]["bands"]
]

for i, mode in enumerate(MODES):
    vals_mb = np.array(hist_per_band[mode]) / (1 << 20)
    offset  = (i - len(MODES) / 2 + 0.5) * bar_w4
    ax4.bar(x + offset, vals_mb, width=bar_w4 * 0.9,
            color=COLORS[mode], label=MODE_LABELS[mode], alpha=0.88, zorder=3)

ax4.axhline(sram_mb, color="#c0392b", lw=1.0, ls="--", zorder=4)
ax4.text(n_bands - 0.5, sram_mb * 1.15, f"SpiNNaker 2\n({sram_mb:.0f} MB)",
         color="#c0392b", fontsize=6.5, ha="right", va="bottom")
ax4.set_yscale("log")
ax4.set_ylim(0.05, 200)
ax4.yaxis.set_major_formatter(ticker.LogFormatterMathtext())
ax4.set_xticks(x)
ax4.set_xticklabels(band_labels_short, fontsize=6.5)
ax4.set_ylabel("Memory (MB)")
ax4.set_title("(a) Per scrunch band", loc="left", fontsize=9)
ax4.grid(axis="y", which="both", lw=0.3, alpha=0.45, zorder=0)
ax4.set_axisbelow(True)

# ── Right panel: per tree level ───────────────────────────────────────────────
n_kept   = len(keep_idx)
x2       = np.arange(n_kept)
group_w5 = 0.72
bar_w5   = group_w5 / len(MODES)

for i, mode in enumerate(MODES):
    offset = (i - len(MODES) / 2 + 0.5) * bar_w5
    ax5.bar(x2 + offset, kept_data[mode], width=bar_w5 * 0.9,
            color=COLORS[mode], alpha=0.88, zorder=3)

ax5.set_yscale("log")
ax5.set_ylim(0.01, 200)
ax5.yaxis.set_major_formatter(ticker.LogFormatterMathtext())
ax5.set_xticks(x2)
ax5.set_xticklabels(kept_labels, fontsize=8)
ax5.set_ylabel("Memory (MB)")
ax5.set_title("(b) Per tree level", loc="left", fontsize=9)
ax5.grid(axis="y", which="both", lw=0.3, alpha=0.45, zorder=0)
ax5.set_axisbelow(True)

# Shared legend for both panels, placed at the bottom
legend_handles = [
    plt.Rectangle((0, 0), 1, 1, color=COLORS[m], alpha=0.88)
    for m in MODES
]
fig.legend(legend_handles, [MODE_LABELS[m] for m in MODES],
           loc="lower center", bbox_to_anchor=(0.5, -0.08),
           ncol=3, fontsize=8, framealpha=0.85,
           handlelength=1.2, handletextpad=0.5, columnspacing=1.2)

fig_path = os.path.join(args.out_dir, "fig4_memory.pdf")
fig.savefig(fig_path, dpi=300, bbox_inches="tight")
print(f"\nFigure saved to {fig_path}")

# Keep individual files for backwards compatibility
fig4_path = os.path.join(args.out_dir, "fig4_per_band_memory.pdf")
fig5_path = os.path.join(args.out_dir, "fig5_per_level_memory.pdf")
fig.savefig(fig4_path, dpi=300, bbox_inches="tight")
print(f"Also saved to {fig4_path} / {fig5_path} (same file)")
