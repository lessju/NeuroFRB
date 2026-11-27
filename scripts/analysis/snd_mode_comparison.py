#!/usr/bin/env python3
"""§2.3 — SND tree activation mode comparison figure.

Shows matched-filter S/N planes and 1-D S/N slices for the three SND tree
activation modes on the same synthetic bright pulse used in Figure 2:

  - Mode C (float):  full float32 accumulation, θ = 1.5σ
  - Mode B (graded): integer accumulation capped at 128, θ = 2.5σ
  - Mode A (binary): leaf quorum K_L = 4, internal quorum K_I = 1, θ = 1.5σ

Usage:
  python scripts/paper/snd_mode_comparison.py [--no-plot] [--out PATH]
"""

import sys
import os
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np

from neurofrb import (
    Instrument,
    make_filterbank,
    integer_delta_dm_grid,
    SNDPlan,
)
from neurofrb.cython.snd import run_snd
from neurofrb.encoders import delta_encode
from neurofrb.instrument import channel_delays_samples
from neurofrb.matched_filters import boxcar_matched_filter_dm_scaled_fast

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--no-plot", action="store_true")
parser.add_argument("--out", default="scripts/paper/fig_snd_modes.pdf")
args = parser.parse_args()

# ─────────────────────────────────────────────────────────────────────────────
# Instrument and pulse — identical to Figure 2
# ─────────────────────────────────────────────────────────────────────────────

inst = Instrument(f_centre_mhz=408.0, bw_mhz=16.0, n_chan=64,
                  dt_ms=0.138, t_total_ms=1000.0)

DM_TRUE  = 200.0           # pc/cm³
SNR_IN   = 25.0            # injected S/N (pre-encoding)
T0_MS    = 400.0           # injection reference time at band edge (f_top_mhz)
WIDTH_MS = 4 * inst.dt_ms  # 4 samples ≈ 0.55 ms

# Expected dedispersed peak: inject_frb references to f_top_mhz; channel-0
# centre has ch0_delay additional dispersive samples from that edge.
width_samples = int(round(WIDTH_MS / inst.dt_ms))
ch0_delay     = int(channel_delays_samples(DM_TRUE, inst)[0])
T_PEAK_MS     = T0_MS + (ch0_delay + width_samples // 2) * inst.dt_ms

print(f"Instrument : {inst.n_chan} ch, dt={inst.dt_ms} ms, BW={inst.bw_mhz} MHz")
print(f"Pulse      : DM={DM_TRUE}, S/N={SNR_IN}, "
      f"width={WIDTH_MS:.3f} ms ({width_samples} samp)")
print(f"Peak time  : {T_PEAK_MS:.2f} ms (dedispersed, channel-0 reference)\n")

filterbank = make_filterbank(inst, include_frb=True, dm_true=DM_TRUE,
                             snr=SNR_IN, t0_ms=T0_MS, width_ms=WIDTH_MS,
                             seed=42)

# ─────────────────────────────────────────────────────────────────────────────
# DM grid and SND plan (shared across all three modes)
# ─────────────────────────────────────────────────────────────────────────────

dm_grid = integer_delta_dm_grid(max_dm=250.0, instrument=inst)
print(f"DM grid: {len(dm_grid)} trials, "
      f"[{dm_grid[0]:.1f}, {dm_grid[-1]:.1f}] pc/cm³")

print("Building SND plan (B=8, C=4) …", flush=True)
plan = SNDPlan(instrument=inst, dm_grid=dm_grid, branching_factor=8)
print(f"  {plan.total_neurons()} neurons, {plan.total_synapses()} synapses\n")

dm_idx = int(np.argmin(np.abs(dm_grid - DM_TRUE)))

# ─────────────────────────────────────────────────────────────────────────────
# Mode definitions
# ─────────────────────────────────────────────────────────────────────────────

MODES = [
    dict(
        label       = "Exact",
        title       = r"Exact  ($\theta = 1.5\sigma$)",
        theta       = 1.5,
        leaf_thr    = 0,
        int_thr     = 0,
        graded_cap  = 0,
        noise_floor = 0.0,
    ),
    dict(
        label       = "Binary",
        title       = r"Binary  ($K_L{=}2$, $K_I{=}2$, $\theta = 1.5\sigma$)",
        theta       = 1.5,
        leaf_thr    = 2,
        int_thr     = 2,
        graded_cap  = 0,
        noise_floor = 0.20,
    ),
]

# ─────────────────────────────────────────────────────────────────────────────
# Run SND + matched filter for each mode
# ─────────────────────────────────────────────────────────────────────────────

snr_planes = []
peak_snrs  = []

for mode in MODES:
    spikes = delta_encode(filterbank, threshold=mode["theta"])
    print(f"Running {mode['label']}  "
          f"(θ={mode['theta']}σ, fire={spikes.mean()*100:.1f}%) …", flush=True)

    plane = run_snd(
        spikes.astype(np.float32), plan,
        leaf_threshold    = mode["leaf_thr"],
        internal_threshold= mode["int_thr"],
        graded_cap        = mode["graded_cap"],
    )

    snr_plane, _ = boxcar_matched_filter_dm_scaled_fast(
        plane, dm_grid, inst,
        base_widths    = (1, 2, 4, 8),
        smearing_factor= 0.1,
        noise_floor    = mode["noise_floor"],
    )
    snr_planes.append(snr_plane)

    peak = float(np.nanmax(np.nan_to_num(snr_plane[dm_idx], nan=0.0)))
    peak_snrs.append(peak)
    print(f"  Peak S/N at true DM ({dm_grid[dm_idx]:.0f}): {peak:.2f}")

print()
print("─" * 50)
print(f"{'Mode':<22} {'Peak S/N':>10}")
print("─" * 50)
for mode, ps in zip(MODES, peak_snrs):
    print(f"{mode['label']:<22} {ps:>10.2f}")
print("─" * 50)

if args.no_plot:
    sys.exit(0)

# ─────────────────────────────────────────────────────────────────────────────
# Plot — 2×3 panel figure matching the style of Figure 2
# ─────────────────────────────────────────────────────────────────────────────

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import AutoMinorLocator
except ImportError:
    print("\nmatplotlib not available; skipping plot.")
    sys.exit(0)

matplotlib.rcParams.update({
    "font.family":       "serif",
    "font.size":         9,
    "axes.labelsize":    9,
    "axes.titlesize":    8.5,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
    "legend.fontsize":   7.5,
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

n_t    = snr_planes[0].shape[1]
t_axis = np.arange(n_t) * inst.dt_ms

# Time window centred on expected peak, ±300 samples (~41 ms)
t_peak_idx = int(T_PEAK_MS / inst.dt_ms)
t_pad      = 300
t_lo       = max(0,   t_peak_idx - t_pad)
t_hi       = min(n_t, t_peak_idx + t_pad)

# DM window: ±80 trials around true DM
dm_window = 80
lo = max(0,            dm_idx - dm_window)
hi = min(len(dm_grid), dm_idx + dm_window)

fig, axes = plt.subplots(2, 2, figsize=(5.0, 4.6), constrained_layout=True)

for col, (mode, snr_plane, ps) in enumerate(zip(MODES, snr_planes, peak_snrs)):
    sub = np.nan_to_num(snr_plane[lo:hi, t_lo:t_hi], nan=0.0)
    vmax_i = max(float(np.nanpercentile(sub, 99.5)), 1e-3)

    # ── top row: 2D S/N heatmap ──
    ax = axes[0, col]
    im = ax.imshow(
        sub, aspect="auto", origin="lower",
        vmin=0, vmax=vmax_i, cmap="viridis",
        extent=[t_axis[t_lo], t_axis[t_hi - 1],
                dm_grid[lo], dm_grid[min(hi, len(dm_grid) - 1)]],
    )
    ax.axhline(DM_TRUE,   color="white", lw=0.8, ls="--", alpha=0.9)
    ax.axvline(T_PEAK_MS, color="white", lw=0.8, ls=":",  alpha=0.9)
    ax.text(0.04, 0.93, f"({chr(97 + col)})", transform=ax.transAxes,
            color="white", fontsize=11, fontweight="bold", va="top",
            bbox=dict(facecolor="black", alpha=0.45, pad=1.2, edgecolor="none"))
    ax.set_xlabel(r"Time (ms)")
    ax.set_ylabel(r"DM (pc cm$^{-3}$)")
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())

    cb = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.96)
    cb.set_label("S/N", labelpad=3)
    cb.ax.tick_params(labelsize=7)

    # ── bottom row: 1-D S/N slice at true DM ──
    ax2 = axes[1, col]
    row = np.nan_to_num(snr_plane[dm_idx], nan=0.0)
    ax2.plot(t_axis[t_lo:t_hi], row[t_lo:t_hi], color="#2d6fa4", lw=0.9)
    ax2.axvline(T_PEAK_MS, color="#c0392b", lw=0.9, ls="--")
    ax2.set_xlabel(r"Time (ms)")
    ax2.set_ylabel("S/N")
    ax2.text(0.04, 0.93, f"({chr(99 + col)})", transform=ax2.transAxes,
             fontsize=11, fontweight="bold", va="top",
             bbox=dict(facecolor="white", alpha=0.7, pad=1.2, edgecolor="none"))
    ax2.xaxis.set_minor_locator(AutoMinorLocator())
    ax2.yaxis.set_minor_locator(AutoMinorLocator())

# Shared legend for the reference-time marker
fig.legend(
    handles=[Line2D([0], [0], color="#c0392b", lw=0.9, ls="--")],
    labels=[rf"$t_\mathrm{{peak}} = {T_PEAK_MS:.0f}$ ms (expected dedispersed time)"],
    loc="lower center",
    bbox_to_anchor=(0.5, -0.06),
    framealpha=0.85,
    fontsize=8,
    handlelength=1.8,
)

out_path = args.out
os.makedirs(os.path.dirname(out_path), exist_ok=True)
plt.savefig(out_path, dpi=300, bbox_inches="tight")
print(f"\nFigure saved: {out_path}")
