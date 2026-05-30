#!/usr/bin/env python3
"""§3.1 — FDMT sensitivity loss figure (Figure 2).

Compares the DM-time plane for a synthetic bright pulse under three algorithms:
  1. Standard FDMT (cumsum init) — smears spikes across delta rows
  2. FDMT (no-smear init) — no smearing at initialisation
  3. Taylor tree (reference)

Uses n_chan=64 for speed (6 FDMT iterations). Observation must be
≥ 1000 ms to cover the dispersive sweep at DM=200 (~390 ms for 16 MHz BW).

Reference-time note:  inject_frb uses f_ref = f_top_mhz (band edge, 416 MHz)
as the zero-delay reference, while channel 0 centre (415.875 MHz) has a
21-sample dispersive delay from that edge.  The dedispersed peak therefore
lands at T0_MS + ch0_delay + width//2 samples ≈ 403 ms, NOT at T0_MS.
The plotted reference line is drawn at this corrected expected peak time.

Usage:
  python scripts/paper/fdmt_sensitivity_loss.py [--no-plot]
"""

import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np

from neurofrb import (
    Instrument,
    make_filterbank,
    integer_delta_dm_grid,
    FDMTPlan,
    run_fdmt,
    TaylorPlan,
    run_taylor,
)
from neurofrb.encoders import delta_encode
from neurofrb.instrument import channel_delays_samples

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--no-plot", action="store_true")
parser.add_argument("--out", default="scripts/paper/fig2_fdmt_sensitivity.pdf")
args = parser.parse_args()

# ─────────────────────────────────────────────────────────────────────────────
# Instrument and pulse
# ─────────────────────────────────────────────────────────────────────────────

inst = Instrument(f_centre_mhz=408.0, bw_mhz=16.0, n_chan=64,
                  dt_ms=0.138, t_total_ms=1000.0)

DM_TRUE  = 200.0            # pc/cm³
SNR_IN   = 25.0             # injected S/N (pre-encoding)
T0_MS    = 400.0            # injection reference time at band edge (f_top_mhz)
WIDTH_MS = 4 * inst.dt_ms   # 4 samples ≈ 0.55 ms

# Compute expected dedispersed peak time in the output plane.
# inject_frb references to f_top_mhz = band edge; channel 0 centre has
# an additional dispersive delay of ch0_delay samples from that edge.
# The Gaussian centre in channel 0 is then width_samples//2 later.
width_samples = int(round(WIDTH_MS / inst.dt_ms))
ch0_delay     = int(channel_delays_samples(DM_TRUE, inst)[0])   # 21 samples
T_PEAK_MS     = T0_MS + (ch0_delay + width_samples // 2) * inst.dt_ms

print(f"Instrument: {inst.n_chan} ch, dt={inst.dt_ms} ms, BW={inst.bw_mhz} MHz")
print(f"Pulse: DM={DM_TRUE}, S/N={SNR_IN}, width={WIDTH_MS:.3f} ms ({width_samples} samp)")
print(f"Injection reference T0_MS={T0_MS} ms (band edge)  →  expected peak {T_PEAK_MS:.2f} ms")

filterbank = make_filterbank(inst, include_frb=True, dm_true=DM_TRUE, snr=SNR_IN,
                             t0_ms=T0_MS, width_ms=WIDTH_MS, seed=42)
THRESHOLD = 1.5
spikes = delta_encode(filterbank, threshold=THRESHOLD)
print(f"Encoder: delta, θ={THRESHOLD}σ, fire rate={spikes.mean()*100:.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# DM grids and dedispersion
# ─────────────────────────────────────────────────────────────────────────────

dm_grid = integer_delta_dm_grid(max_dm=250.0, instrument=inst)
print(f"DM grid: {len(dm_grid)} trials, [{dm_grid[0]:.1f}, {dm_grid[-1]:.1f}] pc/cm³\n")

fdmt_plan   = FDMTPlan(instrument=inst, max_dm=dm_grid[-1])
taylor_plan = TaylorPlan(dm_grid=dm_grid, instrument=inst)

print("Running FDMT (cumsum) …",    flush=True)
plane_cumsum = run_fdmt(spikes.astype(np.float32), fdmt_plan, init_mode="cumsum")
print("Running FDMT (no_smear) …",   flush=True)
plane_nosm   = run_fdmt(spikes.astype(np.float32), fdmt_plan, init_mode="no_smear")
print("Running Taylor …",           flush=True)
plane_taylor = run_taylor(spikes.astype(np.float32), taylor_plan)

fdmt_dm_idx   = int(np.argmin(np.abs(dm_grid          - DM_TRUE)))
taylor_dm_idx = int(np.argmin(np.abs(taylor_plan.dm_grid - DM_TRUE)))

def peak_snr(plane, dm_idx):
    row   = plane[dm_idx]
    valid = row[np.isfinite(row)]
    return float(np.nanmax(valid)) if valid.size > 0 else 0.0

snr_cumsum = peak_snr(plane_cumsum, fdmt_dm_idx)
snr_nosm   = peak_snr(plane_nosm,   fdmt_dm_idx)
snr_taylor = peak_snr(plane_taylor, taylor_dm_idx)

print()
print("─" * 55)
print(f"{'Algorithm':<25} {'DM row':>8} {'Peak S/N':>10}")
print("─" * 55)
print(f"{'FDMT (cumsum)':<25} {fdmt_dm_idx:>8} {snr_cumsum:>10.2f}")
print(f"{'FDMT (no_smear)':<25} {fdmt_dm_idx:>8} {snr_nosm:>10.2f}")
print(f"{'Taylor':<25} {taylor_dm_idx:>8} {snr_taylor:>10.2f}")
print("─" * 55)
ratio = snr_nosm / snr_cumsum if snr_cumsum > 0 else float("inf")
print(f"  no_smear / cumsum S/N ratio: {ratio:.2f}×")

if args.no_plot:
    sys.exit(0)

# ─────────────────────────────────────────────────────────────────────────────
# Plot — journal-quality 2×3 panel figure
# ─────────────────────────────────────────────────────────────────────────────

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator
except ImportError:
    print("\nmatplotlib not available; skipping plot.")
    sys.exit(0)

matplotlib.rcParams.update({
    "font.family":       "serif",
    "font.size":         9,
    "axes.labelsize":    9,
    "axes.titlesize":    9,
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

n_t    = plane_cumsum.shape[1]
t_axis = np.arange(n_t) * inst.dt_ms

# Time window centred on expected peak, ±40 ms
t_peak_idx = int(T_PEAK_MS / inst.dt_ms)
t_pad      = 300   # samples (≈ 41 ms)
t_lo       = max(0,   t_peak_idx - t_pad)
t_hi       = min(n_t, t_peak_idx + t_pad)

# DM window: ±80 DM trials around true DM
dm_window = 80

ALGOS = [
    ("FDMT (cumsum)",   plane_cumsum, dm_grid,             fdmt_dm_idx),
    ("FDMT (no smear)", plane_nosm,   dm_grid,             fdmt_dm_idx),
    ("Taylor tree",     plane_taylor, taylor_plan.dm_grid, taylor_dm_idx),
]
PEAK_SNR = [snr_cumsum, snr_nosm, snr_taylor]

# Double-column width (177 mm ≈ 6.97"); constrained_layout handles colorbars
fig, axes = plt.subplots(2, 3, figsize=(6.97, 4.6),
                          constrained_layout=True)

for col, (label, plane, dm_ax, dm_idx) in enumerate(ALGOS):
    lo  = max(0, dm_idx - dm_window)
    hi  = min(plane.shape[0], dm_idx + dm_window)
    sub = np.nan_to_num(plane[lo:hi, t_lo:t_hi], nan=0.0)

    vmax_i = max(float(np.nanpercentile(sub, 99.5)), 1e-3)

    # ── 2D DM-time heatmap ──
    ax = axes[0, col]
    im = ax.imshow(
        sub, aspect="auto", origin="lower",
        vmin=0, vmax=vmax_i, cmap="viridis",
        extent=[t_axis[t_lo], t_axis[t_hi - 1],
                dm_ax[lo], dm_ax[min(hi, len(dm_ax) - 1)]],
    )
    ax.axhline(DM_TRUE, color="white", lw=0.8, ls="--", alpha=0.9)
    ax.axvline(T_PEAK_MS, color="white", lw=0.8, ls=":", alpha=0.9)
    ax.set_title(label)
    ax.set_xlabel(r"Time (ms)")
    ax.set_ylabel(r"DM (pc cm$^{-3}$)")
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())

    cb = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.96)
    cb.set_label("Amplitude", labelpad=3)
    cb.ax.tick_params(labelsize=7)

    # ── 1D slice through true-DM row ──
    ax2 = axes[1, col]
    row = np.nan_to_num(plane[dm_idx], nan=0.0)
    ax2.plot(t_axis[t_lo:t_hi], row[t_lo:t_hi],
             color="#2d6fa4", lw=0.9)
    ref_line = ax2.axvline(T_PEAK_MS, color="#c0392b", lw=0.9, ls="--")
    ax2.set_xlabel(r"Time (ms)")
    ax2.set_ylabel("Amplitude")
    ax2.set_title(f"Peak = {PEAK_SNR[col]:.1f}")
    ax2.xaxis.set_minor_locator(AutoMinorLocator())
    ax2.yaxis.set_minor_locator(AutoMinorLocator())

# Single shared legend for the reference line, placed below the lower row
from matplotlib.lines import Line2D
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
