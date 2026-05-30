#!/usr/bin/env python3
"""§2.3 — Operating-point characterisation figure (Figure 5).

Two panels produced from the parameter sweep CSV:

  (a) Per-band completeness heatmap: rows = (K_L, K_I) threshold pairs,
      columns = scrunch bands (S=1..16), colour = completeness fraction.
      Fixed at the recommended encoder threshold, detection threshold, and
      noise floor.  Visually confirms the cascade failure at S=8 and S=16
      for all K_I >= 2 configurations across the full injection population.

  (b) Completeness vs false-positive-per-injection Pareto curves for the
      three tree modes — binary (K_L=4, K_I=1), graded (cap=255), float —
      sweeping over detection threshold.  Shows where binary sits relative
      to the sensitivity ceiling and quantifies the completeness cost.

Also prints the key operating-point numbers for filling paper placeholders.

Usage:
  python scripts/paper/plot_sweep.py --csv results/sweep/sweep.csv [options]
"""

import sys
import os
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--csv", required=True, help="Parameter sweep CSV file")
parser.add_argument("--no-plot", action="store_true")
parser.add_argument("--out-dir", default="scripts/paper")
parser.add_argument("--enc-thr", type=float, default=1.5,
                    help="Encoder threshold for heatmap panel (default 1.5σ)")
parser.add_argument("--det-thr", type=float, default=6.0,
                    help="Detection threshold for heatmap panel (default 6.0)")
parser.add_argument("--noise-floor", type=float, default=0.15,
                    help="Binary noise floor for heatmap panel (default 0.15)")
args = parser.parse_args()

# ─────────────────────────────────────────────────────────────────────────────
# Load and clean
# ─────────────────────────────────────────────────────────────────────────────

try:
    import pandas as pd
except ImportError:
    print("pandas not available; install with: pip install pandas", file=sys.stderr)
    sys.exit(1)

df = pd.read_csv(args.csv)

for col in ["completeness", "fp_per_injection"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

BAND_COLS = sorted(
    [c for c in df.columns if c.startswith("completeness_S")],
    key=lambda c: int(c.replace("completeness_S", ""))
)
SCRUNCH_FACTORS = [int(c.replace("completeness_S", "")) for c in BAND_COLS]
for col in BAND_COLS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print(f"Loaded {len(df)} rows from {args.csv}")
print(f"Scrunch bands found: S={SCRUNCH_FACTORS}")

# ─────────────────────────────────────────────────────────────────────────────
# Mode masks
# ─────────────────────────────────────────────────────────────────────────────

def is_scalar_graded_cap(s):
    """True if graded_cap string is a scalar (not a per-band list)."""
    return "-" not in str(s)

def graded_cap_scalar(s):
    if is_scalar_graded_cap(s):
        try:
            return int(s)
        except (ValueError, TypeError):
            return 0
    return 0

df["_gcap_scalar"] = df["graded_cap"].apply(graded_cap_scalar)
df["_gcap_is_list"] = df["graded_cap"].apply(lambda s: "-" in str(s))

# Pure binary: leaf>0 or int>0, graded_cap=0 (scalar), no per-band graded
mask_binary = (
    ((df["leaf_threshold"] > 0) | (df["internal_threshold"] > 0))
    & (df["_gcap_scalar"] == 0)
    & (~df["_gcap_is_list"])
)

mask_binary_nolb = mask_binary

mask_graded = (
    (df["leaf_threshold"] == 0)
    & (df["internal_threshold"] == 0)
    & (df["_gcap_scalar"] > 0)
    & (~df["_gcap_is_list"])
)
mask_float = (
    (df["leaf_threshold"] == 0)
    & (df["internal_threshold"] == 0)
    & (df["_gcap_scalar"] == 0)
    & (~df["_gcap_is_list"])
)

# ─────────────────────────────────────────────────────────────────────────────
# Panel (a): heatmap data
# ─────────────────────────────────────────────────────────────────────────────

# Ordered (KL, KI) pairs matching LEAF_INT_PAIRS in sweep
PAIR_ORDER = [(1,1),(1,2),(1,3),(2,1),(2,2),(2,3),(2,4),(3,3),(3,4),(4,1)]

def build_heatmap(df_bin, enc_thr, det_thr, noise_floor):
    """Return 2D array [pairs × bands] of completeness, and list of row labels."""
    filt = df_bin[
        (np.abs(df_bin["encoder_threshold"] - enc_thr) < 1e-6)
        & (np.abs(df_bin["detection_threshold"] - det_thr) < 1e-6)
        & (np.abs(df_bin["binary_noise_floor"] - noise_floor) < 1e-6)
    ]

    n_pairs = len(PAIR_ORDER)
    n_bands = len(SCRUNCH_FACTORS)
    grid = np.full((n_pairs, n_bands), np.nan)

    for row_i, (kl, ki) in enumerate(PAIR_ORDER):
        row_data = filt[
            (filt["leaf_threshold"] == kl) & (filt["internal_threshold"] == ki)
        ]
        if row_data.empty:
            continue
        row_data = row_data.iloc[0]
        for col_j, S in enumerate(SCRUNCH_FACTORS):
            val = row_data.get(f"completeness_S{S}", np.nan)
            if pd.isna(val) or val == "":
                val = np.nan
            grid[row_i, col_j] = float(val)

    row_labels = [f"$K_L$={kl}, $K_I$={ki}" for kl, ki in PAIR_ORDER]
    return grid, row_labels

grid_nolb, row_labels = build_heatmap(
    df[mask_binary_nolb], args.enc_thr, args.det_thr, args.noise_floor
)

# ─────────────────────────────────────────────────────────────────────────────
# Panel (b): Pareto curves
# ─────────────────────────────────────────────────────────────────────────────

DET_THRESHOLDS = sorted(df["detection_threshold"].dropna().unique())

def pareto_curve(mask, enc_thr, kl=None, ki=None, noise_floor=0.0):
    """Extract (fp_per_inj, completeness) points sweeping detection threshold."""
    sub = df[mask & (np.abs(df["encoder_threshold"] - enc_thr) < 1e-6)]
    if kl is not None:
        sub = sub[(sub["leaf_threshold"] == kl) & (sub["internal_threshold"] == ki)]
    sub = sub[np.abs(sub["binary_noise_floor"] - noise_floor) < 1e-6]
    pts = []
    for det in sorted(sub["detection_threshold"].unique()):
        row = sub[np.abs(sub["detection_threshold"] - det) < 1e-6]
        if row.empty:
            continue
        row = row.iloc[0]
        fp  = float(row["fp_per_injection"])
        c   = float(row["completeness"])
        pts.append((fp, c, det))
    return pts

# Binary: recommended operating point (KL=4, KI=1)
pts_bin   = pareto_curve(mask_binary_nolb, enc_thr=1.5, kl=4, ki=1, noise_floor=0.15)
# Graded: best encoder threshold (θ=2.5)
pts_grad  = pareto_curve(mask_graded, enc_thr=2.5)
# Float: θ=1.5
pts_float = pareto_curve(mask_float, enc_thr=1.5)

# ─────────────────────────────────────────────────────────────────────────────
# Print table for paper
# ─────────────────────────────────────────────────────────────────────────────

def _fmt(v):
    return f"{v:.4f}" if not np.isnan(v) else "n/a"

print()
print("=" * 72)
print(f"Heatmap: θ={args.enc_thr}σ  det_thr={args.det_thr}  noise_floor={args.noise_floor}")
print("=" * 72)
header = f"  {'(KL,KI)':>14}" + "".join(f"  {'S='+str(S):>8}" for S in SCRUNCH_FACTORS)
print(header)
print("  " + "-" * (14 + 10 * len(SCRUNCH_FACTORS)))
for i, (kl, ki) in enumerate(PAIR_ORDER):
    row_str = f"  ({kl},{ki}):{'':>10}"
    for j in range(len(SCRUNCH_FACTORS)):
        v = grid_nolb[i, j]
        row_str += f"  {_fmt(v):>8}"
    mark = "  ← recommended" if (kl == 4 and ki == 1) else ""
    print(row_str + mark)

print()
print("=" * 72)
print("Pareto operating points (completeness @ fp/inj):")
print("=" * 72)
for mode, pts in [("binary KL=4 KI=1", pts_bin),
                  ("graded cap=255",    pts_grad),
                  ("float",             pts_float)]:
    print(f"\n  {mode}:")
    for fp, c, det in pts:
        print(f"    det={det:4.1f}:  completeness={c:.4f}  fp/inj={fp:.4f}")

if pts_bin:
    # Best binary point at the recommended detection threshold
    best = next(((fp, c) for fp, c, det in pts_bin if abs(det - 6.0) < 1e-6), None)
    if best:
        float_ref = next((c for fp, c, det in pts_float if abs(det - 6.0) < 1e-6), None)
        if float_ref:
            delta = float_ref - best[0]
            print(f"\n  Binary vs float at det=6.0:")
            print(f"    binary completeness:  {best[1]:.4f}")
            print(f"    float  completeness:  {float_ref:.4f}")
            print(f"    delta:                {delta:.4f} pp  ({delta*100:.2f} percentage points)")
            print(f"  → Abstract placeholder [%]: {abs(delta)*100:.1f} pp reduction")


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
    from matplotlib.colors import Normalize
    from mpl_toolkits.axes_grid1 import make_axes_locatable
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
    "lines.linewidth":   1.1,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.direction":   "in",
    "ytick.direction":   "in",
})

os.makedirs(args.out_dir, exist_ok=True)

COLORS = {"binary": "#e07b54", "graded": "#5b8db8", "float": "#6db86b"}
BAND_XLABELS = [f"$S={S}$" for S in SCRUNCH_FACTORS]

fig, axes = plt.subplots(
    1, 2,
    figsize=(6.97, 3.2),
    gridspec_kw={"width_ratios": [3, 2.5]},
    constrained_layout=True,
)

# ── Heatmap helper ────────────────────────────────────────────────────────────

def draw_heatmap(ax, grid, title, show_cbar=True):
    n_rows, n_cols = grid.shape
    norm = Normalize(vmin=0, vmax=1)
    cmap = matplotlib.cm.get_cmap("RdYlGn")  # red=0, yellow=0.5, green=1

    im = ax.imshow(grid, aspect="auto", norm=norm, cmap=cmap,
                   interpolation="nearest", origin="upper")

    # Annotate cells
    for i in range(n_rows):
        for j in range(n_cols):
            v = grid[i, j]
            if not np.isnan(v):
                txt = f"{v:.2f}"
                color = "white" if (v < 0.25 or v > 0.85) else "black"
                ax.text(j, i, txt, ha="center", va="center",
                        fontsize=6.0, color=color)

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(BAND_XLABELS, fontsize=7.5)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(row_labels, fontsize=7.0)
    ax.set_xlabel("Scrunch band", fontsize=8.5)
    ax.set_title(title, loc="left", fontsize=9)

    # Highlight recommended row (KL=4, KI=1 → last row)
    rec_idx = len(PAIR_ORDER) - 1
    for j in range(n_cols):
        ax.add_patch(plt.Rectangle(
            (j - 0.5, rec_idx - 0.5), 1, 1,
            linewidth=1.5, edgecolor="#222", facecolor="none", zorder=3
        ))

    if show_cbar:
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="4%", pad=0.05)
        cb = plt.colorbar(im, cax=cax)
        cb.set_label("Completeness", fontsize=7.5)
        cb.ax.tick_params(labelsize=7)
    return im

draw_heatmap(axes[0], grid_nolb,
             f"(a) Binary mode completeness\n"
             f"($\\theta={args.enc_thr}\\sigma$, $\\Theta={args.det_thr}$, "
             f"$\\sigma_{{\\min}}={args.noise_floor}$)",
             show_cbar=True)

# ── Pareto panel ─────────────────────────────────────────────────────────────
ax_p = axes[1]

for label, pts, color, marker in [
    ("Binary ($K_L=4$, $K_I=1$, $\\theta=1.5\\sigma$)", pts_bin,   COLORS["binary"], "o"),
    ("Graded (cap=255, $\\theta=2.5\\sigma$)",           pts_grad,  COLORS["graded"], "s"),
    ("Float ($\\theta=1.5\\sigma$)",                     pts_float, COLORS["float"],  "^"),
]:
    if not pts:
        continue
    fps  = [p[0] for p in pts]
    comp = [p[1] for p in pts]
    dets = [p[2] for p in pts]
    ax_p.plot(fps, comp, color=color, marker=marker, markersize=5,
              label=label, alpha=0.9, zorder=3)
    # Annotate with detection threshold at endpoints
    for fp, c, det in [(pts[0][0], pts[0][1], pts[0][2]),
                       (pts[-1][0], pts[-1][1], pts[-1][2])]:
        ax_p.annotate(f"$\\Theta={det:.0f}$", (fp, c),
                      textcoords="offset points", xytext=(4, 2),
                      fontsize=5.5, color=color, alpha=0.85)

ax_p.set_xscale("log")
ax_p.set_xlim(left=max(1e-3, ax_p.get_xlim()[0]))
ax_p.set_ylim(-0.02, 1.05)
ax_p.set_xlabel("False positives per injection")
ax_p.set_ylabel("Detection completeness")
ax_p.set_title("(b) Pareto curves", loc="left", fontsize=9)
ax_p.legend(fontsize=6.5, loc="lower left", framealpha=0.85)
ax_p.grid(which="both", lw=0.3, alpha=0.4)
ax_p.set_axisbelow(True)

fig_path = os.path.join(args.out_dir, "fig5_sweep_operating_points.pdf")
fig.savefig(fig_path, dpi=300, bbox_inches="tight")
print(f"\nFigure saved to {fig_path}")
