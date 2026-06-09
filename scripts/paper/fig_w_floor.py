#!/usr/bin/env python3
"""
W-dependent sensitivity floor.

Measured single-pulse pipeline S/N vs scrunched pulse width W_S for each
viable (K_L, K_I) binary-mode configuration in Table 1 (S/N_in=20, one
injection per scrunch band).  For the recommended operating point (K_L=2,
K_I=2) only, the theoretical SNR_A(W) from equation 3 (p_sig=1) is overlaid
as a dashed curve; the gap at W_S=1 directly visualises the cascade failure.

Usage:
    python scripts/paper/fig_w_floor.py [--out-dir scripts/paper]
"""

import argparse, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D

matplotlib.rcParams.update({
    "font.family":        "serif",
    "font.size":          9,
    "axes.labelsize":     10,
    "xtick.labelsize":    8.5,
    "ytick.labelsize":    9,
    "legend.fontsize":    7.5,
    "axes.linewidth":     0.7,
    "lines.linewidth":    1.3,
    "xtick.major.width":  0.6,
    "ytick.major.width":  0.6,
    "xtick.minor.width":  0.4,
    "ytick.minor.width":  0.4,
    "xtick.direction":    "in",
    "ytick.direction":    "in",
    "xtick.top":          True,
    "ytick.right":        True,
})

parser = argparse.ArgumentParser()
parser.add_argument("--out-dir", default="scripts/paper")
args = parser.parse_args()

# ─────────────────────────────────────────────────────────────────────────────
# Table 1 data  (θ=1.5σ, C=4, B=8, B_root=4, S/N_in=20)
# Measured points order: [DM50/W_S=36, DM400/W_S=7, DM800/W_S=2, DM2000/W_S=1]
# p_noise: analytic root-level noise fire rate from cascade model
# ─────────────────────────────────────────────────────────────────────────────
W_S_VALS = [36, 7, 2, 1]

VIABLE = {
    (1, 3): dict(p_noise=0.24,    snr=[6.5, 3.8, 3.5, 3.9],
                 color="#9467bd", marker="v", label=r"$K_L{=}1,\,K_I{=}3$"),
    (2, 2): dict(p_noise=2.2e-4,  snr=[5.6, 1.9, 3.1, 3.5],
                 color="#1f77b4", marker="o",
                 label=r"$K_L{=}2,\,K_I{=}2$ (rec.)", rec=True),
    (3, 1): dict(p_noise=0.25,    snr=[4.4, 3.6, 3.5, 3.5],
                 color="#8c564b", marker="s", label=r"$K_L{=}3,\,K_I{=}1$"),
    (4, 1): dict(p_noise=5.1e-3,  snr=[7.2, 3.5, 5.5, 6.6],
                 color="#e377c2", marker="D", label=r"$K_L{=}4,\,K_I{=}1$"),
}

FAIL_KEYS = [(2, 3), (3, 2), (4, 2)]   # measured S/N = 0 at all W_S

REF = {
    "graded": dict(snr=[4.9, 3.9, 3.8, 3.6], color="#ff7f0e", marker="P",
                   label=r"Graded ($\theta{=}0.75\sigma$)", ls="--"),
    "float":  dict(snr=[9.0, 3.6, 3.6, 3.9], color="#2ca02c", marker="P",
                   label=r"Float ($\theta{=}1.5\sigma$)", ls="--"),
}

# ─────────────────────────────────────────────────────────────────────────────
# Theoretical SNR_A(W) — eq. 3 with p_sig = 1:
#   SNR_A(W) = sqrt(W) * (1 - p_n) / sqrt(p_n*(1-p_n))  = sqrt(W) * hat_S(1)
# ─────────────────────────────────────────────────────────────────────────────
def hat_s1(p_n):
    if p_n <= 0 or p_n >= 1:
        return np.inf
    return (1.0 - p_n) / np.sqrt(p_n * (1.0 - p_n))


W_CONT = np.geomspace(0.72, 60, 400)

Y_MIN, Y_MAX = 0.30, 600.0

# ─────────────────────────────────────────────────────────────────────────────
# Figure
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7.5, 5.2))

# ── W_S = 1 scatter-zone shading ─────────────────────────────────────────
ax.axvspan(0.72, 1.55, color="#d62728", alpha=0.05, zorder=0)
# label near the bottom of the zone, below the data cluster and away from the legend
ax.text(1.12, 0.90,
        r"$W_S{=}1$" + "\nzone",
        fontsize=6.5, color="#c0392b", ha="center", va="center",
        style="italic", alpha=0.85, zorder=3)

# ── marginal-detection threshold guide ───────────────────────────────────
ax.axhline(3.5, color="0.55", lw=0.7, ls=":", zorder=1)
ax.text(54.0, 3.35, "marginal S/N",
        fontsize=7.5, color="0.50", ha="right", va="top")

# ── cascade-failure rows (S/N = 0 at all W_S) ────────────────────────────
# A single representative grey dotted line at the plot floor
ax.plot(W_S_VALS, [0.37] * 4,
        color="0.65", ls=":", lw=1.0, marker="x", markersize=5.5,
        markeredgewidth=1.0, alpha=0.75, zorder=2,
        label=r"$(K_L{\geq}2,\,K_I{\geq}3)$ or $(K_L{\geq}3,\,K_I{\geq}2)$: S/N $= 0$")
ax.text(54.0, 0.40,
        r"S/N $= 0$ $\Rightarrow$ total cascade failure",
        fontsize=7.5, color="0.55", ha="right", va="bottom", style="italic")

# ── viable binary configurations ─────────────────────────────────────────
for (kl, ki), cfg in VIABLE.items():
    rec  = cfg.get("rec", False)

    # theoretical √W curve — recommended point only (p_sig=1 valid here)
    if rec:
        hs = hat_s1(cfg["p_noise"])
        ax.plot(W_CONT, np.clip(hs * np.sqrt(W_CONT), Y_MIN * 0.9, Y_MAX * 1.05),
                color=cfg["color"], ls="--", lw=2.0, alpha=0.80, zorder=5)

    # measured points (solid, on top)
    ax.plot(W_S_VALS, cfg["snr"],
            color=cfg["color"], ls="-",
            lw=2.4 if rec else 1.6,
            marker=cfg["marker"],
            markersize=9 if rec else 7,
            markeredgecolor="white", markeredgewidth=0.9,
            label=cfg["label"],
            zorder=7 if rec else 6)

# ── reference rows (graded / float) ──────────────────────────────────────
for ref in REF.values():
    ax.plot(W_S_VALS, ref["snr"],
            color=ref["color"], ls=ref["ls"], lw=1.7,
            marker=ref["marker"], markersize=7.5,
            markeredgecolor="white", markeredgewidth=0.8,
            label=ref["label"], alpha=0.85, zorder=3)

# ── cascade failure annotation for (K_L=2, K_I=2) ────────────────────────
rec_cfg  = VIABLE[(2, 2)]
hs_rec   = hat_s1(rec_cfg["p_noise"])   # 67.5
meas_w1  = rec_cfg["snr"][-1]          # 3.5  (W_S = 1 point)
col_rec  = rec_cfg["color"]

# double-headed bracket arrow spanning the gap at W_S=1
arrow_x  = 0.94
arrow_lo = meas_w1 * 1.28            # just above the measured marker
arrow_hi = min(hs_rec * 0.97, Y_MAX * 0.92)
ax.annotate("",
    xy=(arrow_x, arrow_hi), xytext=(arrow_x, arrow_lo),
    arrowprops=dict(arrowstyle="<->", color=col_rec, lw=1.5, mutation_scale=9),
    zorder=9)

# text box placed immediately to the right of the arrow, at the log-midpoint
mid_y = np.exp(0.5 * (np.log(arrow_lo) + np.log(arrow_hi)))
ax.text(1.05, mid_y,
        "cascade\nfailure\n" + r"${\approx}20{\times}$",
        fontsize=7.5, color=col_rec, va="center", ha="left", zorder=10,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=col_rec,
                  lw=0.8, alpha=0.93))

# label the theoretical intercept — simple right-justified text, no arrow
ax.text(1.65, hs_rec * 1.08,
        r"$\hat{S}(W_S{=}1)=67.5$",
        fontsize=6.8, color=col_rec, ha="left", va="bottom", zorder=10,
        bbox=dict(boxstyle="round,pad=0.12", fc="white", alpha=0.80, lw=0))

# ── axes ──────────────────────────────────────────────────────────────────
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.72, 55)
ax.set_ylim(Y_MIN, Y_MAX)

# x-ticks: W_S value in large type, DM in smaller type below
ax.set_xticks([1, 2, 7, 36])
ax.set_xticklabels(
    ["1\n(DM 2000)", "2\n(DM 800)", "7\n(DM 400)", "36\n(DM 50)"])
ax.set_xlabel(r"Scrunched pulse width $W_S$ (samples)")
ax.set_ylabel(r"Pipeline S/N  (S/N$_{\rm in}=20$,  $\theta=1.5\sigma$)")

# y-ticks: explicit decades for readability on log scale
y_ticks = [0.3, 1, 3, 10, 30, 100, 300]
ax.set_yticks(y_ticks)
ax.set_yticklabels([str(v) for v in y_ticks])
ax.yaxis.set_minor_locator(
    ticker.LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=20))
ax.yaxis.set_minor_formatter(ticker.NullFormatter())

ax.grid(True, which="major", ls=":", lw=0.5, color="0.82")
ax.grid(True, which="minor", ls=":", lw=0.3, color="0.90")

# ── legend ────────────────────────────────────────────────────────────────
proxy_theory = Line2D([0], [0], color="#1f77b4", ls="--", lw=1.6,
                      label=r"Predicted $\hat{S}(1)\cdot\sqrt{W}$, rec. point (eq. 3)")
handles, labels = ax.get_legend_handles_labels()
# put the proxy first, before the data series
handles.insert(0, proxy_theory)
labels.insert(0, proxy_theory.get_label())

ax.legend(handles, labels,
          fontsize=7.5, loc="upper right",
          framealpha=0.94, edgecolor="0.72",
          handlelength=2.0, handletextpad=0.5,
          borderpad=0.5, labelspacing=0.30)

plt.tight_layout(pad=1.2)

out_path = os.path.join(args.out_dir, "fig_w_floor.pdf")
fig.savefig(out_path, dpi=300, bbox_inches="tight")
print(f"Saved {out_path}")
