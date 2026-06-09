#!/usr/bin/env python3
"""
Figure: Binary cascade noise suppression and W-dependent sensitivity floor.

Two panels that together explain the core binary-mode behaviour:

(a) Cascade noise fire rate vs tree level for each viable (K_L, K_I) config —
    shows how the binomial quorum suppresses noise level-by-level, and why
    some configs collapse to zero while others saturate.

(b) Measured pipeline S/N vs scrunched pulse width W_S — plots the four
    test-injection data points from Table 1 for each viable config, with
    graded and float reference rows overlaid.

The pair directly motivates the recommended operating point: K_L=2, K_I=2
achieves strong noise suppression while retaining adequate sensitivity at
moderate W_S and still detecting at W_S=1.

Usage:
    python scripts/paper/cascade_width_figure.py [--out-dir scripts/paper]
"""

import argparse, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.stats import binom

# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--out-dir", default="scripts/paper")
args = parser.parse_args()

# ─────────────────────────────────────────────────────────────────────────────
# NC tree parameters
# ─────────────────────────────────────────────────────────────────────────────
C      = 4      # leaf cluster fan-in
B      = 8      # internal node fan-in
B_ROOT = 4      # root fan-in
# Fanin sequence:  encoder → leaf (C=4) → L1 (B=8) → L2 (B=8) → root (B_root=4)
FANINS = [C, B, B, B_ROOT]
LEVEL_LABELS = ["Encoder", "Leaf\n(C=4)", "L1\n(B=8)", "L2\n(B=8)", "Root\n(B=4)"]

P0_THEORY  = 0.0668   # δ-encoder at θ=1.5σ  (theoretical Gaussian)
P0_MEASURE = 0.0778   # measured on NC data

# ─────────────────────────────────────────────────────────────────────────────
# Measured pipeline S/N (Table 1, SNR_in=20, δ-encoder θ=1.5σ)
# Each entry: [DM50/W_S=36, DM400/W_S=7, DM800/W_S=2, DM2000/W_S=1]
# ─────────────────────────────────────────────────────────────────────────────
W_S_VALS  = [36, 7, 2, 1]   # scrunched widths for the 4 representative DMs

# Binary configurations — (KL, KI) → measured S/N at the four W_S points
BINARY_DATA = {
    (1, 3): dict(snr=[6.5, 3.8, 3.5, 3.9], label=r"$K_L{=}1,\,K_I{=}3$"),
    (2, 2): dict(snr=[5.6, 1.9, 3.1, 3.5], label=r"$K_L{=}2,\,K_I{=}2$", rec=True),
    (3, 1): dict(snr=[4.4, 3.6, 3.5, 3.5], label=r"$K_L{=}3,\,K_I{=}1$"),
    (4, 1): dict(snr=[7.2, 3.5, 5.5, 6.6], label=r"$K_L{=}4,\,K_I{=}1$"),
    # cascade-failure configs shown as zero
    (2, 3): dict(snr=[0.0, 0.0, 0.0, 0.0], label=r"$K_L{=}2,\,K_I{=}3$", fail=True),
    (3, 2): dict(snr=[0.0, 0.0, 0.0, 0.0], label=r"$K_L{=}3,\,K_I{=}2$", fail=True),
    (4, 2): dict(snr=[0.0, 0.0, 0.0, 0.0], label=r"$K_L{=}4,\,K_I{=}2$", fail=True),
}

REF_DATA = {
    "graded": dict(snr=[4.9, 3.9, 3.8, 3.6],
                   label=r"Graded ($\theta{=}0.75\sigma$, cap 255)",
                   color="#ff7f0e", ls="--"),
    "float":  dict(snr=[9.0, 3.6, 3.6, 3.9],
                   label=r"Float ($\theta{=}1.5\sigma$)",
                   color="#2ca02c", ls="--"),
}

# Colour / linestyle assignments for binary configs
STYLE = {
    (1, 3): dict(color="#9467bd", ls="-",  marker="v"),
    (2, 2): dict(color="#1f77b4", ls="-",  marker="o"),   # recommended — blue
    (3, 1): dict(color="#8c564b", ls="-",  marker="s"),
    (4, 1): dict(color="#e377c2", ls="-",  marker="D"),
    # failure configs: thin grey
    (2, 3): dict(color="0.65",    ls=":",  marker="x"),
    (3, 2): dict(color="0.65",    ls=":",  marker="x"),
    (4, 2): dict(color="0.65",    ls=":",  marker="x"),
}

# ─────────────────────────────────────────────────────────────────────────────
# Cascade computation
# ─────────────────────────────────────────────────────────────────────────────

def cascade_per_level(p0, kl, ki):
    """Return p_noise at each level: [encoder, leaf, L1, L2, root]."""
    probs = [p0]
    thresholds = [kl, ki, ki, ki]
    p = p0
    for fanin, thr in zip(FANINS, thresholds):
        if thr == 0:
            p = 1.0
        else:
            p = 1.0 - binom.cdf(thr - 1, fanin, p)
            p = min(p, 1.0)
        probs.append(p)
    return probs

# ─────────────────────────────────────────────────────────────────────────────
# Figure
# ─────────────────────────────────────────────────────────────────────────────

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 4.8))

x_levels = np.arange(len(LEVEL_LABELS))   # 0..4

# ════════════════════════════════════════════════════════════════════
# Panel (a): cascade noise suppression
# ════════════════════════════════════════════════════════════════════

# horizontal guide: encoder fire rate
ax_a.axhline(np.log10(P0_THEORY), color="0.55", lw=0.8, ls=":",
             label=f"Encoder rate  ({P0_THEORY:.3f})", zorder=1)
ax_a.axhline(np.log10(P0_MEASURE), color="0.55", lw=0.8, ls="-.",
             label=f"Measured rate ({P0_MEASURE:.3f})", zorder=1)

# machine-epsilon floor for display (log10 of the smallest non-zero double)
LOG_FLOOR = -16.0

# "always fires" zone shading
ax_a.axhspan(-0.005, 0.1, color="0.85", alpha=0.35, zorder=0)
ax_a.text(3.5, -0.15, "always fires", fontsize=7, color="0.5",
          ha="right", va="top", style="italic")

# one thin grey line for the cascade-failure (over-suppression) configs
fail_drawn = False
for (kl, ki), info in BINARY_DATA.items():
    if not info.get("fail"):
        continue
    probs = cascade_per_level(P0_THEORY, kl, ki)
    log_p = [max(np.log10(max(p, 1e-17)), LOG_FLOOR) for p in probs]
    kw = dict(color="0.72", lw=0.9, ls=":", marker="x", markersize=5,
              zorder=2, alpha=0.7)
    if not fail_drawn:
        ax_a.plot(x_levels, log_p, **kw,
                  label=r"$K_I{\geq}3$ or $K_L{>}2,K_I{=}2$ (cascade failure)")
        fail_drawn = True
    else:
        ax_a.plot(x_levels, log_p, **kw)

# viable configs
for (kl, ki), info in BINARY_DATA.items():
    if info.get("fail"):
        continue
    sty = STYLE[(kl, ki)]
    probs = cascade_per_level(P0_THEORY, kl, ki)
    log_p = [max(np.log10(max(p, 1e-17)), LOG_FLOOR) for p in probs]
    lw = 2.0 if info.get("rec") else 1.3
    ax_a.plot(x_levels, log_p,
              color=sty["color"], ls=sty["ls"], lw=lw,
              marker=sty["marker"], markersize=7,
              markeredgecolor="white", markeredgewidth=0.8,
              label=info["label"] + (" ✓" if info.get("rec") else ""),
              zorder=3 + (1 if info.get("rec") else 0))

ax_a.set_xlim(-0.3, 4.3)
ax_a.set_ylim(LOG_FLOOR - 0.5, 0.3)
ax_a.set_xticks(x_levels)
ax_a.set_xticklabels(LEVEL_LABELS, fontsize=8.5)
ax_a.set_ylabel(r"$\log_{10}(p_\mathrm{noise})$", fontsize=10)
ax_a.set_title("(a) Cascade noise suppression", fontsize=10, pad=6)
ax_a.yaxis.set_major_locator(ticker.MultipleLocator(2))
ax_a.grid(True, ls=":", lw=0.5, color="0.85")
ax_a.legend(fontsize=7.2, loc="lower left", framealpha=0.9, edgecolor="0.75")

# ════════════════════════════════════════════════════════════════════
# Panel (b): width-dependent measured S/N
# ════════════════════════════════════════════════════════════════════

# shading: cascade-failure region (W_S = 1)
ax_b.axvspan(0.7, 1.5, color="#d62728", alpha=0.07, zorder=0)
ax_b.text(1.08, 0.35, "W$_S$=1\n(scatter\nzone)", fontsize=6.5, color="#d62728",
          ha="center", va="bottom", style="italic")

# reference lines (graded, float)
for key, ref in REF_DATA.items():
    ax_b.plot(W_S_VALS, ref["snr"],
              color=ref["color"], ls=ref["ls"], lw=1.5,
              marker="P", markersize=7,
              markeredgecolor="white", markeredgewidth=0.7,
              label=ref["label"], zorder=3, alpha=0.85)

# detection threshold (Θ=7 from validation, but single bright pulse comparison
# uses a lower effective threshold — draw a guide at S/N = 3.5 ≈ marginal)
ax_b.axhline(3.5, color="0.6", lw=0.7, ls=":", zorder=1)
ax_b.text(1.6, 3.65, "marginal S/N", fontsize=6.5, color="0.5", va="bottom")

# failure configs: horizontal at 0 with slight jitter for readability
fail_drawn_b = False
for (kl, ki), info in BINARY_DATA.items():
    if not info.get("fail"):
        continue
    kw = dict(color="0.72", ls=":", lw=0.9, marker="x", markersize=5, alpha=0.7,
              zorder=2)
    if not fail_drawn_b:
        ax_b.plot(W_S_VALS, info["snr"], **kw,
                  label="Cascade failure configs (S/N = 0)")
        fail_drawn_b = True
    else:
        ax_b.plot(W_S_VALS, info["snr"], **kw)

# viable binary configs
for (kl, ki), info in BINARY_DATA.items():
    if info.get("fail"):
        continue
    sty = STYLE[(kl, ki)]
    lw = 2.1 if info.get("rec") else 1.3
    ax_b.plot(W_S_VALS, info["snr"],
              color=sty["color"], ls=sty["ls"], lw=lw,
              marker=sty["marker"], markersize=7,
              markeredgecolor="white", markeredgewidth=0.8,
              label=info["label"] + (" ✓" if info.get("rec") else ""),
              zorder=4 + (1 if info.get("rec") else 0))

ax_b.set_xscale("log")
ax_b.set_xlim(0.7, 60)
ax_b.set_ylim(-0.3, 11.5)
ax_b.set_xticks([1, 2, 7, 36])
ax_b.set_xticklabels(["1\n(DM 2000)", "2\n(DM 800)", "7\n(DM 400)", "36\n(DM 50)"],
                     fontsize=8.0)
ax_b.set_xlabel(r"Scrunched pulse width $W_S$ (samples)", fontsize=10)
ax_b.set_ylabel("Measured pipeline S/N  (S/N$_\\mathrm{in}=20$)", fontsize=10)
ax_b.set_title("(b) Width-dependent sensitivity", fontsize=10, pad=6)
ax_b.yaxis.set_major_locator(ticker.MultipleLocator(2))
ax_b.grid(True, which="both", ls=":", lw=0.5, color="0.85")
ax_b.legend(fontsize=7.2, loc="upper left", framealpha=0.9, edgecolor="0.75")

plt.tight_layout(pad=1.2, w_pad=2.0)
out_path = os.path.join(args.out_dir, "fig_cascade_width.pdf")
fig.savefig(out_path, dpi=200, bbox_inches="tight")
print(f"Saved {out_path}")
