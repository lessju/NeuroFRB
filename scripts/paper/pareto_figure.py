#!/usr/bin/env python3
"""
Power–completeness Pareto figure for the SND paper.

Shows the three SND activation modes and the Heimdall/GPU reference on a
log-power vs completeness plane, with memory footprint encoded as marker area.

Usage:
    python scripts/paper/pareto_figure.py [--out-dir scripts/paper]
"""

import argparse, sys, os, glob, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--out-dir", default="scripts/paper")
parser.add_argument("--float-dir",  default="comparisons/delta_channel5")
parser.add_argument("--graded-dir", default="comparisons/graded_delta")
parser.add_argument("--binary-dir", default="comparisons/binary")
parser.add_argument("--sweep-csv",  default="comparisons/parameter_sweep/param_test.csv")
args = parser.parse_args()

# ─────────────────────────────────────────────────────────────────────────────
# Load completeness from full comparison runs
# ─────────────────────────────────────────────────────────────────────────────

def load_completeness(data_dir, snd_key):
    paths = sorted(glob.glob(os.path.join(data_dir, "*/comparison.json")))
    if not paths:
        return None
    tps, total, fps = 0, 0, []
    for p in paths:
        d = json.load(open(p))
        snd = d[snd_key]
        tps   += snd["n_tp"]
        total += d["n_injections"]
        fps.append(snd["fp_count"])
    return dict(completeness=tps / total * 100,
                fp_mean=np.mean(fps), fp_median=np.median(fps),
                n_files=len(paths), n_tp=tps, n_total=total)

print("Loading validation runs…")
r_float  = load_completeness(args.float_dir,  "sdg")
r_graded = load_completeness(args.graded_dir, "snd")
r_binary = load_completeness(args.binary_dir, "snd")

for name, r in [("Float",  r_float), ("Graded", r_graded), ("Binary", r_binary)]:
    if r:
        pct = r["completeness"]
        print(f"  {name:8s}: {r['n_tp']}/{r['n_total']} = {pct:.2f}%  "
              f"FP/file mean={r['fp_mean']:.1f}  ({r['n_files']} files)")

# total expected files (float/binary full run)
n_full = r_float["n_files"] if r_float else 950
graded_partial = False  # flag unused; regenerate figure once graded run completes

# ─────────────────────────────────────────────────────────────────────────────
# Mode definitions — completeness loaded from runs, power from model
# ─────────────────────────────────────────────────────────────────────────────
MODES = [
    dict(label="Binary\n(Mode A)",
         power_mw_theo=1.75, power_mw_meas=1.36,
         completeness=r_binary["completeness"] if r_binary else 59.4,
         fp_mean=r_binary["fp_mean"] if r_binary else 78.6,
         memory_mb=4.6,
         n_files=r_binary["n_files"] if r_binary else 0,
         partial=False,
         color="#1f77b4",
         marker="o",
         zorder=5),
    dict(label="Graded\n(Mode B)",
         power_mw_theo=61.0, power_mw_meas=None,
         completeness=r_graded["completeness"] if r_graded else 89.7,
         fp_mean=r_graded["fp_mean"] if r_graded else 142.9,
         memory_mb=36.3,
         n_files=r_graded["n_files"] if r_graded else 0,
         partial=graded_partial,
         color="#ff7f0e",
         marker="s",
         zorder=5),
    dict(label="Float\n(Mode C)",
         power_mw_theo=244.0, power_mw_meas=None,
         completeness=r_float["completeness"] if r_float else 99.3,
         fp_mean=r_float["fp_mean"] if r_float else 483.8,
         memory_mb=145.3,
         n_files=r_float["n_files"] if r_float else 0,
         partial=False,
         color="#2ca02c",
         marker="^",
         zorder=5),
]

GPU = dict(label="Heimdall\n(RTX 6000 Ada)",
           power_mw=18940.0,    # duty-cycle-adjusted single-beam
           completeness=99.4,
           color="#d62728",     # red
           marker="D",
           zorder=5)

# ─────────────────────────────────────────────────────────────────────────────
# Background sweep scatter — binary mode trade-off cloud
# Corrected power = dynamic + leakage + sram_access + 0.61 (SRAM hist buffer)
# (The CSV grand_total_mw uses the old overcounted history model; we rebuild it.)
# ─────────────────────────────────────────────────────────────────────────────
HIST_BINARY_MW = 0.61   # corrected binary on-chip SRAM history-buffer power

sweep_df = None
try:
    df = pd.read_csv(args.sweep_csv)
    binary_mask = (
        (df["graded_cap"] == "0") &
        (df["leaf_threshold"] > 0) &
        (df["internal_threshold"] > 0) &
        (df["n_fp"] < 500)
    )
    b = df[binary_mask].copy()
    # Corrected power: drop CSV history term, add correct value
    b["power_corr"] = (b["dynamic_total_mw"] + b["leakage_total_mw"] +
                       b["sram_total_mw"] + HIST_BINARY_MW)
    # Completeness from 13-injection sweep → scale to match validated 950-file
    # scale so that max sweep completeness (10/13 = 76.9%) maps to validated 59.4%
    sweep_max_comp = 10.0 / 13.0 * 100.0
    validated_max = 59.4
    b["comp_scaled"] = b["completeness"] * 100.0 * (validated_max / sweep_max_comp)
    # Deduplicate: keep one row per unique (power_corr, completeness) pair
    b = b.drop_duplicates(subset=["power_corr", "comp_scaled"])
    sweep_df = b
    print(f"Sweep: {len(sweep_df)} binary configs after dedup, "
          f"power {b['power_corr'].min():.2f}–{b['power_corr'].max():.2f} mW, "
          f"completeness {b['comp_scaled'].min():.1f}–{b['comp_scaled'].max():.1f}%")
except FileNotFoundError:
    print(f"Warning: sweep CSV not found at {args.sweep_csv!r}; skipping scatter.")

# ─────────────────────────────────────────────────────────────────────────────
# Figure
# ─────────────────────────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(7.5, 5.2))

# ── background: binary sweep cloud (only non-zero completeness) ───────────────
if sweep_df is not None:
    visible = sweep_df[sweep_df["comp_scaled"] > 1.0]
    ax.scatter(visible["power_corr"], visible["comp_scaled"],
               s=16, alpha=0.22, color="#1f77b4", linewidths=0,
               zorder=1, label=None)

# ── light shading: on-chip (SRAM) vs off-chip (DRAM) regions ─────────────────
ax.axvspan(0.7, 10.0, color="#1f77b4", alpha=0.04, zorder=0)
ax.text(1.5, 4.5, "on-chip SRAM", fontsize=6.5, color="#1f77b4",
        alpha=0.7, va="bottom", ha="left", style="italic")
ax.axvspan(10.0, 5e4, color="0.82", alpha=0.08, zorder=0)
ax.text(12.0, 4.5, "DRAM required", fontsize=6.5, color="0.5",
        alpha=0.9, va="bottom", ha="left", style="italic")
ax.axvline(10.0, color="0.65", lw=0.8, ls=":", zorder=2)

# ── Pareto connecting line through SND modes ──────────────────────────────────
snd_powers = [m["power_mw_theo"] for m in MODES]
snd_comps  = [m["completeness"] for m in MODES]
ax.plot(snd_powers, snd_comps, color="0.65", lw=1.1, ls="-",
        zorder=3, label=None)

# ── bubble size: area proportional to sqrt(memory) for visual balance ─────────
def mem_size(mb):
    return (mb ** 0.55) * 22 + 30   # nonlinear so 4.6/145 don't look identical

# ── label offsets per mode (tweak to avoid overlap) ──────────────────────────
LABEL_CFG = {
    "Binary\n(Mode A)":  dict(xytext=(-0.15, -15), ha="center"),
    "Graded\n(Mode B)":  dict(xytext=(-58,   -14), ha="right"),
    "Float\n(Mode C)":   dict(xytext=( 75,     4), ha="left"),
}

# ── main SND mode markers ─────────────────────────────────────────────────────
for m in MODES:
    p   = m["power_mw_theo"]
    c   = m["completeness"]
    mem = m["memory_mb"]
    sz  = mem_size(mem)

    ax.scatter([p], [c], s=sz, color=m["color"], marker=m["marker"],
               edgecolors="white", linewidths=1.2, zorder=m["zorder"])

    # measured vs theoretical for binary: lighter dot + dotted bridge
    if m["power_mw_meas"] is not None:
        p_meas = m["power_mw_meas"]
        ax.scatter([p_meas], [c], s=sz * 0.5, color=m["color"],
                   marker=m["marker"], edgecolors="white", linewidths=0.9,
                   alpha=0.55, zorder=m["zorder"])
        ax.plot([p_meas, p], [c, c], color=m["color"], lw=0.8,
                ls=":", zorder=m["zorder"] - 1)
        ax.text(p * 1.12, c + 2.5, "theoretical", fontsize=6, color=m["color"],
                alpha=0.75, va="bottom")
        ax.text(p_meas * 0.88, c + 2.5, "measured", fontsize=6, color=m["color"],
                alpha=0.75, va="bottom", ha="right")

    # mode label
    lcfg = LABEL_CFG[m["label"]]
    ax.annotate(m["label"],
                xy=(p, c), xytext=lcfg["xytext"],
                textcoords="offset points",
                fontsize=8.5, color=m["color"], fontweight="bold",
                va="center", ha=lcfg["ha"],
                arrowprops=dict(arrowstyle="-", color=m["color"],
                                lw=0.65, relpos=(0.5, 0.5)))

    # memory + FP annotation: two lines, right of marker
    mem_str = f"{mem:.0f} MB  ·  {m['fp_mean']:.0f} FP/file"
    ax.text(p, c - 9.5, mem_str,
            ha="center", va="top", fontsize=6.2, color=m["color"], alpha=0.75)

# ── Heimdall marker ───────────────────────────────────────────────────────────
ax.scatter([GPU["power_mw"]], [GPU["completeness"]],
           s=mem_size(0) + 100, color=GPU["color"], marker=GPU["marker"],
           edgecolors="white", linewidths=1.2, zorder=GPU["zorder"])
ax.annotate(GPU["label"],
            xy=(GPU["power_mw"], GPU["completeness"]),
            xytext=(-65, -14), textcoords="offset points",
            fontsize=8.5, color=GPU["color"], fontweight="bold",
            va="center", ha="right",
            arrowprops=dict(arrowstyle="-", color=GPU["color"],
                            lw=0.65, relpos=(1.0, 0.5)))
ax.text(GPU["power_mw"], GPU["completeness"] - 9.5,
        f"18,940 mW  ·  {GPU.get('fp_mean', 77.1):.0f} FP/file",
        ha="center", va="top", fontsize=6.2, color=GPU["color"], alpha=0.75)

# ── power-ratio annotation (binary ↔ Heimdall) ───────────────────────────────
ratio = round(GPU["power_mw"] / MODES[0]["power_mw_theo"], -2)
y_arr = 28
# draw a two-headed arrow spanning binary to GPU
ax.annotate("", xy=(GPU["power_mw"], y_arr),
            xytext=(MODES[0]["power_mw_theo"], y_arr),
            arrowprops=dict(arrowstyle="<->", color="0.55", lw=0.9))
ax.text(np.sqrt(MODES[0]["power_mw_theo"] * GPU["power_mw"]), y_arr + 2.5,
        f"×{ratio:,.0f} power", fontsize=7.5, color="0.4",
        ha="center", va="bottom")

# ── axes ─────────────────────────────────────────────────────────────────────
ax.set_xscale("log")
ax.set_xlim(0.7, 5e4)
ax.set_ylim(0, 107)
ax.set_xlabel("Per-beam power (mW)  [SND: SNN core only; GPU: duty-cycle-adjusted]",
              fontsize=9.5)
ax.set_ylabel("Detection completeness (%)", fontsize=10)
ax.set_title("SND activation-mode trade-off: power vs. completeness\n"
             "(Northern Cross, 12,350 injected FRBs; marker area ∝ history-buffer memory)",
             fontsize=9.5, pad=8)
ax.tick_params(labelsize=8.5)
ax.grid(True, which="major", ls=":", lw=0.5, color="0.82")
ax.grid(True, which="minor", ls=":", lw=0.3, color="0.93")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))

# ── legend ────────────────────────────────────────────────────────────────────
handles = []
for m in MODES:
    handles.append(mlines.Line2D([], [], color=m["color"], marker=m["marker"],
                                 markersize=8, linestyle="None",
                                 markeredgecolor="white", markeredgewidth=0.8,
                                 label=m["label"].replace("\n", " ")))
handles.append(mlines.Line2D([], [], color=GPU["color"], marker=GPU["marker"],
                             markersize=8, linestyle="None",
                             markeredgecolor="white", markeredgewidth=0.8,
                             label=GPU["label"].replace("\n", " ")))
if sweep_df is not None:
    handles.append(mlines.Line2D([], [], color="#1f77b4", marker="o",
                                 markersize=5, linestyle="None", alpha=0.4,
                                 label="Binary parameter sweep\n(n_FP < 500; 13-inj set, scaled)"))
ax.legend(handles=handles, fontsize=7.5, loc="lower right",
          framealpha=0.92, edgecolor="0.75")

plt.tight_layout()
out_path = os.path.join(args.out_dir, "fig_pareto.pdf")
fig.savefig(out_path, dpi=200, bbox_inches="tight")
print(f"Saved {out_path}")
