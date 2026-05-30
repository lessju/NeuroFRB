#!/usr/bin/env python3
"""Injection campaign statistics for the paper (§Validation).

Loads all per-filterbank subdirectories from a delta_channel directory and
produces two outputs:

1. DATASET DESCRIPTION TABLE  — for the Methods / Validation section:
     number of observation sessions, filterbanks, injections per filterbank,
     injection parameter distributions (DM, SNR, width), injection shape model.

2. DETECTION RESULTS TABLE — aggregate completeness, DM and time residuals
     for SND vs Heimdall.

3. FIGURE (fig_injection_statistics.pdf):
     Top row — histograms of injected DM, S/N, and width (dataset description).
     Bottom row — completeness vs S/N, completeness vs DM, DM recovery scatter.

Background data in the filterbanks are snapshots of real Northern Cross
observations taken on different days; 30 distinct observation sessions are
represented, identified by the alphabetic prefix in the directory names
(CUT_<session>_<index>_inj_13_processed).

Injection model: single-component Scattered Gaussian Burst (SGB) with no
spectral modulation and no sub-pulse drift.  DM and width are drawn
independently from log-uniform distributions.  S/N is drawn from a uniform
distribution in Heimdall matched-filter units.

Usage:
  python scripts/paper/injection_statistics.py \\
      --data-dir comparisons/delta_channel5 \\
      [--no-plot] [--out-dir scripts/paper]
"""

import sys, os, argparse, glob, json, csv
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data-dir", default="comparisons/delta_channel5",
                    help="Directory containing per-filterbank subdirectories")
parser.add_argument("--no-plot", action="store_true")
parser.add_argument("--out-dir", default="scripts/paper",
                    help="Output directory for PDF figures")
args = parser.parse_args()

# ─────────────────────────────────────────────────────────────────────────────
# Load injection parameter CSVs (full model parameters)
# ─────────────────────────────────────────────────────────────────────────────

csv_paths = sorted(glob.glob(os.path.join(args.data_dir, "*/*inj_params.csv")))
if not csv_paths:
    sys.exit(f"No *inj_params.csv found under {args.data_dir!r}")

print(f"Loading {len(csv_paths)} injection CSV files …", flush=True)

inj_dm_all, inj_snr_all, inj_w_all = [], [], []
inj_shapes = set()
n_per_fil   = []

for path in csv_paths:
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            inj_dm_all.append(float(row["DM"]))
            inj_snr_all.append(float(row["SNR"]))
            inj_w_all.append(float(row["FWHM_1"]) * 1000.0)   # s → ms
            inj_shapes.add(row["SHAPE"])
            rows.append(row)
    n_per_fil.append(len(rows))

inj_dm  = np.array(inj_dm_all)
inj_snr = np.array(inj_snr_all)
inj_w   = np.array(inj_w_all)

# Observation session codes from directory names (CUT_<code>_<n>_inj_13_processed)
from collections import Counter as _Counter
_session_of = lambda p: os.path.basename(os.path.dirname(p)).split("_")[1]
session_codes = sorted(set(_session_of(p) for p in csv_paths))
session_counts = _Counter(_session_of(p) for p in csv_paths)

# ─────────────────────────────────────────────────────────────────────────────
# Load comparison.json (detection results)
# ─────────────────────────────────────────────────────────────────────────────

json_paths = sorted(glob.glob(os.path.join(args.data_dir, "*/comparison.json")))
print(f"Loading {len(json_paths)} comparison.json files …", flush=True)

tp_snd, mi_snd = [], []
tp_hei, mi_hei = [], []
total_inj = 0

for path in json_paths:
    with open(path) as f:
        d = json.load(f)
    total_inj += d["n_injections"]
    tp_snd.extend(d["sdg"]["true_positives"])
    mi_snd.extend(d["sdg"]["missed_injections"])
    tp_hei.extend(d["heimdall"]["true_positives"])
    mi_hei.extend(d["heimdall"]["missed_injections"])

assert total_inj == len(inj_dm), \
    f"CSV total ({len(inj_dm)}) != JSON total ({total_inj})"

# Residuals for matched detections
snd_dm_err  = np.array([r["dm_err_pct"]  for r in tp_snd])
snd_t_err   = np.array([r["time_err_ms"] for r in tp_snd])
hei_dm_err  = np.array([r["dm_err_pct"]  for r in tp_hei])
hei_t_err   = np.array([r["time_err_ms"] for r in tp_hei])

snd_rec_dm = np.array([r["cand_dm"]  for r in tp_snd])
snd_inj_dm = np.array([r["inj_dm"]   for r in tp_snd])
hei_rec_dm = np.array([r["cand_dm"]  for r in tp_hei])
hei_inj_dm = np.array([r["inj_dm"]   for r in tp_hei])

# Detection flags (pooled, same order as inj_ arrays)
det_snd = np.array([True]  * len(tp_snd) + [False] * len(mi_snd))
det_hei = np.array([True]  * len(tp_hei) + [False] * len(mi_hei))

# ─────────────────────────────────────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────────────────────────────────────

def _pct(n, tot):  return 100.0 * n / tot
def _iqr(x):       return float(np.percentile(x, 75) - np.percentile(x, 25))
def _p95(x):       return float(np.percentile(np.abs(x), 95))

def binned_completeness(values, detected, bins):
    n_tot = np.histogram(values, bins=bins)[0].astype(float)
    n_det = np.histogram(values[detected], bins=bins)[0].astype(float)
    comp  = np.where(n_tot > 0, n_det / n_tot, np.nan)
    return 0.5 * (bins[:-1] + bins[1:]), comp, n_tot

# ─────────────────────────────────────────────────────────────────────────────
# ① Dataset description table
# ─────────────────────────────────────────────────────────────────────────────

print()
print("=" * 70)
print("① Simulated dataset description")
print("=" * 70)
print(f"  Background data")
print(f"    NC observation sessions   : {len(session_codes)}  "
      f"({', '.join(session_codes[:6])} …)")
print(f"    Filterbanks (130 s each)  : {len(csv_paths)}")
print(f"    Filterbanks per session   : {min(session_counts.values())} – "
      f"{max(session_counts.values())}  (median {int(np.median(list(session_counts.values())))})")
print()
print(f"  Injection model: {', '.join(sorted(inj_shapes))}  "
      f"(single-component scattered Gaussian burst;")
print(f"                   no spectral modulation, no sub-pulse drift)")
print(f"    Injections per filterbank : {int(np.median(n_per_fil))} (fixed)")
print(f"    Total injections          : {total_inj}")
print()
print(f"  Parameter distributions (all log-uniform except S/N):")
print(f"    DM    : {inj_dm.min():.0f} – {inj_dm.max():.0f} pc cm⁻³  "
      f"log-uniform  (median {np.median(inj_dm):.0f})")
print(f"    Width : {inj_w.min():.2f} – {inj_w.max():.1f} ms  "
      f"log-uniform  (median {np.median(inj_w):.2f})")
print(f"    S/N   : {inj_snr.min():.1f} – {inj_snr.max():.1f}  "
      f"uniform      (median {np.median(inj_snr):.1f},  Heimdall MF units)")
print()
print(f"  Width percentiles:")
for p in [5, 25, 50, 75, 95]:
    print(f"    {p:2d}th : {np.percentile(inj_w, p):.2f} ms")

# ─────────────────────────────────────────────────────────────────────────────
# ② Detection results table
# ─────────────────────────────────────────────────────────────────────────────

print()
print("=" * 70)
print("② Detection results (SND float mode vs Heimdall)")
print("=" * 70)
print(f"  Overall completeness:")
print(f"    SND      : {len(tp_snd)}/{total_inj} = {_pct(len(tp_snd), total_inj):.2f}%")
print(f"    Heimdall : {len(tp_hei)}/{total_inj} = {_pct(len(tp_hei), total_inj):.2f}%")
print()
print(f"  DM residuals (matched detections, in % of injected DM):")
print(f"    SND      : median {np.median(snd_dm_err):+.3f}%  "
      f"IQR {_iqr(snd_dm_err):.3f}%  95th |Δ| {_p95(snd_dm_err):.2f}%")
print(f"    Heimdall : median {np.median(hei_dm_err):+.3f}%  "
      f"IQR {_iqr(hei_dm_err):.3f}%  95th |Δ| {_p95(hei_dm_err):.2f}%")
print()
print(f"  Time residuals (matched detections, ms):")
print(f"    SND      : median {np.median(snd_t_err):+.3f} ms  "
      f"IQR {_iqr(snd_t_err):.3f} ms  95th |Δ| {_p95(snd_t_err):.1f} ms")
print(f"    Heimdall : median {np.median(hei_t_err):+.3f} ms  "
      f"IQR {_iqr(hei_t_err):.3f} ms  95th |Δ| {_p95(hei_t_err):.1f} ms")

SNR_BINS  = np.arange(3.0, 13.5, 0.5)
DM_BINS   = np.array([0, 50, 100, 200, 400, 600, 800, 1200, 1600, 2000, 3000])
WIDTH_BINS = np.logspace(np.log10(0.4), np.log10(150), 13)

snr_cen, comp_snd_snr, n_snr = binned_completeness(inj_snr, det_snd, SNR_BINS)
_,       comp_hei_snr, _     = binned_completeness(inj_snr, det_hei, SNR_BINS)
dm_cen,  comp_snd_dm,  n_dm  = binned_completeness(inj_dm,  det_snd, DM_BINS)
_,       comp_hei_dm,  _     = binned_completeness(inj_dm,  det_hei, DM_BINS)
w_cen,   comp_snd_w,   n_w   = binned_completeness(inj_w,   det_snd, WIDTH_BINS)
_,       comp_hei_w,   _     = binned_completeness(inj_w,   det_hei, WIDTH_BINS)

def _print_comp(label, centres, comp_snd, comp_hei, n_tot, fmt=".1f"):
    print(f"\n  Completeness vs {label}:")
    print(f"  {'Bin':>10}  {'N':>5}  {'SND':>7}  {'Heimdall':>8}")
    print("  " + "─" * 36)
    for c, cs, ch, n in zip(centres, comp_snd, comp_hei, n_tot):
        if n == 0: continue
        print(f"  {c:>10{fmt}}  {int(n):>5}  "
              f"{'—' if np.isnan(cs) else f'{cs*100:.1f}%':>7}  "
              f"{'—' if np.isnan(ch) else f'{ch*100:.1f}%':>8}")

_print_comp("S/N",  snr_cen, comp_snd_snr, comp_hei_snr, n_snr)
_print_comp("DM",   dm_cen,  comp_snd_dm,  comp_hei_dm,  n_dm)
_print_comp("width",w_cen,   comp_snd_w,   comp_hei_w,   n_w,  fmt=".2f")

# ─────────────────────────────────────────────────────────────────────────────
# Figure
# ─────────────────────────────────────────────────────────────────────────────

if args.no_plot:
    sys.exit(0)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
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

C_SND = "#5b8db8"
C_HEI = "#e07b54"

os.makedirs(args.out_dir, exist_ok=True)

fig, axes = plt.subplots(2, 3, figsize=(6.97, 4.6), constrained_layout=True)
(ax_dm_hist, ax_snr_hist, ax_w_hist,
 ax_comp_snr, ax_comp_dm, ax_scatter) = axes.flat

# ── (a) DM distribution ──────────────────────────────────────────────────────
dm_hist_bins = np.logspace(np.log10(10), np.log10(3000), 31)
ax_dm_hist.hist(inj_dm, bins=dm_hist_bins, color=C_SND, alpha=0.85, lw=0.5, edgecolor="white")
ax_dm_hist.set_xscale("log")
ax_dm_hist.xaxis.set_major_formatter(ticker.LogFormatterMathtext())
ax_dm_hist.set_xlabel("Injected DM (pc cm$^{-3}$)")
ax_dm_hist.set_ylabel("Count")
ax_dm_hist.set_title("(a) DM distribution", loc="left", fontsize=9)

# ── (b) S/N distribution ─────────────────────────────────────────────────────
ax_snr_hist.hist(inj_snr, bins=np.arange(3, 13.5, 0.5),
                 color=C_SND, alpha=0.85, lw=0.5, edgecolor="white")
ax_snr_hist.set_xlabel("Injected S/N (Heimdall MF units)")
ax_snr_hist.set_ylabel("Count")
ax_snr_hist.set_title("(b) S/N distribution", loc="left", fontsize=9)

# ── (c) Width distribution ───────────────────────────────────────────────────
ax_w_hist.hist(inj_w, bins=WIDTH_BINS, color=C_SND, alpha=0.85, lw=0.5, edgecolor="white")
ax_w_hist.set_xscale("log")
ax_w_hist.xaxis.set_major_formatter(ticker.LogFormatterMathtext())
ax_w_hist.set_xlabel("Injected width (ms)")
ax_w_hist.set_ylabel("Count")
ax_w_hist.set_title("(c) Width distribution", loc="left", fontsize=9)

# ── (d) Completeness vs S/N ──────────────────────────────────────────────────
bw = 0.5 * (SNR_BINS[1] - SNR_BINS[0])
mask = n_snr > 0
ax_comp_snr.bar(snr_cen[mask] - bw * 0.5, comp_snd_snr[mask], width=bw * 0.9,
                color=C_SND, alpha=0.88, label="SND", zorder=3)
ax_comp_snr.bar(snr_cen[mask] + bw * 0.5, comp_hei_snr[mask], width=bw * 0.9,
                color=C_HEI, alpha=0.88, label="Heimdall", zorder=3)
ax_comp_snr.axhline(1.0, color="k", lw=0.6, ls="--", zorder=2)
ax_comp_snr.set_xlabel("Injected S/N")
ax_comp_snr.set_ylabel("Completeness")
ax_comp_snr.set_ylim(0, 1.18)
ax_comp_snr.set_title("(d) Completeness vs S/N", loc="left", fontsize=9)
ax_comp_snr.legend(loc="lower right", framealpha=0.85)
ax_comp_snr.grid(axis="y", lw=0.3, alpha=0.5, zorder=0)

# ── (e) Completeness vs DM ───────────────────────────────────────────────────
dm_w   = np.diff(DM_BINS)
dm_off = dm_w * 0.04
mask_dm = n_dm > 0
ax_comp_dm.bar(dm_cen[mask_dm] - dm_off[mask_dm],
               comp_snd_dm[mask_dm], width=dm_w[mask_dm] * 0.46,
               color=C_SND, alpha=0.88, label="SND", zorder=3)
ax_comp_dm.bar(dm_cen[mask_dm] + dm_off[mask_dm],
               comp_hei_dm[mask_dm], width=dm_w[mask_dm] * 0.46,
               color=C_HEI, alpha=0.88, label="Heimdall", zorder=3)
ax_comp_dm.axhline(1.0, color="k", lw=0.6, ls="--", zorder=2)
ax_comp_dm.set_xlabel("Injected DM (pc cm$^{-3}$)")
ax_comp_dm.set_ylabel("Completeness")
ax_comp_dm.set_ylim(0, 1.18)
ax_comp_dm.set_title("(e) Completeness vs DM", loc="left", fontsize=9)
ax_comp_dm.legend(loc="lower left", framealpha=0.85)
ax_comp_dm.grid(axis="y", lw=0.3, alpha=0.5, zorder=0)

# ── (f) DM recovery scatter ──────────────────────────────────────────────────
rng   = np.random.default_rng(0)
idx_s = rng.choice(len(snd_inj_dm), size=min(3000, len(snd_inj_dm)), replace=False)
idx_h = rng.choice(len(hei_inj_dm), size=min(3000, len(hei_inj_dm)), replace=False)
ax_scatter.scatter(snd_inj_dm[idx_s], snd_rec_dm[idx_s],
                   s=1.5, alpha=0.25, color=C_SND, lw=0, zorder=3)
ax_scatter.scatter(hei_inj_dm[idx_h], hei_rec_dm[idx_h],
                   s=1.5, alpha=0.25, color=C_HEI, lw=0, zorder=3)
ax_scatter.plot([0, 3000], [0, 3000], "k--", lw=0.8, zorder=4)
ax_scatter.set_xlabel("Injected DM (pc cm$^{-3}$)")
ax_scatter.set_ylabel("Recovered DM (pc cm$^{-3}$)")
ax_scatter.set_title("(f) DM recovery", loc="left", fontsize=9)
handles = [plt.Line2D([0],[0], marker="o", color="w",
                      markerfacecolor=C_SND, markersize=5, label="SND"),
           plt.Line2D([0],[0], marker="o", color="w",
                      markerfacecolor=C_HEI, markersize=5, label="Heimdall")]
ax_scatter.legend(handles=handles, loc="upper left", framealpha=0.85)

fig_path = os.path.join(args.out_dir, "fig_injection_statistics.pdf")
fig.savefig(fig_path, dpi=300, bbox_inches="tight")
print(f"\nFigure saved to {fig_path}")
