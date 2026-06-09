#!/usr/bin/env python3
"""
SND validation figure for the paper (§ Validation).

2 × 3 layout — no injection histograms (those belong in Methods):

  (a) Completeness vs injected S/N
  (b) Completeness vs injected pulse width    ← key binary-mode result
  (c) Completeness vs injected DM
  (d) Binary-mode 2D sensitivity map (S/N × width)
  (e) DM-recovery residuals vs DM (median ± IQR)
  (f) False-positive count per file (violin, per mode)

Usage:
  python scripts/paper/injection_statistics.py          \\
      [--float-dir  comparisons/delta_channel5]         \\
      [--binary-dir comparisons/binary]                 \\
      [--graded-dir comparisons/graded]                 \\
      [--out-dir scripts/paper]
"""

import sys, os, argparse, glob, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser(description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--float-dir",  default="comparisons/delta_channel5")
parser.add_argument("--binary-dir", default="comparisons/binary")
parser.add_argument("--graded-dir", default="comparisons/graded_delta")
parser.add_argument("--out-dir",    default="scripts/paper")
parser.add_argument("--no-plot",    action="store_true")
parser.add_argument("--data-dir",   default=None,
    help="Alias for --float-dir (legacy)")
args = parser.parse_args()
if args.data_dir:
    args.float_dir = args.data_dir

# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_mode(data_dir, snd_key):
    """
    Load all comparison.json files in data_dir.

    Returns dict with:
      inj_dm, inj_snr, inj_width  — per-injection (all, TP + MI)
      detected                    — bool array (True = detected by SND)
      tp_inj_dm, tp_dm_err        — per-TP DM residual arrays
      fp_per_file                 — FP count list (one per file)
      heim_detected               — bool array, Heimdall
      heim_tp_inj_dm, heim_tp_dm_err
      heim_fp_per_file
      n_files
    """
    paths = sorted(glob.glob(os.path.join(data_dir, "*/comparison.json")))
    if not paths:
        return None

    inj_dm_l, inj_snr_l, inj_w_l, det_l = [], [], [], []
    tp_idm_l, tp_derr_l = [], []
    fp_l = []
    h_det_l, h_tp_idm_l, h_tp_derr_l, h_fp_l = [], [], [], []

    for path in paths:
        with open(path) as f:
            d = json.load(f)
        snd  = d[snd_key]
        heim = d["heimdall"]

        for r in snd["true_positives"]:
            inj_dm_l.append(r["inj_dm"]); inj_snr_l.append(r["inj_snr"])
            inj_w_l.append(r["inj_width_ms"]); det_l.append(True)
            tp_idm_l.append(r["inj_dm"]); tp_derr_l.append(r["dm_err_pct"])
        for r in snd["missed_injections"]:
            inj_dm_l.append(r["dm"]); inj_snr_l.append(r["snr"])
            inj_w_l.append(r["width_ms"]); det_l.append(False)
        fp_l.append(snd["fp_count"])

        for r in heim["true_positives"]:
            h_det_l.append(True)
            h_tp_idm_l.append(r["inj_dm"]); h_tp_derr_l.append(r["dm_err_pct"])
        for _ in heim["missed_injections"]:
            h_det_l.append(False)
        h_fp_l.append(heim["fp_count"])

    return dict(
        inj_dm=np.array(inj_dm_l), inj_snr=np.array(inj_snr_l),
        inj_width=np.array(inj_w_l), detected=np.array(det_l),
        tp_inj_dm=np.array(tp_idm_l), tp_dm_err=np.array(tp_derr_l),
        fp_per_file=fp_l,
        heim_detected=np.array(h_det_l),
        heim_tp_inj_dm=np.array(h_tp_idm_l),
        heim_tp_dm_err=np.array(h_tp_derr_l),
        heim_fp_per_file=h_fp_l,
        n_files=len(paths),
    )


print("Loading float …",  flush=True)
m_float  = load_mode(args.float_dir,  "sdg")
print("Loading binary …", flush=True)
m_binary = load_mode(args.binary_dir, "snd")
print("Loading graded …", flush=True)
m_graded = (load_mode(args.graded_dir, "snd")
            if os.path.isdir(args.graded_dir) else None)

if m_float  is None: sys.exit(f"No comparison.json under {args.float_dir!r}")
if m_binary is None: sys.exit(f"No comparison.json under {args.binary_dir!r}")

# graded_ok = (m_graded is not None and
#              m_graded["n_files"] >= 0.5 * m_float["n_files"])
graded_ok = m_graded is not None
print(f"Graded: {m_graded['n_files'] if m_graded else 0} / {m_float['n_files']} files"
      f"  ({'ok' if graded_ok else 'pending'})")

# ─────────────────────────────────────────────────────────────────────────────
# Bin definitions
# ─────────────────────────────────────────────────────────────────────────────

SNR_BINS   = np.array([3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13])
DM_BINS    = np.logspace(np.log10(20), np.log10(3000), 12)
WIDTH_BINS = np.logspace(np.log10(0.4), np.log10(150), 12)

BAND_DMS   = [289, 578, 1157, 2313]
BAND_NAMES = ["S1", "S2", "S4", "S8", "S16"]
BAND_LIMS  = [20, 289, 578, 1157, 2313, 3000]

SNR_BINS_2D   = np.array([3, 5, 7, 9, 11, 13])
WIDTH_BINS_2D = np.logspace(np.log10(0.4), np.log10(150), 8)

DM_BINS_RES = np.logspace(np.log10(20), np.log10(3000), 9)

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def binned_comp(values, detected, bins):
    n_tot = np.histogram(values, bins=bins)[0].astype(float)
    n_det = np.histogram(values[detected], bins=bins)[0].astype(float)
    comp  = np.where(n_tot > 0, n_det / n_tot, np.nan)
    err   = np.where(n_tot > 0,
                     np.sqrt(comp * (1 - comp) / np.maximum(n_tot, 1)), np.nan)
    cen   = 0.5 * (bins[:-1] + bins[1:])
    return cen, comp, err, n_tot


def binned_comp_2d(snr, width, detected, snr_bins, w_bins):
    n_tot = np.histogram2d(snr, width, bins=[snr_bins, w_bins])[0].astype(float)
    n_det = np.histogram2d(snr[detected], width[detected],
                            bins=[snr_bins, w_bins])[0].astype(float)
    comp = np.where(n_tot > 0, n_det / n_tot, np.nan)
    return comp, n_tot


def residual_profile(inj_dm, dm_err, bins):
    med, lo, hi = [], [], []
    for i in range(len(bins) - 1):
        v = dm_err[(inj_dm >= bins[i]) & (inj_dm < bins[i + 1])]
        if len(v) >= 3:
            med.append(np.median(v))
            lo.append(np.percentile(v, 16))   # ≈ −1σ
            hi.append(np.percentile(v, 84))   # ≈ +1σ
        else:
            med.append(np.nan); lo.append(np.nan); hi.append(np.nan)
    cen = 0.5 * (bins[:-1] + bins[1:])
    return cen, np.array(med), np.array(lo), np.array(hi)

# ─────────────────────────────────────────────────────────────────────────────
# Console summary
# ─────────────────────────────────────────────────────────────────────────────

for label, m in [("Float", m_float), ("Binary", m_binary), ("Graded", m_graded)]:
    if m is None:
        print(f"\n{label}: no data"); continue
    n = len(m["inj_dm"]); nd = int(m["detected"].sum())
    print(f"\n{label} ({m['n_files']} files): {nd}/{n} = {100*nd/n:.2f}%  "
          f"FP/file  mean={np.mean(m['fp_per_file']):.1f}  "
          f"median={np.median(m['fp_per_file']):.0f}")

if args.no_plot:
    sys.exit(0)

# ─────────────────────────────────────────────────────────────────────────────
# matplotlib setup
# ─────────────────────────────────────────────────────────────────────────────

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
except ImportError:
    print("matplotlib not available."); sys.exit(0)

matplotlib.rcParams.update({
    "font.family": "serif", "font.size": 9,
    "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.7, "lines.linewidth": 1.2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
})

C_FLOAT    = "#5b8db8"
C_BINARY   = "#e07b54"
C_GRADED   = "#68b05a"
C_HEIMDALL = "#7a7a7a"
LW, MS     = 1.3, 3.5

# ─────────────────────────────────────────────────────────────────────────────
# Compute all quantities
# ─────────────────────────────────────────────────────────────────────────────

snr_cen, comp_f_snr, err_f_snr, _ = binned_comp(m_float["inj_snr"],  m_float["detected"],       SNR_BINS)
_,       comp_b_snr, err_b_snr, _ = binned_comp(m_binary["inj_snr"], m_binary["detected"],      SNR_BINS)
_,       comp_h_snr, err_h_snr, _ = binned_comp(m_float["inj_snr"],  m_float["heim_detected"],  SNR_BINS)

w_cen,  comp_f_w,  err_f_w,  _ = binned_comp(m_float["inj_width"],  m_float["detected"],       WIDTH_BINS)
_,      comp_b_w,  err_b_w,  _ = binned_comp(m_binary["inj_width"], m_binary["detected"],      WIDTH_BINS)
_,      comp_h_w,  err_h_w,  _ = binned_comp(m_float["inj_width"],  m_float["heim_detected"],  WIDTH_BINS)

dm_cen, comp_f_dm, err_f_dm, _ = binned_comp(m_float["inj_dm"],  m_float["detected"],       DM_BINS)
_,      comp_b_dm, err_b_dm, _ = binned_comp(m_binary["inj_dm"], m_binary["detected"],      DM_BINS)
_,      comp_h_dm, err_h_dm, _ = binned_comp(m_float["inj_dm"],  m_float["heim_detected"],  DM_BINS)

if graded_ok:
    _, comp_g_snr, err_g_snr, _ = binned_comp(m_graded["inj_snr"],   m_graded["detected"], SNR_BINS)
    _, comp_g_w,   err_g_w,   _ = binned_comp(m_graded["inj_width"],  m_graded["detected"], WIDTH_BINS)
    _, comp_g_dm,  err_g_dm,  _ = binned_comp(m_graded["inj_dm"],     m_graded["detected"], DM_BINS)

comp_2d, n_2d = binned_comp_2d(
    m_binary["inj_snr"], m_binary["inj_width"],
    m_binary["detected"], SNR_BINS_2D, WIDTH_BINS_2D)

dr_cen, med_f, lo_f, hi_f = residual_profile(
    m_float["tp_inj_dm"],  m_float["tp_dm_err"],  DM_BINS_RES)
_,      med_b, lo_b, hi_b = residual_profile(
    m_binary["tp_inj_dm"], m_binary["tp_dm_err"], DM_BINS_RES)
if graded_ok:
    _, med_g, lo_g, hi_g = residual_profile(
        m_graded["tp_inj_dm"], m_graded["tp_dm_err"], DM_BINS_RES)

fp_groups = [
    ("Heimdall", m_float["heim_fp_per_file"], C_HEIMDALL),
    ("float",    m_float["fp_per_file"],       C_FLOAT),
    ("binary",   m_binary["fp_per_file"],      C_BINARY),
]
if graded_ok:
    fp_groups.insert(2, ("graded", m_graded["fp_per_file"], C_GRADED))

# ─────────────────────────────────────────────────────────────────────────────
# Figure
# ─────────────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 3, figsize=(7.1, 5.0), constrained_layout=True)
ax_snr, ax_w, ax_dm, ax_hmap, ax_res, ax_fp = axes.flat


def _comp_axes(ax, xlabel, title, xlog=False):
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Completeness")
    ax.set_ylim(-0.04, 1.13)
    ax.axhline(1.0, color="k", lw=0.6, ls=":", alpha=0.45, zorder=1)
    ax.set_title(title, loc="left", fontsize=9)
    if xlog:
        ax.set_xscale("log")
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.1))
    ax.grid(axis="y", lw=0.3, alpha=0.35, zorder=0)


def _plot_mode(ax, x, comp, err, color, marker, label):
    valid = ~np.isnan(comp)
    ax.errorbar(x[valid], comp[valid], yerr=err[valid],
                fmt=f"{marker}-", color=color, lw=LW, ms=MS,
                capsize=2, capthick=0.7, elinewidth=0.7, label=label, zorder=3)
    ax.fill_between(x[valid],
                    np.clip(comp[valid] - err[valid], 0, 1),
                    np.clip(comp[valid] + err[valid], 0, 1),
                    color=color, alpha=0.15, zorder=2)


def _band_lines(ax):
    for x in BAND_DMS:
        ax.axvline(x, color="grey", lw=0.6, ls=":", alpha=0.55, zorder=0)


# ── (a) Completeness vs S/N ────────────────────────────────────────────────

_plot_mode(ax_snr, snr_cen, comp_h_snr, err_h_snr, C_HEIMDALL, "D", "Heimdall")
_plot_mode(ax_snr, snr_cen, comp_f_snr, err_f_snr, C_FLOAT,    "o", "SND float")
if graded_ok:
    _plot_mode(ax_snr, snr_cen, comp_g_snr, err_g_snr, C_GRADED, "^", "SND graded")
_plot_mode(ax_snr, snr_cen, comp_b_snr, err_b_snr, C_BINARY,   "s", "SND binary")

_comp_axes(ax_snr, "Injected S/N", "(a) Completeness vs S/N")
ax_snr.set_xlim(3, 13)
ax_snr.legend(loc="lower right", framealpha=0.88)


# ── (b) Completeness vs pulse width ────────────────────────────────────────

_plot_mode(ax_w, w_cen, comp_h_w, err_h_w, C_HEIMDALL, "D", "Heimdall")
_plot_mode(ax_w, w_cen, comp_f_w, err_f_w, C_FLOAT,    "o", "SND float")
if graded_ok:
    _plot_mode(ax_w, w_cen, comp_g_w, err_g_w, C_GRADED, "^", "SND graded")
_plot_mode(ax_w, w_cen, comp_b_w, err_b_w, C_BINARY,   "s", "SND binary")

ax_w.axvline(16, color="#999", lw=0.9, ls="--", alpha=0.7, zorder=0)
ax_w.text(18, 0.03, "encoder\nfloor", color="#777",
          fontsize=6.5, va="bottom", ha="left")

_comp_axes(ax_w, "Injected width (ms)", "(b) Completeness vs width", xlog=True)
ax_w.set_xlim(0.4, 150)
ax_w.xaxis.set_major_formatter(ticker.LogFormatterMathtext())


# ── (c) Completeness vs DM ─────────────────────────────────────────────────

_plot_mode(ax_dm, dm_cen, comp_h_dm, err_h_dm, C_HEIMDALL, "D", "Heimdall")
_plot_mode(ax_dm, dm_cen, comp_f_dm, err_f_dm, C_FLOAT,    "o", "SND float")
if graded_ok:
    _plot_mode(ax_dm, dm_cen, comp_g_dm, err_g_dm, C_GRADED, "^", "SND graded")
_plot_mode(ax_dm, dm_cen, comp_b_dm, err_b_dm, C_BINARY,   "s", "SND binary")

_band_lines(ax_dm)
_comp_axes(ax_dm, r"Injected DM (pc cm$^{-3}$)", "(c) Completeness vs DM", xlog=True)
ax_dm.set_xlim(20, 3000)
ax_dm.xaxis.set_major_formatter(ticker.LogFormatterMathtext())


# ── (d) Binary 2D sensitivity map ──────────────────────────────────────────
# comp_2d[i,j] = completeness in S/N bin i, width bin j
# pcolormesh(x_edges, y_edges, C): C shape (ny, nx) = (n_snr, n_width) ✓

cmap = plt.cm.RdYlGn
cmap.set_bad("#d4d4d4")
masked = np.ma.masked_invalid(comp_2d)

im = ax_hmap.pcolormesh(WIDTH_BINS_2D, SNR_BINS_2D, masked,
                         cmap=cmap, vmin=0, vmax=1, rasterized=True)
cb = fig.colorbar(im, ax=ax_hmap, label="Completeness",
                  fraction=0.07, pad=0.03, ticks=[0, 0.25, 0.5, 0.75, 1.0])
cb.ax.tick_params(labelsize=7)

for i in range(len(SNR_BINS_2D) - 1):
    for j in range(len(WIDTH_BINS_2D) - 1):
        n   = int(n_2d[i, j])
        c   = comp_2d[i, j]
        xc  = np.sqrt(WIDTH_BINS_2D[j] * WIDTH_BINS_2D[j + 1])
        yc  = 0.5 * (SNR_BINS_2D[i] + SNR_BINS_2D[i + 1])
        txt = f"{c:.0%}" if (n > 0 and not np.isnan(c)) else ("—" if n == 0 else "?")
        col = "k" if (np.isnan(c) or 0.25 < c < 0.78) else "w"
        ax_hmap.text(xc, yc, txt, ha="center", va="center",
                     fontsize=5.5, color=col, fontweight="bold")

ax_hmap.axvline(16, color="w", lw=1.0, ls="--", alpha=0.7)
# encoder-floor label lives in panel (b) — omit here to avoid crowding

ax_hmap.set_xscale("log")
ax_hmap.set_xlabel("Injected width (ms)")
ax_hmap.set_ylabel("Injected S/N")
ax_hmap.set_title("(d) Binary: S/N × width sensitivity", loc="left", fontsize=9)
ax_hmap.xaxis.set_major_formatter(ticker.LogFormatterMathtext())
ax_hmap.set_xlim(WIDTH_BINS_2D[0], WIDTH_BINS_2D[-1])
ax_hmap.set_ylim(SNR_BINS_2D[0],   SNR_BINS_2D[-1])


# ── (e) DM recovery residuals ──────────────────────────────────────────────

res_modes = [
    (med_f, lo_f, hi_f, C_FLOAT,  "float",  "o"),
    (med_b, lo_b, hi_b, C_BINARY, "binary", "s"),
]
if graded_ok:
    res_modes.insert(1, (med_g, lo_g, hi_g, C_GRADED, "graded", "^"))

for med, lo, hi, col, lbl, mk in res_modes:
    valid = ~np.isnan(med)
    ax_res.plot(dr_cen[valid], med[valid], f"{mk}-",
                color=col, lw=LW, ms=MS, label=lbl, zorder=3)
    ax_res.fill_between(dr_cen[valid], lo[valid], hi[valid],
                        color=col, alpha=0.15, zorder=2)

ax_res.axhline(0, color="k", lw=0.6, ls="--", alpha=0.4, zorder=1)
for x in BAND_DMS:
    ax_res.axvline(x, color="grey", lw=0.6, ls=":", alpha=0.5, zorder=0)

ax_res.set_xscale("log")
ax_res.set_xlabel(r"Injected DM (pc cm$^{-3}$)")
ax_res.set_ylabel(r"$\Delta$DM / DM (%)")
ax_res.set_title("(e) DM recovery accuracy", loc="left", fontsize=9)
ax_res.xaxis.set_major_formatter(ticker.LogFormatterMathtext())
ax_res.set_xlim(20, 3000)
ax_res.set_ylim(-5, 5)
ax_res.yaxis.set_major_locator(ticker.MultipleLocator(1))
ax_res.yaxis.set_minor_locator(ticker.MultipleLocator(0.5))
ax_res.legend(fontsize=7.5, loc="upper right")
ax_res.grid(lw=0.3, alpha=0.35)


# ── (f) FP count per file ──────────────────────────────────────────────────

names  = [g[0] for g in fp_groups]
data   = [g[1] for g in fp_groups]
colors = [g[2] for g in fp_groups]
pos    = list(range(len(fp_groups)))

# Boxplot on log scale — violins distort badly once y-range spans >10×
bp = ax_fp.boxplot(data, positions=pos, widths=0.5, patch_artist=True,
                   showfliers=False,
                   medianprops=dict(color="k", lw=1.3),
                   boxprops=dict(lw=0.7),
                   whiskerprops=dict(lw=0.7, ls="--"),
                   capprops=dict(lw=0.7))
for patch, col in zip(bp["boxes"], colors):
    patch.set_facecolor(col); patch.set_alpha(0.65)

# jittered individual file points
rng = np.random.default_rng(42)
for i, (d, col) in enumerate(zip(data, colors)):
    jit = rng.uniform(-0.18, 0.18, size=len(d))
    ax_fp.scatter(np.full(len(d), i) + jit, d,
                  color=col, alpha=0.22, s=3, zorder=3, lw=0)

ax_fp.set_yscale("log")
ax_fp.set_xticks(pos)
ax_fp.set_xticklabels(names, fontsize=8)
ax_fp.set_ylabel("False positives per file")
ax_fp.set_title("(f) False-positive rate", loc="left", fontsize=9)
ax_fp.yaxis.set_major_formatter(ticker.ScalarFormatter())
ax_fp.grid(axis="y", lw=0.3, alpha=0.35, which="both")

# ─────────────────────────────────────────────────────────────────────────────
# Save
# ─────────────────────────────────────────────────────────────────────────────

os.makedirs(args.out_dir, exist_ok=True)
out_path = os.path.join(args.out_dir, "fig_injection_statistics.pdf")
fig.savefig(out_path, dpi=300)
print(f"\nFigure → {out_path}")
