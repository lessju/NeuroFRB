"""Aggregate per-file comparison JSONs and produce global statistical plots.

Walks a batch_run_pipeline output directory for comparison.json files produced
by compare_pipelines.py, pools all true-positive / false-positive / missed data,
and generates:
  global_comparison.json    — aggregated metrics for both pipelines
  global_comparison.png     — 3x3 completeness + residuals + FP summary
  global_distributions.png  — comprehensive detection distributions and 2D maps

Panels in global_comparison.png:
  1. Completeness vs injected SNR (binned)
  2. Completeness vs DM (binned)
  3. Completeness vs pulse width (binned)
  4. DM residual distribution (recovered − true, %)
  5. Time residual distribution (recovered − true, ms)
  6. False-positive count per file
  7. SNR recovery (detected SNR vs injected SNR)
  8. 2D completeness heatmap (DM × injected SNR)
  9. FP pulse-width distribution

Panels in global_distributions.png:
  Row 1 — 1D detection distributions (all detections per pipeline):
    SNR, DM, pulse width, SNR split by TP/FP
  Row 2 — 2D joint distributions (TPs only):
    DM vs SNR, pulse width vs DM, pulse width vs SNR
  Row 3 — Completeness surfaces and FP anatomy:
    Completeness vs width, FP DM distribution, FP pulse-width vs DM scatter

Usage:
    python scripts/aggregate_comparisons.py <batch_output_dir> [options]
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_COLORS = {"snd": "tab:green", "heimdall": "tab:red"}
_LABELS = {"snd": "SND", "heimdall": "Heimdall"}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _collect(out_root: Path) -> tuple[list, list]:
    """Return (sdg_records, heim_records) where each record is one comparison.json."""
    sdg_all, heim_all = [], []
    for cmp_json in sorted(out_root.rglob("comparison.json")):
        with open(cmp_json) as fh:
            data = json.load(fh)
        if data.get("snd"):
            sdg_all.append(data["snd"] | {"_subdir": data["subdir"],
                                           "_n_inj": data["n_injections"]})
        if data.get("heimdall"):
            heim_all.append(data["heimdall"] | {"_subdir": data["subdir"],
                                                 "_n_inj": data["n_injections"]})
    return sdg_all, heim_all


def _pool_tps(records: list) -> list:
    return [tp for r in records for tp in r["true_positives"]]


def _pool_missed(records: list) -> list:
    return [m for r in records for m in r["missed_injections"]]


def _pool_fps(records: list) -> list:
    return [fp for r in records for fp in r["false_positives"]]


# ---------------------------------------------------------------------------
# Binned completeness helpers
# ---------------------------------------------------------------------------

def _completeness_vs_x(tps: list, missed: list, key_tp: str, key_missed: str,
                        bins: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute binned completeness.

    Returns (bin_centres, completeness, n_injections_per_bin).
    """
    tp_vals = np.array([tp[key_tp] for tp in tps])
    ms_vals = np.array([m[key_missed] for m in missed])
    all_vals = np.concatenate([tp_vals, ms_vals])

    n_det, _ = np.histogram(tp_vals, bins=bins)
    n_tot, _ = np.histogram(all_vals, bins=bins)
    completeness = np.where(n_tot > 0, n_det / n_tot, np.nan)
    centres = 0.5 * (bins[:-1] + bins[1:])
    return centres, completeness, n_tot


def _completeness_2d(tps: list, missed: list,
                     dm_bins: np.ndarray, snr_bins: np.ndarray,
                     ) -> np.ndarray:
    """2D completeness map [len(snr_bins)-1, len(dm_bins)-1]."""
    tp_dm  = np.array([tp["inj_dm"]  for tp in tps])
    tp_snr = np.array([tp["inj_snr"] for tp in tps])
    ms_dm  = np.array([m["dm"]  for m in missed])
    ms_snr = np.array([m["snr"] for m in missed])

    all_dm  = np.concatenate([tp_dm,  ms_dm])
    all_snr = np.concatenate([tp_snr, ms_snr])

    n_det, _, _ = np.histogram2d(tp_snr, tp_dm, bins=[snr_bins, dm_bins])
    n_tot, _, _ = np.histogram2d(all_snr, all_dm, bins=[snr_bins, dm_bins])
    with np.errstate(invalid="ignore"):
        comp = np.where(n_tot > 0, n_det / n_tot, np.nan)
    return comp


# ---------------------------------------------------------------------------
# Figure 1: global_comparison.png  (3×3)
# ---------------------------------------------------------------------------

def _plot_global(sdg_records: list, heim_records: list, out_png: Path) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(16, 13))
    fig.suptitle("SND vs Heimdall — global comparison", fontsize=13)

    pipelines = [("snd", sdg_records), ("heimdall", heim_records)]

    # ---- (0,0) Completeness vs injected SNR ----
    ax = axes[0, 0]
    snr_bins = np.linspace(0, 20, 15)
    for pipe, records in pipelines:
        if not records:
            continue
        tps = _pool_tps(records)
        missed = _pool_missed(records)
        centres, comp, n_tot = _completeness_vs_x(tps, missed, "inj_snr", "snr", snr_bins)
        valid = n_tot > 0
        ax.plot(centres[valid], comp[valid], "o-", color=_COLORS[pipe],
                label=_LABELS[pipe], lw=1.5, ms=5)
    ax.set_xlabel("Injected S/N")
    ax.set_ylabel("Completeness")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Completeness vs injected SNR")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # ---- (0,1) Completeness vs DM ----
    ax = axes[0, 1]
    dm_bins = np.logspace(1, np.log10(3000), 16)
    for pipe, records in pipelines:
        if not records:
            continue
        tps = _pool_tps(records)
        missed = _pool_missed(records)
        centres, comp, n_tot = _completeness_vs_x(tps, missed, "inj_dm", "dm", dm_bins)
        valid = n_tot > 0
        ax.plot(centres[valid], comp[valid], "o-", color=_COLORS[pipe],
                label=_LABELS[pipe], lw=1.5, ms=5)
    ax.set_xscale("log")
    ax.set_xlabel("Injected DM (pc/cm³)")
    ax.set_ylabel("Completeness")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Completeness vs DM")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")

    # ---- (0,2) Completeness vs injected pulse width ----
    ax = axes[0, 2]
    width_bins = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048])
    for pipe, records in pipelines:
        if not records:
            continue
        tps = _pool_tps(records)
        missed = _pool_missed(records)
        # Use injected width in ms converted to "approximate" samples bucket;
        # the injection CSV stores width_ms so we plot vs that directly.
        tp_w  = np.array([tp.get("inj_width_ms", 0) for tp in tps])
        ms_w  = np.array([m.get("width_ms", 0) for m in missed])
        w_bins = np.linspace(0, max(tp_w.max() if len(tp_w) else 1,
                                    ms_w.max() if len(ms_w) else 1) * 1.05, 14)
        centres, comp, n_tot = _completeness_vs_x(
            tps, missed, "inj_width_ms", "width_ms", w_bins,
        )
        valid = n_tot > 0
        ax.plot(centres[valid], comp[valid], "o-", color=_COLORS[pipe],
                label=_LABELS[pipe], lw=1.5, ms=5)
    ax.set_xlabel("Injected pulse width (ms)")
    ax.set_ylabel("Completeness")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Completeness vs injected width")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # ---- (1,0) DM residual distribution ----
    ax = axes[1, 0]
    for pipe, records in pipelines:
        if not records:
            continue
        dm_errs = [tp["dm_err_pct"] for tp in _pool_tps(records)]
        if dm_errs:
            ax.hist(dm_errs, bins=40, alpha=0.5, color=_COLORS[pipe],
                    label=f"{_LABELS[pipe]} (n={len(dm_errs)})", density=True)
    ax.axvline(0, color="k", lw=0.8, ls="--")
    ax.set_xlabel("DM error (% of injected DM)")
    ax.set_ylabel("Density")
    ax.set_title("DM recovery residuals (TPs only)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # ---- (1,1) Time residual distribution ----
    ax = axes[1, 1]
    for pipe, records in pipelines:
        if not records:
            continue
        t_errs = [tp["time_err_ms"] for tp in _pool_tps(records)]
        if t_errs:
            ax.hist(t_errs, bins=40, alpha=0.5, color=_COLORS[pipe],
                    label=f"{_LABELS[pipe]} (n={len(t_errs)})", density=True)
    ax.axvline(0, color="k", lw=0.8, ls="--")
    ax.set_xlabel("Time error (ms)")
    ax.set_ylabel("Density")
    ax.set_title("Time recovery residuals (TPs only)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # ---- (1,2) FP count per file ----
    ax = axes[1, 2]
    for pipe, records in pipelines:
        if not records:
            continue
        fp_counts = [r["fp_count"] for r in records]
        ax.hist(fp_counts, bins=20, alpha=0.5, color=_COLORS[pipe],
                label=f"{_LABELS[pipe]} median={np.median(fp_counts):.0f}")
    ax.set_xlabel("False positives per file")
    ax.set_ylabel("Number of files")
    ax.set_title("FP count distribution")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # ---- (2,0) SNR recovery scatter ----
    ax = axes[2, 0]
    for pipe, records in pipelines:
        if not records:
            continue
        tps = _pool_tps(records)
        if tps:
            ax.scatter(
                [tp["inj_snr"] for tp in tps],
                [tp["cand_snr"] for tp in tps],
                alpha=0.3, s=12, color=_COLORS[pipe], label=_LABELS[pipe],
            )
    xlim = ax.get_xlim()
    ax.plot(xlim, xlim, "k--", alpha=0.3, lw=1)
    ax.set_xlabel("Injected S/N")
    ax.set_ylabel("Detected S/N")
    ax.set_title("SNR recovery (TPs only)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # ---- (2,1) 2D completeness heatmap (DM × injected SNR) ----
    ax = axes[2, 1]
    dm_bins_2d  = np.logspace(np.log10(10), np.log10(3000), 9)
    snr_bins_2d = np.linspace(0, 20, 9)

    all_tps   = _pool_tps(sdg_records)
    all_missed = _pool_missed(sdg_records)
    all_tps_h  = _pool_tps(heim_records)
    all_missed_h = _pool_missed(heim_records)

    # Show SND on upper triangle and Heimdall on lower (or just pick the
    # more informative one — use SND; mark title accordingly)
    if sdg_records:
        comp2d = _completeness_2d(all_tps, all_missed, dm_bins_2d, snr_bins_2d)
        im = ax.imshow(
            comp2d, origin="lower", aspect="auto", cmap="RdYlGn",
            vmin=0, vmax=1,
            extent=[0, len(dm_bins_2d) - 1, 0, len(snr_bins_2d) - 1],
        )
        plt.colorbar(im, ax=ax, label="Completeness")
        ax.set_xticks(np.arange(len(dm_bins_2d) - 1) + 0.5)
        ax.set_xticklabels([f"{v:.0f}" for v in 0.5*(dm_bins_2d[:-1]+dm_bins_2d[1:])],
                           rotation=45, ha="right", fontsize=7)
        ax.set_yticks(np.arange(len(snr_bins_2d) - 1) + 0.5)
        ax.set_yticklabels([f"{v:.1f}" for v in 0.5*(snr_bins_2d[:-1]+snr_bins_2d[1:])],
                           fontsize=7)
    ax.set_xlabel("DM bin centre (pc/cm³)")
    ax.set_ylabel("Injected S/N bin centre")
    ax.set_title("SND 2D completeness (DM × SNR)")
    ax.grid(False)

    # ---- (2,2) Detected pulse-width distribution (TPs, by pipeline) ----
    ax = axes[2, 2]
    for pipe, records in pipelines:
        if not records:
            continue
        tps = _pool_tps(records)
        widths = [tp.get("cand_pulse_width_samples", 0) for tp in tps]
        widths = [w for w in widths if w > 0]
        if widths:
            ax.hist(widths, bins=30, alpha=0.5, color=_COLORS[pipe],
                    label=f"{_LABELS[pipe]} (n={len(widths)})", density=True)
    ax.set_xlabel("Detected pulse width (samples)")
    ax.set_ylabel("Density")
    ax.set_title("Detected pulse-width distribution (TPs)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"Summary plot saved to {out_png}")


# ---------------------------------------------------------------------------
# Figure 2: global_distributions.png  (3×3)
# ---------------------------------------------------------------------------

def _plot_distributions(sdg_records: list, heim_records: list, out_png: Path) -> None:
    """Comprehensive 3×3 figure showing detection distributions and 2D joint plots."""
    fig, axes = plt.subplots(3, 3, figsize=(16, 13))
    fig.suptitle("SND vs Heimdall — detection distributions", fontsize=13)

    pipelines = [("snd", sdg_records), ("heimdall", heim_records)]

    def _get(lst, key, default=0):
        return [item.get(key, default) for item in lst]

    # =========================================================================
    # Row 0 — 1D marginal distributions for ALL detections (TPs + FPs stacked)
    # =========================================================================

    # ---- (0,0) SNR distribution (TP vs FP stacked) ----
    ax = axes[0, 0]
    for pipe, records in pipelines:
        if not records:
            continue
        tps = _pool_tps(records)
        fps = _pool_fps(records)
        tp_snrs = _get(tps, "cand_snr")
        fp_snrs = _get(fps, "snr")
        bins = np.linspace(
            min(min(tp_snrs, default=0), min(fp_snrs, default=0)),
            max(max(tp_snrs, default=20), max(fp_snrs, default=20)) * 1.05,
            30,
        )
        col = _COLORS[pipe]
        label = _LABELS[pipe]
        ax.hist(tp_snrs, bins=bins, alpha=0.6, color=col, label=f"{label} TP")
        ax.hist(fp_snrs, bins=bins, alpha=0.3, color=col, histtype="stepfilled",
                linestyle="--", label=f"{label} FP")
    ax.set_xlabel("Candidate S/N")
    ax.set_ylabel("Count")
    ax.set_title("Detected SNR distribution")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)

    # ---- (0,1) DM distribution ----
    ax = axes[0, 1]
    for pipe, records in pipelines:
        if not records:
            continue
        tps = _pool_tps(records)
        fps = _pool_fps(records)
        tp_dms = _get(tps, "cand_dm")
        fp_dms = _get(fps, "dm")
        all_dms = tp_dms + fp_dms
        if not all_dms:
            continue
        bins = np.logspace(np.log10(max(1, min(all_dms))),
                           np.log10(max(all_dms) * 1.05), 25)
        col = _COLORS[pipe]
        label = _LABELS[pipe]
        ax.hist(tp_dms, bins=bins, alpha=0.6, color=col, label=f"{label} TP")
        ax.hist(fp_dms, bins=bins, alpha=0.3, color=col, histtype="stepfilled",
                linestyle="--", label=f"{label} FP")
    ax.set_xscale("log")
    ax.set_xlabel("Candidate DM (pc/cm³)")
    ax.set_ylabel("Count")
    ax.set_title("Detected DM distribution")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3, which="both")

    # ---- (0,2) Pulse-width distribution ----
    ax = axes[0, 2]
    for pipe, records in pipelines:
        if not records:
            continue
        tps = _pool_tps(records)
        fps = _pool_fps(records)
        tp_w = [w for w in _get(tps, "cand_pulse_width_samples") if w > 0]
        fp_w = [w for w in _get(fps, "pulse_width_samples") if w > 0]
        all_w = tp_w + fp_w
        if not all_w:
            continue
        bins = np.logspace(0, np.log10(max(all_w) * 1.1), 20)
        col = _COLORS[pipe]
        label = _LABELS[pipe]
        ax.hist(tp_w, bins=bins, alpha=0.6, color=col, label=f"{label} TP")
        ax.hist(fp_w, bins=bins, alpha=0.3, color=col, histtype="stepfilled",
                linestyle="--", label=f"{label} FP")
    ax.set_xscale("log")
    ax.set_xlabel("Pulse width (samples)")
    ax.set_ylabel("Count")
    ax.set_title("Detected pulse-width distribution")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3, which="both")

    # =========================================================================
    # Row 1 — 2D joint distributions (TPs only)
    # =========================================================================

    # ---- (1,0) DM vs SNR ----
    ax = axes[1, 0]
    for pipe, records in pipelines:
        if not records:
            continue
        tps = _pool_tps(records)
        fps = _pool_fps(records)
        col = _COLORS[pipe]
        label = _LABELS[pipe]
        if tps:
            ax.scatter(_get(tps, "cand_dm"), _get(tps, "cand_snr"),
                       s=10, alpha=0.5, color=col, label=f"{label} TP")
        if fps:
            ax.scatter(_get(fps, "dm"), _get(fps, "snr"),
                       s=8, alpha=0.2, color=col, marker="x",
                       label=f"{label} FP")
    ax.set_xscale("log")
    ax.set_xlabel("DM (pc/cm³)")
    ax.set_ylabel("S/N")
    ax.set_title("DM vs SNR (TPs filled, FPs ×)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3, which="both")

    # ---- (1,1) Pulse width vs DM ----
    ax = axes[1, 1]
    for pipe, records in pipelines:
        if not records:
            continue
        tps = _pool_tps(records)
        fps = _pool_fps(records)
        col = _COLORS[pipe]
        label = _LABELS[pipe]
        if tps:
            tp_w = [w for w in _get(tps, "cand_pulse_width_samples") if w > 0]
            tp_dm = [tp["cand_dm"] for tp in tps
                     if tp.get("cand_pulse_width_samples", 0) > 0]
            if tp_w:
                ax.scatter(tp_dm, tp_w, s=10, alpha=0.5, color=col,
                           label=f"{label} TP")
        if fps:
            fp_w = [w for w in _get(fps, "pulse_width_samples") if w > 0]
            fp_dm = [fp["dm"] for fp in fps
                     if fp.get("pulse_width_samples", 0) > 0]
            if fp_w:
                ax.scatter(fp_dm, fp_w, s=8, alpha=0.2, color=col, marker="x",
                           label=f"{label} FP")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("DM (pc/cm³)")
    ax.set_ylabel("Pulse width (samples)")
    ax.set_title("Pulse width vs DM")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3, which="both")

    # ---- (1,2) Pulse width vs SNR ----
    ax = axes[1, 2]
    for pipe, records in pipelines:
        if not records:
            continue
        tps = _pool_tps(records)
        fps = _pool_fps(records)
        col = _COLORS[pipe]
        label = _LABELS[pipe]
        if tps:
            tp_w = [w for w in _get(tps, "cand_pulse_width_samples") if w > 0]
            tp_snr = [tp["cand_snr"] for tp in tps
                      if tp.get("cand_pulse_width_samples", 0) > 0]
            if tp_w:
                ax.scatter(tp_snr, tp_w, s=10, alpha=0.5, color=col,
                           label=f"{label} TP")
        if fps:
            fp_w = [w for w in _get(fps, "pulse_width_samples") if w > 0]
            fp_snr = [fp["snr"] for fp in fps
                      if fp.get("pulse_width_samples", 0) > 0]
            if fp_w:
                ax.scatter(fp_snr, fp_w, s=8, alpha=0.2, color=col, marker="x",
                           label=f"{label} FP")
    ax.set_yscale("log")
    ax.set_xlabel("S/N")
    ax.set_ylabel("Pulse width (samples)")
    ax.set_title("Pulse width vs SNR")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3, which="both")

    # =========================================================================
    # Row 2 — Completeness surfaces and FP anatomy
    # =========================================================================

    # ---- (2,0) Completeness vs detected pulse width ----
    ax = axes[2, 0]
    for pipe, records in pipelines:
        if not records:
            continue
        tps = _pool_tps(records)
        missed = _pool_missed(records)
        # Compare recovered width (TPs) vs a proxy for missed injections.
        # For missed injections we only have inj_width_ms, not samples; we
        # convert using dt=0.256ms (typical) as a rough comparison only.
        # Better: plot completeness vs *injected* width for both.
        tp_w  = [tp.get("inj_width_ms", 0) for tp in tps]
        ms_w  = [m.get("width_ms", 0) for m in missed]
        all_w = tp_w + ms_w
        if not all_w or max(all_w) == 0:
            continue
        w_bins = np.linspace(0, max(all_w) * 1.05, 14)
        centres, comp, n_tot = _completeness_vs_x(
            tps, missed, "inj_width_ms", "width_ms", w_bins,
        )
        valid = n_tot > 0
        ax.plot(centres[valid], comp[valid], "o-", color=_COLORS[pipe],
                label=_LABELS[pipe], lw=1.5, ms=5)
    ax.set_xlabel("Injected pulse width (ms)")
    ax.set_ylabel("Completeness")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Completeness vs injected pulse width")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # ---- (2,1) FP DM distribution ----
    ax = axes[2, 1]
    for pipe, records in pipelines:
        if not records:
            continue
        fps = _pool_fps(records)
        fp_dms = _get(fps, "dm")
        if fp_dms:
            bins = np.logspace(np.log10(max(1, min(fp_dms))),
                               np.log10(max(fp_dms) * 1.05), 20)
            ax.hist(fp_dms, bins=bins, alpha=0.5, color=_COLORS[pipe],
                    label=f"{_LABELS[pipe]} (n={len(fp_dms)})", density=True)
    ax.set_xscale("log")
    ax.set_xlabel("FP DM (pc/cm³)")
    ax.set_ylabel("Density")
    ax.set_title("False-positive DM distribution")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")

    # ---- (2,2) FP pulse width vs DM scatter ----
    ax = axes[2, 2]
    for pipe, records in pipelines:
        if not records:
            continue
        fps = _pool_fps(records)
        fp_w = [fp.get("pulse_width_samples", 0) for fp in fps]
        fp_dm = [fp["dm"] for fp in fps]
        valid = [(dm, w) for dm, w in zip(fp_dm, fp_w) if w > 0]
        if valid:
            vdm, vw = zip(*valid)
            ax.scatter(vdm, vw, s=8, alpha=0.4, color=_COLORS[pipe],
                       label=f"{_LABELS[pipe]} (n={len(valid)})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("FP DM (pc/cm³)")
    ax.set_ylabel("FP pulse width (samples)")
    ax.set_title("FP pulse width vs DM")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")

    plt.tight_layout()
    plt.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"Distributions plot saved to {out_png}")


# ---------------------------------------------------------------------------
# Aggregate JSON
# ---------------------------------------------------------------------------

def _aggregate_metrics(records: list) -> dict:
    if not records:
        return {}
    tps = _pool_tps(records)
    missed = _pool_missed(records)
    fps = _pool_fps(records)
    n_inj_total = sum(r["_n_inj"] for r in records)
    completeness_per_file = [r["completeness"] for r in records]
    fp_per_file = [r["fp_count"] for r in records]

    tp_widths = [tp.get("cand_pulse_width_samples", 0) for tp in tps if tp.get("cand_pulse_width_samples", 0) > 0]
    fp_widths = [fp.get("pulse_width_samples", 0) for fp in fps if fp.get("pulse_width_samples", 0) > 0]

    return {
        "n_files": len(records),
        "n_injections_total": n_inj_total,
        "n_detected_total": len(tps),
        "n_missed_total": len(missed),
        "n_fp_total": len(fps),
        "mean_completeness": float(np.mean(completeness_per_file)),
        "median_completeness": float(np.median(completeness_per_file)),
        "mean_fp_per_file": float(np.mean(fp_per_file)),
        "median_fp_per_file": float(np.median(fp_per_file)),
        "dm_residual_pct": {
            "mean": float(np.mean([tp["dm_err_pct"] for tp in tps])) if tps else None,
            "std": float(np.std([tp["dm_err_pct"] for tp in tps])) if tps else None,
            "median": float(np.median([tp["dm_err_pct"] for tp in tps])) if tps else None,
        },
        "time_residual_ms": {
            "mean": float(np.mean([tp["time_err_ms"] for tp in tps])) if tps else None,
            "std": float(np.std([tp["time_err_ms"] for tp in tps])) if tps else None,
            "median": float(np.median([tp["time_err_ms"] for tp in tps])) if tps else None,
        },
        "tp_pulse_width_samples": {
            "mean": float(np.mean(tp_widths)) if tp_widths else None,
            "median": float(np.median(tp_widths)) if tp_widths else None,
            "p25": float(np.percentile(tp_widths, 25)) if tp_widths else None,
            "p75": float(np.percentile(tp_widths, 75)) if tp_widths else None,
        },
        "fp_pulse_width_samples": {
            "mean": float(np.mean(fp_widths)) if fp_widths else None,
            "median": float(np.median(fp_widths)) if fp_widths else None,
        },
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output_dir",
                        help="batch_run_pipeline output directory (contains per-file subdirs)")
    parser.add_argument("--out-json", default=None,
                        help="Output JSON path (default: <output_dir>/global_comparison.json)")
    parser.add_argument("--out-png", default=None,
                        help="Output plot path (default: <output_dir>/global_comparison.png)")
    parser.add_argument("--out-dist-png", default=None,
                        help="Distributions plot path (default: <output_dir>/global_distributions.png)")
    args = parser.parse_args()

    out_root = Path(args.output_dir)
    if not out_root.is_dir():
        print(f"Directory not found: {out_root}", file=sys.stderr)
        sys.exit(1)

    sdg_records, heim_records = _collect(out_root)
    if not sdg_records and not heim_records:
        print("No comparison.json files found. Run compare_pipelines.py first.",
              file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(sdg_records)} SND record(s), {len(heim_records)} Heimdall record(s)")

    out_json     = Path(args.out_json)     if args.out_json     else out_root / "global_comparison.json"
    out_png      = Path(args.out_png)      if args.out_png      else out_root / "global_comparison.png"
    out_dist_png = Path(args.out_dist_png) if args.out_dist_png else out_root / "global_distributions.png"

    sdg_metrics  = _aggregate_metrics(sdg_records)
    heim_metrics = _aggregate_metrics(heim_records)

    summary = {"snd": sdg_metrics, "heimdall": heim_metrics}
    with open(out_json, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Metrics saved to {out_json}")

    for pipe, m in [("SND", sdg_metrics), ("Heimdall", heim_metrics)]:
        if not m:
            continue
        w_med = m["tp_pulse_width_samples"]["median"]
        w_str = f"{w_med:.0f} samples" if w_med is not None else "n/a"
        print(
            f"  {pipe}: completeness {m['mean_completeness']*100:.1f}% mean "
            f"({m['median_completeness']*100:.1f}% median) | "
            f"FP/file {m['mean_fp_per_file']:.1f} mean | "
            f"DM err {m['dm_residual_pct']['median']:+.2f}% median | "
            f"time err {m['time_residual_ms']['median']:+.1f} ms median | "
            f"TP width {w_str} median"
        )

    _plot_global(sdg_records, heim_records, out_png)
    _plot_distributions(sdg_records, heim_records, out_dist_png)


if __name__ == "__main__":
    main()
