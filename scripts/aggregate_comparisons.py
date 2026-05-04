"""Aggregate per-file comparison JSONs and produce global statistical plots.

Walks a batch_run_pipeline output directory for comparison.json files produced
by compare_pipelines.py, pools all true-positive / false-positive / missed data,
and generates:
  global_comparison.json    — aggregated metrics for both pipelines
  global_comparison.png     — 6-panel statistical plot

Panels:
  1. Completeness vs injected SNR (binned)
  2. Completeness vs DM (binned)
  3. DM residual distribution (recovered − true, %)
  4. Time residual distribution (recovered − true, ms)
  5. False-positive count per file
  6. SNR recovery (detected SNR vs injected SNR)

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

_COLORS = {"sdg": "tab:green", "heimdall": "tab:red"}
_LABELS = {"sdg": "SDG", "heimdall": "Heimdall"}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _collect(out_root: Path) -> tuple[list, list]:
    """Return (sdg_records, heim_records) where each record is one comparison.json."""
    sdg_all, heim_all = [], []
    for cmp_json in sorted(out_root.rglob("comparison.json")):
        with open(cmp_json) as fh:
            data = json.load(fh)
        if data.get("sdg"):
            sdg_all.append(data["sdg"] | {"_subdir": data["subdir"],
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


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_global(sdg_records: list, heim_records: list, out_png: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle("SDG vs Heimdall — global comparison", fontsize=13)

    pipelines = [("sdg", sdg_records), ("heimdall", heim_records)]

    # ---- 1. Completeness vs injected SNR ----
    ax = axes[0, 0]
    snr_bins = np.linspace(0, 20, 15)
    for pipe, records in pipelines:
        if not records:
            continue
        tps = _pool_tps(records)
        missed = _pool_missed(records)
        centres, comp, n_tot = _completeness_vs_x(
            tps, missed, "inj_snr", "snr", snr_bins
        )
        valid = n_tot > 0
        ax.plot(centres[valid], comp[valid], "o-", color=_COLORS[pipe],
                label=_LABELS[pipe], lw=1.5, ms=5)
    ax.set_xlabel("Injected S/N")
    ax.set_ylabel("Completeness")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Completeness vs injected SNR")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # ---- 2. Completeness vs DM ----
    ax = axes[0, 1]
    dm_bins = np.logspace(1, np.log10(3000), 16)
    for pipe, records in pipelines:
        if not records:
            continue
        tps = _pool_tps(records)
        missed = _pool_missed(records)
        centres, comp, n_tot = _completeness_vs_x(
            tps, missed, "inj_dm", "dm", dm_bins
        )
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

    # ---- 3. DM residual distribution ----
    ax = axes[0, 2]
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

    # ---- 4. Time residual distribution ----
    ax = axes[1, 0]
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

    # ---- 5. FP count per file ----
    ax = axes[1, 1]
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

    # ---- 6. SNR recovery scatter ----
    ax = axes[1, 2]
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

    plt.tight_layout()
    plt.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"Plot saved to {out_png}")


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

    print(f"Loaded {len(sdg_records)} SDG record(s), {len(heim_records)} Heimdall record(s)")

    out_json = Path(args.out_json) if args.out_json else out_root / "global_comparison.json"
    out_png  = Path(args.out_png)  if args.out_png  else out_root / "global_comparison.png"

    sdg_metrics  = _aggregate_metrics(sdg_records)
    heim_metrics = _aggregate_metrics(heim_records)

    summary = {"sdg": sdg_metrics, "heimdall": heim_metrics}
    with open(out_json, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Metrics saved to {out_json}")

    # Console headline
    for pipe, m in [("SDG", sdg_metrics), ("Heimdall", heim_metrics)]:
        if not m:
            continue
        print(
            f"  {pipe}: completeness {m['mean_completeness']*100:.1f}% mean "
            f"({m['median_completeness']*100:.1f}% median) | "
            f"FP/file {m['mean_fp_per_file']:.1f} mean | "
            f"DM err {m['dm_residual_pct']['median']:+.2f}% median | "
            f"time err {m['time_residual_ms']['median']:+.1f} ms median"
        )

    _plot_global(sdg_records, heim_records, out_png)


if __name__ == "__main__":
    main()