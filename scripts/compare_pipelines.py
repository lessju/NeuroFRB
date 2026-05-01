"""Aggregate SDG vs Heimdall comparison across a directory of files.

Expects a directory with one trio per filterbank:
    {basename}.fil               - the filterbank (input)
    {basename}.injections.json   - injection truth file
    {basename}_heimdall.cand     - Heimdall's candidate file (run separately)
    {basename}_sdg.cand          - SDG's candidate file (run by run_pipeline_on_fil.py)

For each filterbank, computes per-pipeline metrics, then aggregates and plots.

Usage:
    python scripts/compare_pipelines.py /path/to/dataset/dir \\
        [--output-json comparison.json] [--output-png comparison.png]

Generates the central paper comparison figure and a JSON summary.
"""

import argparse
import glob
import json
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _analysis_utils import load_injections_json, match_candidates_to_injections
from neurofrb_sdg import read_candidates_cand_format


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset_dir")
    p.add_argument("--output-json", default="pipeline_comparison.json")
    p.add_argument("--output-png", default="pipeline_comparison.png")
    p.add_argument("--dm-tol-pct", type=float, default=5.0)
    p.add_argument("--time-tol-ms", type=float, default=50.0)
    args = p.parse_args()

    # Find all filterbanks with the expected adjacent files
    fil_files = sorted(glob.glob(os.path.join(args.dataset_dir, "*.fil")))
    if not fil_files:
        print(f"No .fil files found in {args.dataset_dir}", file=sys.stderr)
        sys.exit(1)
    print(f"Found {len(fil_files)} filterbanks")

    per_file = []
    for fil in fil_files:
        base = os.path.splitext(fil)[0]
        inj_path = base + ".injections.json"
        heim_cand = base + "_heimdall.cand"
        sdg_cand = base + "_sdg.cand"
        if not os.path.exists(inj_path):
            print(f"  skip {os.path.basename(fil)}: missing injections file")
            continue
        if not os.path.exists(heim_cand) or not os.path.exists(sdg_cand):
            missing = []
            if not os.path.exists(heim_cand):
                missing.append("heimdall.cand")
            if not os.path.exists(sdg_cand):
                missing.append("sdg.cand")
            print(f"  skip {os.path.basename(fil)}: missing {missing}")
            continue

        injs = load_injections_json(inj_path)
        heim_cands = read_candidates_cand_format(heim_cand)
        sdg_cands = read_candidates_cand_format(sdg_cand)

        heim_result = match_candidates_to_injections(
            heim_cands, injs, args.dm_tol_pct, args.time_tol_ms,
        )
        sdg_result = match_candidates_to_injections(
            sdg_cands, injs, args.dm_tol_pct, args.time_tol_ms,
        )

        per_file.append({
            "filename": os.path.basename(fil),
            "n_injections": len(injs),
            "heimdall": {
                "n_candidates": len(heim_cands),
                "completeness": heim_result["completeness"],
                "fp_count": heim_result["fp_count"],
            },
            "sdg": {
                "n_candidates": len(sdg_cands),
                "completeness": sdg_result["completeness"],
                "fp_count": sdg_result["fp_count"],
            },
        })
        print(f"  {os.path.basename(fil)}: "
                f"Heimdall {heim_result['completeness']*100:.0f}% / "
                f"{heim_result['fp_count']} FP, "
                f"SDG {sdg_result['completeness']*100:.0f}% / "
                f"{sdg_result['fp_count']} FP")

    if not per_file:
        print("No comparable file pairs found.", file=sys.stderr)
        sys.exit(1)

    # Aggregate
    heim_completeness = [r["heimdall"]["completeness"] for r in per_file]
    sdg_completeness = [r["sdg"]["completeness"] for r in per_file]
    heim_fp = [r["heimdall"]["fp_count"] for r in per_file]
    sdg_fp = [r["sdg"]["fp_count"] for r in per_file]
    heim_total_cands = sum(r["heimdall"]["n_candidates"] for r in per_file)
    sdg_total_cands = sum(r["sdg"]["n_candidates"] for r in per_file)

    summary = {
        "n_files": len(per_file),
        "total_injections": sum(r["n_injections"] for r in per_file),
        "heimdall": {
            "mean_completeness": float(np.mean(heim_completeness)),
            "median_completeness": float(np.median(heim_completeness)),
            "mean_fp_per_file": float(np.mean(heim_fp)),
            "median_fp_per_file": float(np.median(heim_fp)),
            "total_candidates": heim_total_cands,
        },
        "sdg": {
            "mean_completeness": float(np.mean(sdg_completeness)),
            "median_completeness": float(np.median(sdg_completeness)),
            "mean_fp_per_file": float(np.mean(sdg_fp)),
            "median_fp_per_file": float(np.median(sdg_fp)),
            "total_candidates": sdg_total_cands,
        },
        "fp_reduction_factor": (
            float(np.mean(heim_fp) / max(1, np.mean(sdg_fp)))
        ),
        "per_file": per_file,
    }

    with open(args.output_json, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nSummary saved to {args.output_json}")

    # Print headline numbers
    print("\n=== Headline metrics ===")
    print(f"  Heimdall: mean completeness {summary['heimdall']['mean_completeness']*100:.1f}%, "
            f"mean FP/file {summary['heimdall']['mean_fp_per_file']:.1f}")
    print(f"  SDG:      mean completeness {summary['sdg']['mean_completeness']*100:.1f}%, "
            f"mean FP/file {summary['sdg']['mean_fp_per_file']:.1f}")
    print(f"  FP reduction factor: {summary['fp_reduction_factor']:.2f}x")

    # Plots: 4-panel comparison
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    # Panel 1: completeness scatter
    axes[0, 0].scatter(heim_completeness, sdg_completeness, alpha=0.6)
    axes[0, 0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0, 0].set_xlabel("Heimdall completeness")
    axes[0, 0].set_ylabel("SDG completeness")
    axes[0, 0].set_xlim(-0.05, 1.05)
    axes[0, 0].set_ylim(-0.05, 1.05)
    axes[0, 0].set_title("Per-file completeness (one point per filterbank)")
    axes[0, 0].grid(alpha=0.3)

    # Panel 2: FP scatter (log scale)
    heim_fp_safe = [max(0.5, f) for f in heim_fp]
    sdg_fp_safe = [max(0.5, f) for f in sdg_fp]
    axes[0, 1].scatter(heim_fp_safe, sdg_fp_safe, alpha=0.6)
    fp_max = max(max(heim_fp_safe), max(sdg_fp_safe))
    axes[0, 1].plot([0.5, fp_max], [0.5, fp_max], "k--", alpha=0.4)
    axes[0, 1].set_xscale("log")
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_xlabel("Heimdall FP count")
    axes[0, 1].set_ylabel("SDG FP count")
    axes[0, 1].set_title("Per-file false-positive count")
    axes[0, 1].grid(alpha=0.3, which="both")

    # Panel 3: completeness histograms
    axes[1, 0].hist(heim_completeness, bins=20, alpha=0.5, label="Heimdall",
                      color="tab:red")
    axes[1, 0].hist(sdg_completeness, bins=20, alpha=0.5, label="SDG",
                      color="tab:green")
    axes[1, 0].set_xlabel("Completeness")
    axes[1, 0].set_ylabel("Number of files")
    axes[1, 0].legend()
    axes[1, 0].set_title("Completeness distribution")
    axes[1, 0].grid(alpha=0.3)

    # Panel 4: FP histogram
    bins_log = np.logspace(0, np.log10(fp_max + 1), 30)
    axes[1, 1].hist(heim_fp_safe, bins=bins_log, alpha=0.5, label="Heimdall",
                     color="tab:red")
    axes[1, 1].hist(sdg_fp_safe, bins=bins_log, alpha=0.5, label="SDG",
                     color="tab:green")
    axes[1, 1].set_xscale("log")
    axes[1, 1].set_xlabel("FP count per file")
    axes[1, 1].set_ylabel("Number of files")
    axes[1, 1].legend()
    axes[1, 1].set_title("FP distribution")
    axes[1, 1].grid(alpha=0.3, which="both")

    plt.tight_layout()
    plt.savefig(args.output_png, dpi=120)
    print(f"Plot saved to {args.output_png}")


if __name__ == "__main__":
    main()
