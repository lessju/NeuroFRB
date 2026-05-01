"""ROC curves: true-positive rate vs false-positive rate as the detection threshold sweeps.

For each injected S/N value and each algorithm, sweep the detection threshold
from 4 to 12 sigma. At each threshold, compute completeness (TP rate) and
false-positive count per filterbank-equivalent observation. Plot ROC curves.

Synthetic-data study (does not require the Camilleri & Magro et al. dataset).
For real-data ROC, see scripts/match_candidates_to_injections.py.

Usage:
    python scripts/run_roc.py
    python scripts/run_roc.py --quick    # smaller sweep for fast turnaround
    python scripts/run_roc.py --output-json roc_results.json
"""

import argparse
import json
import time
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

from neurofrb_sdg import (
    Instrument, make_filterbank, delta_encode, integer_delta_dm_grid,
    SDGPlan, run_sdg, TaylorPlan, run_taylor, FDMTPlan, run_fdmt,
    boxcar_matched_filter, measure_noise_sigma,
)


def detect_in_plane(plane, dm_grid, target_dm, t0_ms, dt_ms,
                     threshold, sigma, tolerance_dm_pct=5.0, tolerance_t_ms=20.0):
    """Returns (is_detected, n_false_positives) for one realisation.

    Apply matched filter with global noise sigma. A "detection" is any cell
    above threshold within (DM, t) tolerance of injection. False positives
    are above-threshold cells outside the tolerance window.
    """
    mf = boxcar_matched_filter(plane, widths=(1, 2, 4, 8), noise_sigma=sigma)
    n_dm, n_t = mf.shape
    target_dm_idx = int(np.argmin(np.abs(dm_grid - target_dm)))
    target_t_idx = int(t0_ms / dt_ms)
    dm_window = max(1, int(target_dm_idx * tolerance_dm_pct / 100))
    t_window = int(tolerance_t_ms / dt_ms)
    finite_mask = np.isfinite(mf)
    above = (mf > threshold) & finite_mask
    # In-tolerance window
    dm_lo = max(0, target_dm_idx - dm_window)
    dm_hi = min(n_dm, target_dm_idx + dm_window + 1)
    t_lo = max(0, target_t_idx - t_window)
    t_hi = min(n_t, target_t_idx + t_window + 1)
    in_window = above[dm_lo:dm_hi, t_lo:t_hi].any()
    fp_count = int(above.sum() - above[dm_lo:dm_hi, t_lo:t_hi].sum())
    return bool(in_window), fp_count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true",
                    help="Smaller sweep for fast turnaround")
    p.add_argument("--n-chan", type=int, default=512)
    p.add_argument("--t-total-ms", type=float, default=2000.0)
    p.add_argument("--max-dm", type=float, default=300.0)
    p.add_argument("--injected-dm", type=float, default=80.0)
    p.add_argument("--output-json", default="results/roc/roc_results.json")
    p.add_argument("--output-png", default="results/roc/roc_curves.png")
    args = p.parse_args()

    path = Path(args.output_json).parent
    path.mkdir(parents=True, exist_ok=True)

    if args.quick:
        snr_values = [10, 25, 50]
        n_realisations = 3
        thresholds = np.linspace(4.0, 10.0, 7)
    else:
        snr_values = [8, 12, 18, 25, 40, 60]
        n_realisations = 10
        thresholds = np.linspace(4.0, 12.0, 17)

    instr = Instrument(n_chan=args.n_chan, t_total_ms=args.t_total_ms)
    dm_grid = integer_delta_dm_grid(max_dm=args.max_dm, instrument=instr)
    print(f"DM grid: {len(dm_grid)} trials, {dm_grid[0]:.2f} to {dm_grid[-1]:.2f}")

    print("Building plans...")
    t0 = time.time()
    sdg = SDGPlan(instr, dm_grid)
    print(f"  SDG: {sdg.total_neurons()} neurons ({time.time()-t0:.1f}s)")
    t0 = time.time()
    taylor = TaylorPlan(instr, dm_grid)
    print(f"  Taylor: {taylor.total_neurons()} neurons ({time.time()-t0:.1f}s)")
    t0 = time.time()
    fdmt = FDMTPlan(instr, max_dm=args.max_dm)
    print(f"  FDMT: {fdmt.total_neurons()} neurons ({time.time()-t0:.1f}s)")
    fdmt_dm_grid = fdmt.root_dm_grid()

    methods = ["sdg", "taylor", "fdmt_no_smear", "fdmt_cumsum"]

    # Pre-compute noise planes per realisation per method (reuse for all SNRs)
    print(f"\nPre-computing noise planes for {n_realisations} realisations...")
    noise_planes = {m: [] for m in methods}
    noise_sigmas = {m: [] for m in methods}
    for r in range(n_realisations):
        spec_n = make_filterbank(instr, include_frb=False, seed=10000 + r)
        sp_n = delta_encode(spec_n)
        # SDG noise
        plane = run_sdg(sp_n, sdg)
        noise_planes["sdg"].append(plane)
        noise_sigmas["sdg"].append(measure_noise_sigma(plane))
        # Taylor noise
        plane = run_taylor(sp_n, taylor)
        noise_planes["taylor"].append(plane)
        noise_sigmas["taylor"].append(measure_noise_sigma(plane))
        # FDMT no_smear
        plane = run_fdmt(sp_n, fdmt, init_mode="no_smear")
        noise_planes["fdmt_no_smear"].append(plane)
        noise_sigmas["fdmt_no_smear"].append(measure_noise_sigma(plane))
        # FDMT cumsum
        plane = run_fdmt(sp_n, fdmt, init_mode="cumsum")
        noise_planes["fdmt_cumsum"].append(plane)
        noise_sigmas["fdmt_cumsum"].append(measure_noise_sigma(plane))
        print(f"  realisation {r+1}/{n_realisations} done")

    # For each SNR and method, compute signal planes
    results = {}
    for snr in snr_values:
        results[str(snr)] = {}
        for m in methods:
            results[str(snr)][m] = {"thresholds": [],
                                      "tp_rates": [], "fp_per_realisation": []}
        print(f"\nProcessing S/N = {snr}...")
        signal_planes = {m: [] for m in methods}
        for r in range(n_realisations):
            spec_s = make_filterbank(
                instr, include_frb=True, dm_true=args.injected_dm, snr=snr,
                t0_ms=100.0, seed=20000 + r,
            )
            sp_s = delta_encode(spec_s)
            signal_planes["sdg"].append(run_sdg(sp_s, sdg))
            signal_planes["taylor"].append(run_taylor(sp_s, taylor))
            signal_planes["fdmt_no_smear"].append(run_fdmt(sp_s, fdmt, init_mode="no_smear"))
            signal_planes["fdmt_cumsum"].append(run_fdmt(sp_s, fdmt, init_mode="cumsum"))

        for thr in thresholds:
            for m in methods:
                # Determine which DM grid this method uses
                grid = fdmt_dm_grid if m.startswith("fdmt_") else dm_grid
                detected = 0
                fp_total = 0
                # Signal planes give detections
                for r in range(n_realisations):
                    sigma = noise_sigmas[m][r]
                    is_detected, _ = detect_in_plane(
                        signal_planes[m][r], grid, args.injected_dm, 100.0, instr.dt_ms,
                        thr, sigma,
                    )
                    if is_detected:
                        detected += 1
                # Noise planes give false-positive rate
                for r in range(n_realisations):
                    sigma = noise_sigmas[m][r]
                    _, fp = detect_in_plane(
                        noise_planes[m][r], grid, args.injected_dm, 100.0, instr.dt_ms,
                        thr, sigma,
                    )
                    fp_total += fp
                results[str(snr)][m]["thresholds"].append(float(thr))
                results[str(snr)][m]["tp_rates"].append(detected / n_realisations)
                results[str(snr)][m]["fp_per_realisation"].append(fp_total / n_realisations)
        print(f"  threshold sweep done for S/N={snr}")

    with open(args.output_json, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nResults saved to {args.output_json}")

    # Plot
    fig, axes = plt.subplots(1, len(snr_values), figsize=(4 * len(snr_values), 4),
                              sharey=True)
    if len(snr_values) == 1:
        axes = [axes]
    colors = {"sdg": "tab:green", "taylor": "tab:blue",
                "fdmt_no_smear": "tab:orange", "fdmt_cumsum": "tab:red"}
    for ax, snr in zip(axes, snr_values):
        for m in methods:
            d = results[str(snr)][m]
            ax.plot(d["fp_per_realisation"], d["tp_rates"],
                    "o-", label=m, color=colors[m], markersize=4)
        ax.set_xlabel("False positives per realisation")
        ax.set_title(f"S/N = {snr}")
        ax.set_xscale("symlog", linthresh=1)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("True-positive rate (completeness)")
    plt.tight_layout()
    plt.savefig(args.output_png, dpi=120)
    print(f"Plot saved to {args.output_png}")


if __name__ == "__main__":
    main()
