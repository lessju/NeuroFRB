"""DM-time location accuracy: how close is the recovered (DM, t) to the injected one?

For a range of injected (DM, t) values across the operational space and a
range of S/N values, run SDG and measure the offset between the recovered
peak location and the injected location. Report the distribution.

Synthetic-data study. Useful for characterising pipeline calibration before
the Heimdall comparison.

Usage:
    python scripts/run_dm_time_accuracy.py
    python scripts/run_dm_time_accuracy.py --quick
"""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from neurofrb_sdg import (
    Instrument, make_filterbank, delta_encode, integer_delta_dm_grid,
    SDGPlan, run_sdg,
    boxcar_matched_filter_dm_scaled, measure_noise_sigma,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--n-chan", type=int, default=512)
    p.add_argument("--t-total-ms", type=float, default=2000.0)
    p.add_argument("--max-dm", type=float, default=300.0)
    p.add_argument("--output-json", default="results/dm_time_accuracy/dm_time_accuracy.json")
    p.add_argument("--output-png", default="results/dm_time_accuracy/dm_time_accuracy.png")
    args = p.parse_args()

    path = Path(args.output_json).parent
    path.mkdir(parents=True, exist_ok=True)

    if args.quick:
        injected_dms = [10, 50, 150, 250]
        injected_snrs = [15, 30]
        n_realisations = 3
    else:
        injected_dms = [5, 25, 50, 100, 150, 200, 250]
        injected_snrs = [10, 15, 25, 50]
        n_realisations = 5

    instr = Instrument(n_chan=args.n_chan, t_total_ms=args.t_total_ms)
    dm_grid = integer_delta_dm_grid(max_dm=args.max_dm, instrument=instr)
    print(f"DM grid: {len(dm_grid)} trials")

    print("Building SDG plan...")
    t0 = time.time()
    plan = SDGPlan(instr, dm_grid)
    print(f"  {plan.total_neurons()} neurons ({time.time()-t0:.1f}s)")

    print("Measuring noise sigma from a single noise realisation...")
    spec_n = make_filterbank(instr, include_frb=False, seed=11)
    plane_n = run_sdg(delta_encode(spec_n), plan)
    sigma = measure_noise_sigma(plane_n)
    print(f"  sigma = {sigma:.4f}")

    results = []
    t0_ms_inj = 200.0
    target_t_idx = int(t0_ms_inj / instr.dt_ms)

    for dm_true in injected_dms:
        for snr in injected_snrs:
            for r in range(n_realisations):
                spec_s = make_filterbank(
                    instr, include_frb=True, dm_true=dm_true, snr=snr,
                    t0_ms=t0_ms_inj, seed=30000 + r,
                )
                plane = run_sdg(delta_encode(spec_s), plan)
                mf = boxcar_matched_filter_dm_scaled(
                    plane, dm_grid, instr,
                    base_widths=(1, 2, 4, 8), smearing_factor=0.1,
                    noise_sigma=sigma,
                )
                target_dm_idx = int(np.argmin(np.abs(dm_grid - dm_true)))
                # Search in a generous window for the recovered peak
                dm_window = max(20, target_dm_idx // 5)
                t_window = 50
                dm_lo = max(0, target_dm_idx - dm_window)
                dm_hi = min(len(dm_grid), target_dm_idx + dm_window + 1)
                t_lo = max(0, target_t_idx - t_window)
                t_hi = min(plane.shape[1], target_t_idx + t_window + 1)
                window = mf[dm_lo:dm_hi, t_lo:t_hi]
                window = np.where(np.isfinite(window), window, -np.inf)
                if window.max() < 4.0:
                    # No detection in window; record as missed
                    results.append({
                        "dm_true": dm_true, "snr_inj": snr, "realisation": r,
                        "detected": False,
                        "dm_recovered": None, "t_recovered_ms": None,
                        "dm_err_pct": None, "t_err_ms": None,
                        "peak_snr": float(window.max()) if window.max() != -np.inf else None,
                    })
                    continue
                idx = np.unravel_index(window.argmax(), window.shape)
                dm_rec_idx = dm_lo + int(idx[0])
                t_rec_idx = t_lo + int(idx[1])
                dm_rec = float(dm_grid[dm_rec_idx])
                t_rec_ms = float(t_rec_idx * instr.dt_ms)
                results.append({
                    "dm_true": dm_true, "snr_inj": snr, "realisation": r,
                    "detected": True,
                    "dm_recovered": dm_rec,
                    "t_recovered_ms": t_rec_ms,
                    "dm_err_pct": abs(dm_rec - dm_true) / max(0.1, dm_true) * 100,
                    "t_err_ms": abs(t_rec_ms - t0_ms_inj),
                    "peak_snr": float(window.max()),
                })
        print(f"  DM={dm_true} done")

    with open(args.output_json, "w") as fh:
        json.dump({"results": results}, fh, indent=2)
    print(f"\nResults saved to {args.output_json}")

    # Plots: DM error and time error vs DM, coloured by S/N
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    detected = [r for r in results if r["detected"]]
    snr_values = sorted({r["snr_inj"] for r in detected})
    cmap = plt.get_cmap("viridis")
    for i, snr in enumerate(snr_values):
        sub = [r for r in detected if r["snr_inj"] == snr]
        if not sub:
            continue
        dms = [r["dm_true"] for r in sub]
        dm_errs = [r["dm_err_pct"] for r in sub]
        t_errs = [r["t_err_ms"] for r in sub]
        c = cmap(i / max(1, len(snr_values) - 1))
        axes[0].scatter(dms, dm_errs, label=f"S/N={snr}", color=c, alpha=0.7)
        axes[1].scatter(dms, t_errs, label=f"S/N={snr}", color=c, alpha=0.7)
    axes[0].set_xlabel("Injected DM (pc cm⁻³)")
    axes[0].set_ylabel("|DM error| (%)")
    axes[0].set_title("DM recovery accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("Injected DM (pc cm⁻³)")
    axes[1].set_ylabel("|time error| (ms)")
    axes[1].set_title("Time recovery accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.output_png, dpi=120)
    print(f"Plot saved to {args.output_png}")

    # Summary
    print("\nSummary (over all detections):")
    if detected:
        dm_errs = np.array([r["dm_err_pct"] for r in detected])
        t_errs = np.array([r["t_err_ms"] for r in detected])
        print(f"  DM err: median {np.median(dm_errs):.2f}%, "
                f"95th pct {np.percentile(dm_errs, 95):.2f}%")
        print(f"  Time err: median {np.median(t_errs):.2f}ms, "
                f"95th pct {np.percentile(t_errs, 95):.2f}ms")
    miss_rate = 1 - len(detected) / max(1, len(results))
    print(f"  Miss rate: {miss_rate*100:.1f}%")


if __name__ == "__main__":
    main()
