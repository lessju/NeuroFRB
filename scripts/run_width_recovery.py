"""Width recovery accuracy: does the pipeline correctly identify pulse widths?

Inject FRBs with a range of intrinsic pulse widths from 0.5ms to 16ms.
Measure which boxcar width gives the largest matched-filter response and
compare to the true injected width.

Synthetic-data study.

Usage:
    python scripts/run_width_recovery.py
"""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from neurofrb_sdg import (
    Instrument, make_filterbank, delta_encode, integer_delta_dm_grid,
    SDGPlan, run_sdg, boxcar_matched_filter, measure_noise_sigma,
)


def find_best_width(plane, dm_grid, target_dm, target_t_ms, dt_ms,
                     widths, sigma):
    """Find which boxcar width gives the largest response near (target_dm, target_t).

    Returns (best_width, best_snr, all_snrs_dict).
    """
    target_dm_idx = int(np.argmin(np.abs(dm_grid - target_dm)))
    target_t_idx = int(target_t_ms / dt_ms)
    dm_window = 5
    t_window = 20

    best_w = -1
    best_snr = -np.inf
    snrs = {}
    for W in widths:
        # Single-width matched filter (not max-over-widths)
        mf = boxcar_matched_filter(plane, widths=(W,), noise_sigma=sigma)
        dm_lo = max(0, target_dm_idx - dm_window)
        dm_hi = min(len(dm_grid), target_dm_idx + dm_window + 1)
        t_lo = max(0, target_t_idx - t_window)
        t_hi = min(plane.shape[1], target_t_idx + t_window + 1)
        window = mf[dm_lo:dm_hi, t_lo:t_hi]
        window = np.where(np.isfinite(window), window, -np.inf)
        peak = float(window.max()) if window.size > 0 else -np.inf
        snrs[W] = peak
        if peak > best_snr:
            best_snr = peak
            best_w = W
    return best_w, best_snr, snrs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--n-chan", type=int, default=512)
    p.add_argument("--t-total-ms", type=float, default=2000.0)
    p.add_argument("--max-dm", type=float, default=300.0)
    p.add_argument("--injected-dm", type=float, default=80.0)
    p.add_argument("--snr", type=float, default=40.0)
    p.add_argument("--output-json", default="results/width_recovery/width_recovery.json")
    p.add_argument("--output-png", default="results/width_recovery/width_recovery.png")
    args = p.parse_args()

    path = Path(args.output_json)
    path.mkdir(parents=True, exist_ok=True)

    if args.quick:
        widths_ms = [0.5, 1.0, 2.0, 4.0, 8.0]
        n_realisations = 3
    else:
        widths_ms = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0]
        n_realisations = 5

    instr = Instrument(n_chan=args.n_chan, t_total_ms=args.t_total_ms)
    dm_grid = integer_delta_dm_grid(max_dm=args.max_dm, instrument=instr)

    print("Building SDG plan...")
    t0 = time.time()
    plan = SDGPlan(instr, dm_grid)
    print(f"  {plan.total_neurons()} neurons ({time.time()-t0:.1f}s)")

    spec_n = make_filterbank(instr, include_frb=False, seed=11)
    plane_n = run_sdg(delta_encode(spec_n), plan)
    sigma = measure_noise_sigma(plane_n)

    boxcar_widths = (1, 2, 4, 8, 16, 32, 64)

    results = []
    for w_ms in widths_ms:
        for r in range(n_realisations):
            spec_s = make_filterbank(
                instr, include_frb=True, dm_true=args.injected_dm, snr=args.snr,
                t0_ms=200.0, width_ms=w_ms, seed=50000 + r,
            )
            plane = run_sdg(delta_encode(spec_s), plan)
            best_w, best_snr, all_snrs = find_best_width(
                plane, dm_grid, args.injected_dm, 200.0, instr.dt_ms,
                boxcar_widths, sigma,
            )
            true_w_samples = max(1, int(round(w_ms / instr.dt_ms)))
            results.append({
                "width_ms_true": w_ms,
                "true_width_samples": true_w_samples,
                "realisation": r,
                "best_width_samples": best_w,
                "best_snr": best_snr,
                "all_snrs": all_snrs,
            })
        print(f"  width {w_ms}ms done")

    with open(args.output_json, "w") as fh:
        json.dump({"snr_injected": args.snr, "boxcar_widths": list(boxcar_widths),
                    "results": results}, fh, indent=2)
    print(f"\nResults saved to {args.output_json}")

    # Plot: best recovered width vs true width
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    true_ws_ms = [r["width_ms_true"] for r in results]
    best_ws_samples = [r["best_width_samples"] for r in results]
    best_ws_ms = [w * instr.dt_ms for w in best_ws_samples]
    axes[0].scatter(true_ws_ms, best_ws_ms, alpha=0.6)
    lim = [min(min(true_ws_ms), min(best_ws_ms)) * 0.5,
            max(max(true_ws_ms), max(best_ws_ms)) * 1.5]
    axes[0].plot(lim, lim, "k--", alpha=0.4, label="1:1")
    axes[0].set_xlabel("True width (ms)")
    axes[0].set_ylabel("Best-matched boxcar width (ms)")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_title("Width recovery")
    axes[0].legend()
    axes[0].grid(alpha=0.3, which="both")

    # SNR vs width — should peak near matched width
    cmap = plt.get_cmap("viridis")
    for i, w_ms in enumerate(widths_ms[::2]):  # subsample for clarity
        sub = [r for r in results if abs(r["width_ms_true"] - w_ms) < 1e-6]
        if not sub:
            continue
        # Average all_snrs across realisations
        ws = boxcar_widths
        avg = []
        for W in ws:
            vals = [r["all_snrs"].get(str(W), r["all_snrs"].get(W)) for r in sub]
            vals = [v for v in vals if v is not None and v > -1e10]
            avg.append(np.mean(vals) if vals else float("nan"))
        c = cmap(i / max(1, len(widths_ms[::2]) - 1))
        axes[1].plot([w * instr.dt_ms for w in ws], avg, "o-",
                     label=f"true {w_ms}ms", color=c)
    axes[1].set_xlabel("Boxcar width (ms)")
    axes[1].set_ylabel("Matched-filter S/N")
    axes[1].set_xscale("log")
    axes[1].set_title("S/N vs boxcar width")
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.3, which="both")

    plt.tight_layout()
    plt.savefig(args.output_png, dpi=120)
    print(f"Plot saved to {args.output_png}")


if __name__ == "__main__":
    main()
