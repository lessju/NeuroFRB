"""Sub-DM-grid sensitivity: how much detection significance is lost when an
injection's DM falls between trial DMs in the SDG grid?

Sweep the off-grid distance from 0 (perfect alignment) to 1.0 (halfway between
two adjacent grid points) and measure detection significance for each. The
result characterises the sensitivity penalty from grid quantisation, separately
from any sensitivity issues elsewhere in the pipeline.

Synthetic-data study.

Usage:
    python scripts/run_subgrid_sensitivity.py
"""

import argparse
import json
import time
import numpy as np
from pathlib import Path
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
    p.add_argument("--snr", type=float, default=40.0)
    p.add_argument("--output-json", default="results/subgrid/subgrid_sensitivity.json")
    p.add_argument("--output-png", default="results/subgrid/subgrid_sensitivity.png")
    args = p.parse_args()

    path = Path(args.output_json).parent
    path.mkdir(parents=True, exist_ok=True)

    # Anchor DMs (should be ON the grid) and offset values (in fraction of
    # grid step). For each anchor DM, perturb by offset * grid_step and
    # measure detection significance.
    if args.quick:
        anchor_dms = [50, 150]
        offsets = [0.0, 0.25, 0.5, 0.75, 1.0]
        n_realisations = 3
    else:
        anchor_dms = [25, 50, 100, 150, 200, 250]
        offsets = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
        n_realisations = 5

    instr = Instrument(n_chan=args.n_chan, t_total_ms=args.t_total_ms)
    dm_grid = integer_delta_dm_grid(max_dm=args.max_dm, instrument=instr)
    print(f"DM grid: {len(dm_grid)} trials, mean spacing "
            f"{np.mean(np.diff(dm_grid)):.4f} pc/cm^3")

    print("Building plan...")
    t0 = time.time()
    plan = SDGPlan(instr, dm_grid)
    print(f"  {plan.total_neurons()} neurons ({time.time()-t0:.1f}s)")

    spec_n = make_filterbank(instr, include_frb=False, seed=11)
    plane_n = run_sdg(delta_encode(spec_n), plan)
    sigma = measure_noise_sigma(plane_n)

    results = []
    for anchor_dm in anchor_dms:
        # Find the grid index closest to anchor_dm
        anchor_idx = int(np.argmin(np.abs(dm_grid - anchor_dm)))
        anchor_dm_actual = float(dm_grid[anchor_idx])
        # Estimate local grid spacing
        if anchor_idx + 1 < len(dm_grid):
            dm_step = dm_grid[anchor_idx + 1] - dm_grid[anchor_idx]
        else:
            dm_step = dm_grid[anchor_idx] - dm_grid[anchor_idx - 1]
        for off in offsets:
            inj_dm = anchor_dm_actual + off * dm_step
            for r in range(n_realisations):
                spec_s = make_filterbank(
                    instr, include_frb=True, dm_true=inj_dm, snr=args.snr,
                    t0_ms=200.0, seed=40000 + r,
                )
                plane = run_sdg(delta_encode(spec_s), plan)
                mf = boxcar_matched_filter_dm_scaled(
                    plane, dm_grid, instr,
                    base_widths=(1, 2, 4, 8), smearing_factor=0.1,
                    noise_sigma=sigma,
                )
                target_t_idx = int(200.0 / instr.dt_ms)
                dm_window = 5
                t_window = 20
                dm_lo = max(0, anchor_idx - dm_window)
                dm_hi = min(len(dm_grid), anchor_idx + dm_window + 1)
                t_lo = max(0, target_t_idx - t_window)
                t_hi = min(plane.shape[1], target_t_idx + t_window + 1)
                window = mf[dm_lo:dm_hi, t_lo:t_hi]
                window = np.where(np.isfinite(window), window, -np.inf)
                peak = float(window.max()) if window.size > 0 else float("nan")
                results.append({
                    "anchor_dm": anchor_dm_actual,
                    "offset_frac": off,
                    "injected_dm": float(inj_dm),
                    "realisation": r,
                    "peak_snr": peak,
                })
        print(f"  anchor DM {anchor_dm_actual:.2f} done")

    with open(args.output_json, "w") as fh:
        json.dump({"snr_injected": args.snr, "results": results}, fh, indent=2)
    print(f"\nResults saved to {args.output_json}")

    # Plot: detection significance vs offset, one curve per anchor DM
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    cmap = plt.get_cmap("viridis")
    for i, anchor_dm in enumerate(anchor_dms):
        sub = [r for r in results if abs(r["anchor_dm"] -
                np.round(anchor_dm * 1000) / 1000) < 1.0
                or abs(r["anchor_dm"] - anchor_dm) < dm_grid[1] * 2]
        # Group by offset, take mean and std
        means = []
        stds = []
        ofs = []
        for off in offsets:
            vals = [r["peak_snr"] for r in sub if abs(r["offset_frac"] - off) < 1e-6]
            if not vals:
                continue
            ofs.append(off)
            means.append(np.mean(vals))
            stds.append(np.std(vals))
        c = cmap(i / max(1, len(anchor_dms) - 1))
        ax.errorbar(ofs, means, yerr=stds, marker="o",
                     label=f"anchor DM={anchor_dm}", color=c, capsize=3)
    ax.set_xlabel("Off-grid offset (fraction of grid step)")
    ax.set_ylabel(f"Peak matched-filter S/N (injected S/N = {args.snr})")
    ax.set_title("Sub-grid sensitivity")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.output_png, dpi=120)
    print(f"Plot saved to {args.output_png}")

    # Summary
    if results:
        on_grid = [r["peak_snr"] for r in results if r["offset_frac"] == 0.0]
        half_off = [r["peak_snr"] for r in results if abs(r["offset_frac"] - 0.5) < 1e-6]
        if on_grid and half_off:
            penalty = (1 - np.mean(half_off) / np.mean(on_grid)) * 100
            print(f"\nMean on-grid S/N: {np.mean(on_grid):.2f}")
            print(f"Mean half-off-grid S/N: {np.mean(half_off):.2f}")
            print(f"Worst-case grid quantisation penalty: {penalty:.1f}%")


if __name__ == "__main__":
    main()
