"""RFI rejection sweep: measure detection completeness and false-positive rate
across a range of synthetic RFI severities.

Generates synthetic filterbanks with controllable RFI levels (narrowband
persistent, broadband bursts, channel-edge artefacts) and measures how SDG
detection holds up.

This is the SDG-internal measurement. The Heimdall comparison version uses
the Camilleri & Magro et al. dataset directly via the streaming pipeline.

Usage:
    python scripts/run_rfi_sweep.py
"""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from neurofrb_sdg import (
    Instrument, make_filterbank, inject_frb, delta_encode, integer_delta_dm_grid,
    SDGPlan, run_sdg,
    boxcar_matched_filter_dm_scaled, measure_noise_sigma,
)


def add_synthetic_rfi(spec, instr, severity, seed):
    """Add synthetic RFI patterns to a filterbank in-place.

    severity is a unitless scalar from 0 (no RFI) to 1.0 (heavy RFI). The
    RFI consists of three components:
      - Persistent narrowband: a few channels with elevated baseline
      - Intermittent broadband bursts: short broadband excursions
      - Slow baseline drift in random channels

    Returns the modified spectrogram.
    """
    rng = np.random.default_rng(seed)
    if severity <= 0:
        return spec
    # Persistent narrowband
    n_rfi_chans = max(1, int(round(severity * 8)))
    rfi_chans = rng.choice(instr.n_chan, size=n_rfi_chans, replace=False)
    for c in rfi_chans:
        spec[c, :] += rng.normal(0, severity * 1.5)
        # Intermittent spikes in this channel
        n_spikes = int(severity * 30)
        spike_times = rng.integers(0, instr.n_samples, size=n_spikes)
        for t in spike_times:
            spec[c, t] += rng.uniform(2, 5) * severity
    # Broadband bursts (whole-band excursions at random times)
    n_bursts = int(severity * 5)
    for _ in range(n_bursts):
        t_burst = rng.integers(0, instr.n_samples - 5)
        amp = rng.uniform(1.5, 3.5) * severity
        spec[:, t_burst:t_burst + 3] += amp
    return spec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--n-chan", type=int, default=512)
    p.add_argument("--t-total-ms", type=float, default=2000.0)
    p.add_argument("--max-dm", type=float, default=300.0)
    p.add_argument("--injected-dm", type=float, default=80.0)
    p.add_argument("--snr", type=float, default=25.0)
    p.add_argument("--detection-threshold", type=float, default=6.0)
    p.add_argument("--output-json", default="results/rfi_sweep/rfi_sweep.json")
    p.add_argument("--output-png", default="results/rfi_sweep/rfi_sweep.png")
    args = p.parse_args()

    path = Path(args.output_json).parent
    path.mkdir(parents=True, exist_ok=True)

    if args.quick:
        rfi_severities = [0.0, 0.3, 0.6, 1.0]
        n_realisations = 3
    else:
        rfi_severities = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5]
        n_realisations = 5

    instr = Instrument(n_chan=args.n_chan, t_total_ms=args.t_total_ms)
    dm_grid = integer_delta_dm_grid(max_dm=args.max_dm, instrument=instr)

    print("Building SDG plan...")
    t0 = time.time()
    plan = SDGPlan(instr, dm_grid)
    print(f"  {plan.total_neurons()} neurons ({time.time()-t0:.1f}s)")

    target_dm_idx = int(np.argmin(np.abs(dm_grid - args.injected_dm)))
    target_t_idx = int(200.0 / instr.dt_ms)

    results = []
    for sev in rfi_severities:
        for r in range(n_realisations):
            # Signal+noise+RFI
            spec_s = make_filterbank(
                instr, include_frb=True, dm_true=args.injected_dm, snr=args.snr,
                t0_ms=200.0, seed=60000 + r,
            )
            spec_s = add_synthetic_rfi(spec_s.copy(), instr, sev, seed=70000 + r)
            # Noise+RFI (same RFI as signal+RFI for fair noise sigma)
            spec_n = make_filterbank(instr, include_frb=False, seed=80000 + r)
            spec_n = add_synthetic_rfi(spec_n.copy(), instr, sev, seed=70000 + r)

            plane_s = run_sdg(delta_encode(spec_s), plan)
            plane_n = run_sdg(delta_encode(spec_n), plan)
            sigma = measure_noise_sigma(plane_n)

            mf_s = boxcar_matched_filter_dm_scaled(
                plane_s, dm_grid, instr,
                base_widths=(1, 2, 4, 8), smearing_factor=0.1,
                noise_sigma=sigma,
            )
            mf_n = boxcar_matched_filter_dm_scaled(
                plane_n, dm_grid, instr,
                base_widths=(1, 2, 4, 8), smearing_factor=0.1,
                noise_sigma=sigma,
            )

            # Detection in window
            dm_window = 5
            t_window = 20
            dm_lo = max(0, target_dm_idx - dm_window)
            dm_hi = min(len(dm_grid), target_dm_idx + dm_window + 1)
            t_lo = max(0, target_t_idx - t_window)
            t_hi = min(plane_s.shape[1], target_t_idx + t_window + 1)
            window = mf_s[dm_lo:dm_hi, t_lo:t_hi]
            window = np.where(np.isfinite(window), window, -np.inf)
            peak_in_window = float(window.max())
            detected = peak_in_window > args.detection_threshold

            # FP count: above-threshold cells in the noise plane
            mf_n_finite = np.where(np.isfinite(mf_n), mf_n, -np.inf)
            fp_count = int((mf_n_finite > args.detection_threshold).sum())

            results.append({
                "rfi_severity": sev,
                "realisation": r,
                "detected": detected,
                "peak_snr": peak_in_window,
                "fp_count": fp_count,
            })
        print(f"  RFI severity {sev} done")

    with open(args.output_json, "w") as fh:
        json.dump({
            "snr_injected": args.snr,
            "detection_threshold": args.detection_threshold,
            "results": results,
        }, fh, indent=2)
    print(f"\nResults saved to {args.output_json}")

    # Plot: completeness and FP count vs severity
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sev_arr = sorted({r["rfi_severity"] for r in results})
    completeness = []
    fp_means = []
    fp_stds = []
    for sev in sev_arr:
        sub = [r for r in results if r["rfi_severity"] == sev]
        completeness.append(sum(r["detected"] for r in sub) / max(1, len(sub)))
        fps = [r["fp_count"] for r in sub]
        fp_means.append(np.mean(fps))
        fp_stds.append(np.std(fps))
    axes[0].plot(sev_arr, completeness, "go-", markersize=8)
    axes[0].set_xlabel("RFI severity")
    axes[0].set_ylabel("Detection completeness")
    axes[0].set_title(f"SDG completeness vs RFI (S/N={args.snr})")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].grid(alpha=0.3)
    axes[1].errorbar(sev_arr, fp_means, yerr=fp_stds, marker="o",
                      color="tab:red", capsize=3, markersize=6)
    axes[1].set_xlabel("RFI severity")
    axes[1].set_ylabel("False-positive cells (per realisation)")
    axes[1].set_title("FP rate vs RFI")
    axes[1].set_yscale("symlog", linthresh=1)
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.output_png, dpi=120)
    print(f"Plot saved to {args.output_png}")


if __name__ == "__main__":
    main()
