#!/usr/bin/env python3
"""
Supplementary figure (R3-9): the standard FDMT cumulative-sum initialisation
loses detection sensitivity on spike-encoded inputs, whereas SND routes each
spike to a single (DM, time) cell and matches brute-force dedispersion exactly.

For a spike-encoded dispersed pulse, we measure the peak detection S/N recovered
by four dedispersers at the true DM:
  - brute-force direct dedispersion (ground truth),
  - SND,
  - FDMT with the no-smear initialisation,
  - FDMT with the standard cumulative-sum initialisation.

Outputs threshold_... style products into --out-dir:
  fdmt_spike_loss.{png,pdf}  and  fdmt_spike_loss.csv (source data).

Usage:
    python scripts/analysis/fdmt_spike_loss_figure.py [--out-dir scripts/analysis]
"""

import argparse
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from neurofrb import (
    Instrument, make_filterbank, delta_encode, integer_delta_dm_grid,
    FDMTPlan, run_fdmt, SNDPlan, run_snd, detection_significance,
    direct_dedisperse_grid,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="scripts/analysis")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--snr", type=float, default=60.0)
    ap.add_argument("--width-ms", type=float, default=1.0)
    args = ap.parse_args()

    instr = Instrument(n_chan=512, t_total_ms=600.0)
    dm_grid = integer_delta_dm_grid(max_dm=300.0, instrument=instr)
    T0 = 100.0
    t_idx = int(T0 / instr.dt_ms)
    dm_points = [20, 40, 70, 100, 140, 180, 220]

    fdmt = FDMTPlan(instr, max_dm=300.0)
    snd = SNDPlan(instr, dm_grid)
    fdm = fdmt.root_dm_grid()

    methods = ["direct", "snd", "nosmear", "cumsum"]
    curves = {m: [] for m in methods}

    for dm in dm_points:
        i_s = int(np.argmin(np.abs(dm_grid - dm)))
        i_f = int(np.argmin(np.abs(fdm - dm)))
        acc = {m: [] for m in methods}
        for s in range(args.seeds):
            sig = make_filterbank(instr, include_frb=True, dm_true=dm, snr=args.snr,
                                  t0_ms=T0, width_ms=args.width_ms, seed=100 + s)
            noi = make_filterbank(instr, include_frb=False, seed=500 + s)
            xs = delta_encode(sig, threshold=1.0)
            xn = delta_encode(noi, threshold=1.0)
            ds = direct_dedisperse_grid(xs.astype(np.float32), dm_grid, instr)
            dn = direct_dedisperse_grid(xn.astype(np.float32), dm_grid, instr)
            acc["direct"].append(detection_significance(ds, dn, i_s, t_idx)["peak_at_target"])
            acc["snd"].append(detection_significance(run_snd(xs, snd), run_snd(xn, snd), i_s, t_idx)["peak_at_target"])
            acc["nosmear"].append(detection_significance(
                run_fdmt(xs, fdmt, init_mode="no_smear"),
                run_fdmt(xn, fdmt, init_mode="no_smear"), i_f, t_idx)["peak_at_target"])
            acc["cumsum"].append(detection_significance(
                run_fdmt(xs, fdmt, init_mode="cumsum"),
                run_fdmt(xn, fdmt, init_mode="cumsum"), i_f, t_idx)["peak_at_target"])
        for m in methods:
            curves[m].append(float(np.mean(acc[m])))
        print(f"DM={dm:4d}  direct={curves['direct'][-1]:.2f}  snd={curves['snd'][-1]:.2f}  "
              f"nosmear={curves['nosmear'][-1]:.2f}  cumsum={curves['cumsum'][-1]:.2f}  "
              f"(direct/cumsum={curves['direct'][-1]/curves['cumsum'][-1]:.1f})")

    # Brute-force is drawn as a thick grey underlay so that the coincident SND
    # curve (thinner, dashed, on top) does not hide it.
    styles = {
        "direct":  dict(label="Brute-force direct", color="0.6", ls="-",
                        lw=5.0, alpha=0.65, zorder=2),
        "snd":     dict(label="SND (overlies brute-force)", color="#2ca02c",
                        ls=(0, (4, 2)), lw=1.9, marker="o", ms=4, zorder=5),
        "nosmear": dict(label="FDMT (no-smear init)", color="#1f77b4",
                        ls="--", lw=1.7, marker="o", ms=4, zorder=4),
        "cumsum":  dict(label="FDMT (cumulative-sum init)", color="#d62728",
                        ls="--", lw=1.7, marker="o", ms=4, zorder=4),
    }

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    # Plot order: grey underlay, the two FDMT curves, then SND on top.
    for m in ["direct", "nosmear", "cumsum", "snd"]:
        axA.plot(dm_points, curves[m], **styles[m])
    axA.set_xlabel("Injected DM (pc cm$^{-3}$)")
    axA.set_ylabel("Recovered peak detection S/N")
    axA.set_title("(a)", loc="left")
    axA.grid(alpha=0.3)
    axA.legend(fontsize=8)

    loss = [curves["direct"][i] / curves["cumsum"][i] for i in range(len(dm_points))]
    axB.plot(dm_points, loss, "-o", color="#d62728", ms=4, lw=1.8,
             label="FDMT cumulative-sum")
    axB.axhline(1.0, ls=":", color="#2ca02c", lw=1.8, label="SND / brute-force")
    axB.set_xlabel("Injected DM (pc cm$^{-3}$)")
    axB.set_ylabel("Sensitivity loss factor (brute-force / method)")
    axB.set_title("(b)", loc="left")
    axB.grid(alpha=0.3)
    axB.legend(fontsize=8)

    plt.tight_layout()
    os.makedirs(args.out_dir, exist_ok=True)
    png = os.path.join(args.out_dir, "fdmt_spike_loss.png")
    pdf = os.path.join(args.out_dir, "fdmt_spike_loss.pdf")
    plt.savefig(png, dpi=150)
    plt.savefig(pdf)

    csv_path = os.path.join(args.out_dir, "fdmt_spike_loss.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dm_pc_cm3", "direct_snr", "snd_snr", "fdmt_nosmear_snr",
                    "fdmt_cumsum_snr", "cumsum_loss_factor"])
        for i, dm in enumerate(dm_points):
            w.writerow([dm, curves["direct"][i], curves["snd"][i],
                        curves["nosmear"][i], curves["cumsum"][i], loss[i]])
    print(f"\nWrote {png}\n      {pdf}\n      {csv_path}")
    print(f"cumsum loss range: {min(loss):.1f}x -- {max(loss):.1f}x")


if __name__ == "__main__":
    main()
