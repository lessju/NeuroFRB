#!/usr/bin/env python3
"""
R3-2: binary-mode completeness vs false-positive trade-off across detection
threshold Theta, compared with the Heimdall reference.

Reads the per-file comparison.json produced by compare_pipelines.py (relative
match criterion) for each binary threshold run and aggregates:
  - completeness  = total TP / total injections   (%)
  - FP per file   = mean false-positive count per observation
over the 950-file Northern Cross validation set.

Heimdall is threshold-independent here (fixed operating point), so it appears as
a single reference point / horizontal line pooled from whichever runs carry it.

Usage:
    python scripts/analysis/threshold_sweep_figure.py [--out-dir scripts/analysis]
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Theta -> directory.  binary_thr7 is the fresh operating-point re-run;
# fall back to the legacy comparisons/binary only if thr7 is absent.
THETA_DIRS = {
    5.0: "comparisons/binary_thr5",
    6.0: "comparisons/binary_thr6",
    7.0: "comparisons/binary_thr7",
    8.0: "comparisons/binary_thr8",
    9.0: "comparisons/binary_thr9",
}
THETA7_FALLBACK = "comparisons/binary"


def aggregate(data_dir):
    """Pool completeness and per-file FP from a run's comparison.json files."""
    paths = sorted(glob.glob(os.path.join(data_dir, "*", "comparison.json")))
    if not paths:
        return None
    snd_tp = snd_inj = 0
    snd_fp_per_file = []
    h_tp = h_inj = 0
    h_fp_per_file = []
    for p in paths:
        d = json.load(open(p))
        s = d["snd"]
        snd_tp += s["n_tp"]
        snd_inj += d["n_injections"]
        snd_fp_per_file.append(s["fp_count"])
        h = d.get("heimdall")
        if h:
            h_tp += h["n_tp"]
            h_inj += d["n_injections"]
            h_fp_per_file.append(h["fp_count"])
    out = dict(
        n_files=len(paths),
        completeness=100.0 * snd_tp / snd_inj if snd_inj else float("nan"),
        fp_mean=float(np.mean(snd_fp_per_file)),
        fp_median=float(np.median(snd_fp_per_file)),
        fp_total=int(np.sum(snd_fp_per_file)),
    )
    if h_inj:
        out.update(
            h_completeness=100.0 * h_tp / h_inj,
            h_fp_mean=float(np.mean(h_fp_per_file)),
            h_fp_total=int(np.sum(h_fp_per_file)),
        )
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="scripts/analysis")
    ap.add_argument("--repo-root", default=os.path.join(
        os.path.dirname(__file__), "..", ".."))
    args = ap.parse_args()
    root = os.path.abspath(args.repo_root)

    thetas, rows = [], []
    heim_compl, heim_fp = [], []
    for theta in sorted(THETA_DIRS):
        d = os.path.join(root, THETA_DIRS[theta])
        agg = aggregate(d)
        if agg is None and theta == 7.0:
            agg = aggregate(os.path.join(root, THETA7_FALLBACK))
            if agg is not None:
                print(f"  Theta=7: using fallback {THETA7_FALLBACK} "
                      f"(fresh binary_thr7 not found)")
        if agg is None:
            print(f"  Theta={theta}: no comparison.json yet in {THETA_DIRS[theta]} — skipped")
            continue
        thetas.append(theta)
        rows.append(agg)
        if "h_completeness" in agg:
            heim_compl.append(agg["h_completeness"])
            heim_fp.append(agg["h_fp_mean"])
        print(f"  Theta={theta}: n={agg['n_files']}  compl={agg['completeness']:.1f}%  "
              f"FP/file={agg['fp_mean']:.1f}  (total {agg['fp_total']})")

    if not thetas:
        sys.exit("No matched runs found — run compare_pipelines.py first.")

    compl = [r["completeness"] for r in rows]
    fp_mean = [r["fp_mean"] for r in rows]
    h_compl = float(np.mean(heim_compl)) if heim_compl else None
    h_fpm = float(np.mean(heim_fp)) if heim_fp else None

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.axisbelow": True,
    })

    cc = "#2ca02c"   # completeness (green)
    fc = "#1f77b4"   # false positives (blue)
    hc = "#d62728"   # Heimdall reference (red)
    oc = "#ff7f0e"   # operating-point highlight (orange)

    idx7 = thetas.index(7.0) if 7.0 in thetas else None

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(10.0, 4.2))

    # ---- Panel A: completeness and FP/file vs Theta (dual axis) -------------
    lC, = axA.plot(thetas, compl, "o-", color=cc, lw=1.8, ms=6,
                   label="SND completeness")
    axA.set_xlabel(r"Detection threshold $\Theta$")
    axA.set_ylabel("Completeness (%)", color=cc)
    axA.tick_params(axis="y", labelcolor=cc)
    axA.set_ylim(0, 100)
    axA.set_xticks(thetas)
    axA.grid(alpha=0.25)
    hlines = []
    if h_compl is not None:
        hlines.append(axA.axhline(h_compl, ls="--", color=hc, lw=1.3,
                                  label=f"Heimdall completeness ({h_compl:.1f}%)"))

    axA2 = axA.twinx()
    lF, = axA2.plot(thetas, fp_mean, "s--", color=fc, lw=1.8, ms=6,
                    label="SND false positives")
    axA2.set_ylabel("False positives per file", color=fc)
    axA2.tick_params(axis="y", labelcolor=fc)
    axA2.set_yscale("log")
    if h_fpm is not None:
        hlines.append(axA2.axhline(h_fpm, ls=":", color=hc, lw=1.3,
                                   label="Heimdall false positives"))

    # Highlight the chosen operating point (Theta = 7).
    if idx7 is not None:
        axA.plot(7.0, compl[idx7], "o", ms=12, mfc="none", mec=oc, mew=2.2,
                 zorder=6, clip_on=False)

    handles = [lC, lF] + hlines
    axA.legend(handles, [h.get_label() for h in handles],
               fontsize=8, loc="lower left", framealpha=0.9)
    axA.set_title("(a)", loc="left")

    # ---- Panel B: completeness vs FP/file trade-off ------------------------
    axB.plot(fp_mean, compl, "o-", color=cc, lw=1.8, ms=6, zorder=3)
    # Per-threshold label offsets chosen to avoid collisions.
    offs = {5.0: (7, 6), 6.0: (7, -14), 7.0: (9, 7),
            8.0: (8, 7), 9.0: (8, 7)}
    for t, x, y in zip(thetas, fp_mean, compl):
        axB.annotate(rf"$\Theta={t:.0f}$", (x, y), textcoords="offset points",
                     xytext=offs.get(t, (7, 6)), fontsize=8.5)
    if idx7 is not None:
        axB.plot(fp_mean[idx7], compl[idx7], "o", ms=11, mfc="none", mec=oc,
                 mew=2.2, zorder=5, label=r"Operating point ($\Theta=7$)")
    if h_compl is not None and h_fpm is not None:
        axB.plot([h_fpm], [h_compl], "*", color=hc, ms=15, mec="white",
                 mew=0.6, label="Heimdall", zorder=4)
    axB.set_xscale("log")
    axB.set_xlabel("False positives per file")
    axB.set_ylabel("Completeness (%)")
    axB.set_ylim(0, 100)
    axB.grid(alpha=0.25, which="both")
    legB = axB.legend(fontsize=8.5, loc="upper left", frameon=True,
                      framealpha=0.95, edgecolor="0.8", fancybox=False,
                      borderpad=0.6, labelspacing=0.6, handletextpad=0.5,
                      markerscale=1.1)
    legB.get_frame().set_linewidth(0.8)
    axB.set_title("(b)", loc="left")

    fig.tight_layout()
    out_png = os.path.join(root, args.out_dir, "threshold_sweep.png")
    out_pdf = os.path.join(root, args.out_dir, "threshold_sweep.pdf")
    plt.savefig(out_png, dpi=150)
    plt.savefig(out_pdf)
    print(f"\nWrote {out_png}\n      {out_pdf}")

    # Machine-readable dump for the response letter / number pass.
    summary = {f"{t:.1f}": r for t, r in zip(thetas, rows)}
    out_json = os.path.join(root, args.out_dir, "threshold_sweep.json")
    with open(out_json, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"      {out_json}")


if __name__ == "__main__":
    main()
