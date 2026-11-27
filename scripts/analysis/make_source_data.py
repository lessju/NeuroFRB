#!/usr/bin/env python3
"""
Generate Source Data (CSV) for the data-bearing figures, as required by the
journal. Writes one CSV per figure panel into <out-dir> (default paper/Source_Data).

Covered:
  Figure 5 (validation)        panels a, b, c (completeness vs S/N, width, DM),
                               e (DM residual profile), f (false positives per file)
  Supplementary Figure 1       FDMT spike-input sensitivity loss (copied)
  Supplementary Figure 2       completeness vs false-positive trade-off vs threshold

Figures 1-4 are schematic or single-pulse illustrations; Figure 3's measured
points and Figure 4's planes are produced deterministically by their own scripts.

Usage:
    python scripts/analysis/make_source_data.py [--out-dir paper/Source_Data]
"""

import argparse
import csv
import glob
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

# Same bins as scripts/analysis/injection_statistics.py (Figure 5).
SNR_BINS = np.array([3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], dtype=float)
DM_BINS = np.logspace(np.log10(20), np.log10(3000), 12)
WIDTH_BINS = np.logspace(np.log10(0.4), np.log10(150), 12)
DM_BINS_RES = np.logspace(np.log10(20), np.log10(3000), 9)

DIRS = {
    "float": "comparisons/delta_channel5",
    "graded": "comparisons/graded_delta",
    "binary": "comparisons/binary_thr7",
}


def load(root):
    """Return dict of arrays for SND and Heimdall: dm, snr, width, detected, plus
    per-TP dm-error, and per-file false-positive counts."""
    dm, snr, wid, det = [], [], [], []
    hdm, hsnr, hwid, hdet = [], [], [], []
    tp_dm, tp_err = [], []
    fp_file, hfp_file = [], []
    for p in sorted(glob.glob(os.path.join(ROOT, root, "*", "comparison.json"))):
        d = json.load(open(p))
        s = d["snd"]
        fp_file.append(s["fp_count"])
        for t in s["true_positives"]:
            dm.append(t["inj_dm"]); snr.append(t["inj_snr"]); wid.append(t["inj_width_ms"]); det.append(1)
            tp_dm.append(t["inj_dm"]); tp_err.append(t["dm_err_pct"])
        for m in s["missed_injections"]:
            dm.append(m["dm"]); snr.append(m["snr"]); wid.append(m["width_ms"]); det.append(0)
        h = d.get("heimdall")
        if h:
            hfp_file.append(h["fp_count"])
            for t in h["true_positives"]:
                hdm.append(t["inj_dm"]); hsnr.append(t["inj_snr"]); hwid.append(t["inj_width_ms"]); hdet.append(1)
            for m in h["missed_injections"]:
                hdm.append(m["dm"]); hsnr.append(m["snr"]); hwid.append(m["width_ms"]); hdet.append(0)
    arr = lambda x: np.asarray(x, dtype=float)
    return dict(dm=arr(dm), snr=arr(snr), wid=arr(wid), det=arr(det).astype(bool),
                hdm=arr(hdm), hsnr=arr(hsnr), hwid=arr(hwid), hdet=arr(hdet).astype(bool),
                tp_dm=arr(tp_dm), tp_err=arr(tp_err),
                fp_file=arr(fp_file), hfp_file=arr(hfp_file))


def binned_comp(values, detected, bins):
    n_tot = np.histogram(values, bins=bins)[0].astype(float)
    n_det = np.histogram(values[detected], bins=bins)[0].astype(float)
    comp = np.where(n_tot > 0, n_det / n_tot, np.nan)
    err = np.where(n_tot > 0, np.sqrt(comp * (1 - comp) / np.maximum(n_tot, 1)), np.nan)
    cen = 0.5 * (bins[:-1] + bins[1:])
    return cen, comp, err, n_tot


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def panel_completeness(data, out_dir, name, xkey, bins, xlabel):
    """Write a completeness-vs-x panel CSV for all modes + Heimdall."""
    cols = {}
    for mode, d in data.items():
        cen, comp, err, ntot = binned_comp(d[xkey], d["det"], bins)
        cols[mode] = (comp, err, ntot)
    # Heimdall from the float run
    f = data["float"]
    hx = {"snr": f["hsnr"], "wid": f["hwid"], "dm": f["hdm"]}[xkey]
    _, hcomp, herr, _ = binned_comp(hx, f["hdet"], bins)
    header = [xlabel]
    for m in ("float", "graded", "binary"):
        header += [f"{m}_completeness", f"{m}_stderr", f"{m}_n"]
    header += ["heimdall_completeness", "heimdall_stderr"]
    rows = []
    for i, c in enumerate(cen):
        row = [c]
        for m in ("float", "graded", "binary"):
            comp, err, ntot = cols[m]
            row += [comp[i], err[i], int(ntot[i])]
        row += [hcomp[i], herr[i]]
        rows.append(row)
    write_csv(os.path.join(out_dir, name), header, rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join("paper", "Source_Data"))
    args = ap.parse_args()
    out_dir = os.path.join(ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    data = {m: load(root) for m, root in DIRS.items()}

    # Figure 5a,b,c
    panel_completeness(data, out_dir, "Figure5a_completeness_vs_SNR.csv", "snr", SNR_BINS, "injected_SNR_bin_centre")
    panel_completeness(data, out_dir, "Figure5b_completeness_vs_width.csv", "wid", WIDTH_BINS, "injected_width_ms_bin_centre")
    panel_completeness(data, out_dir, "Figure5c_completeness_vs_DM.csv", "dm", DM_BINS, "injected_DM_bin_centre")

    # Figure 5e: float DM residual profile (median, 16th, 84th percentile)
    f = data["float"]
    cen = 0.5 * (DM_BINS_RES[:-1] + DM_BINS_RES[1:])
    rows = []
    for i in range(len(DM_BINS_RES) - 1):
        v = f["tp_err"][(f["tp_dm"] >= DM_BINS_RES[i]) & (f["tp_dm"] < DM_BINS_RES[i + 1])]
        if len(v) >= 3:
            rows.append([cen[i], np.median(v), np.percentile(v, 16), np.percentile(v, 84), len(v)])
        else:
            rows.append([cen[i], "", "", "", len(v)])
    write_csv(os.path.join(out_dir, "Figure5e_DM_residual_profile.csv"),
              ["injected_DM_bin_centre", "median_DM_error_pct", "pct16_DM_error", "pct84_DM_error", "n_matched"], rows)

    # Figure 5f: false positives per file
    maxn = max(len(data["float"]["fp_file"]), len(data["float"]["hfp_file"]))
    rows = []
    for i in range(maxn):
        row = [i + 1]
        for m in ("float", "graded", "binary"):
            fp = data[m]["fp_file"]
            row.append(int(fp[i]) if i < len(fp) else "")
        hf = data["float"]["hfp_file"]
        row.append(int(hf[i]) if i < len(hf) else "")
        rows.append(row)
    write_csv(os.path.join(out_dir, "Figure5f_false_positives_per_file.csv"),
              ["file_index", "float_fp", "graded_fp", "binary_fp", "heimdall_fp"], rows)

    # Supplementary Figure 1 (FDMT) — copy existing CSV
    src = os.path.join(ROOT, "scripts", "analysis", "fdmt_spike_loss.csv")
    if os.path.exists(src):
        shutil.copy(src, os.path.join(out_dir, "SupplementaryFigure1_FDMT_spike_loss.csv"))

    # Supplementary Figure 2 (threshold sweep) — from JSON
    js = os.path.join(ROOT, "scripts", "analysis", "threshold_sweep.json")
    if os.path.exists(js):
        d = json.load(open(js))
        rows = [[float(k), v["completeness"], v["fp_mean"], v["fp_total"]]
                for k, v in sorted(d.items(), key=lambda kv: float(kv[0]))]
        write_csv(os.path.join(out_dir, "SupplementaryFigure2_threshold_sweep.csv"),
                  ["detection_threshold", "binary_completeness_pct", "binary_fp_per_file", "binary_fp_total"], rows)

    print("Wrote source data to", out_dir)
    for fn in sorted(os.listdir(out_dir)):
        print("  ", fn)


if __name__ == "__main__":
    main()
