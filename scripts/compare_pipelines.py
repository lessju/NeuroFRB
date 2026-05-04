"""Compare SDG and Heimdall against the injection truth for a single observation.

Expects ONE directory containing:
    *.fil                   - the input filterbank (used only for metadata; optional)
    *all_candidates.csv     - Heimdall's candidate file (CSV)
    *inj_params.csv         - the injection truth file (CSV)
    *.cand or *_sdg.cand    - SDG's candidate file (tab-separated, our schema)

All outputs (plots and JSON) are written to the same directory.

The match between candidates and injections uses configurable DM and time
tolerances; the defaults (5% DM with a floor of 2 pc/cm^3, 100ms time) work
for typical FRB search configurations but should be checked against the
actual scatter of recovered candidates around each injection.

Usage:
    python compare_pipelines.py /path/to/observation/dir
    python compare_pipelines.py /path/to/observation/dir --dm-tol-pct 10 --time-tol-ms 200

Optional explicit-path flags override the auto-discovery for any of the four files.
"""

import argparse
import csv
import glob
import json
import os
import sys
from dataclasses import dataclass, asdict
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Candidate:
    """One candidate from either pipeline."""
    snr: float
    time_s: float
    dm: float
    width_log2: int = -1   # log2(boxcar samples); -1 if unknown
    label: int = 0          # Heimdall classifier label, 0 = unclassified
    extra: dict = None      # any pipeline-specific fields


@dataclass
class Injection:
    """One injected pulse with known parameters."""
    toa_s: float
    snr: float
    dm: float
    width_s: float          # FWHM_1 from injection params
    shape: str = "SGB"


# ---------------------------------------------------------------------------
# File discovery and parsing
# ---------------------------------------------------------------------------

def auto_discover(dataset_dir: str) -> dict:
    """Find the four expected files in a dataset directory by pattern.

    Returns a dict with keys 'fil', 'heimdall', 'injections', 'sdg'.
    Each value is either a path string or None if not found.
    Raises ValueError if multiple matches are found for any single category.
    """
    def _one(pattern: str, exclude_substr: str = None) -> str:
        matches = sorted(glob.glob(os.path.join(dataset_dir, pattern)))
        if exclude_substr is not None:
            matches = [m for m in matches if exclude_substr not in os.path.basename(m)]
        if len(matches) > 1:
            raise ValueError(
                f"Found {len(matches)} files matching '{pattern}' in {dataset_dir}: "
                f"{[os.path.basename(m) for m in matches]}. "
                f"Use the explicit --{pattern.replace('*', '').replace('.', '-')} "
                f"flag to disambiguate."
            )
        return matches[0] if matches else None

    fil = _one("*.fil")
    heimdall = _one("*all_candidates.csv")
    injections = _one("*inj_params.csv")
    # SDG candidates: any .cand file, but we prefer one that contains '_sdg'
    # if more than one is present.
    sdg_candidates = sorted(glob.glob(os.path.join(dataset_dir, "*.cand")))
    if len(sdg_candidates) > 1:
        sdg_filtered = [s for s in sdg_candidates if "_sdg" in os.path.basename(s)]
        if len(sdg_filtered) == 1:
            sdg = sdg_filtered[0]
        else:
            raise ValueError(
                f"Found {len(sdg_candidates)} .cand files: "
                f"{[os.path.basename(m) for m in sdg_candidates]}. "
                f"Use --sdg-cand to disambiguate."
            )
    else:
        sdg = sdg_candidates[0] if sdg_candidates else None

    return {"fil": fil, "heimdall": heimdall, "injections": injections, "sdg": sdg}


def read_heimdall_csv(path: str) -> list:
    """Read a Heimdall all_candidates.csv file.

    Schema: file, snr, width, dm, label, stime, chan_mask_path, num_files
    where 'width' is log2(boxcar samples) and 'stime' is the candidate time in seconds.
    Returns a list of Candidate.
    """
    out = []
    with open(path) as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                out.append(Candidate(
                    snr=float(row["snr"]),
                    time_s=float(row["stime"]),
                    dm=float(row["dm"]),
                    width_log2=int(row["width"]),
                    label=int(row["label"]),
                    extra={"file": row.get("file", "")},
                ))
            except (KeyError, ValueError):
                # Skip malformed rows silently — Heimdall sometimes emits them
                continue
    return out


def read_sdg_cand(path: str) -> list:
    """Read an SDG .cand file written by run_pipeline_on_fil.py.

    Schema (tab-separated):
        snr  sample_number  time_s  boxcar_log2  dm_idx  dm  members  first_sample  last_sample
    """
    out = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 6:
                continue
            try:
                out.append(Candidate(
                    snr=float(parts[0]),
                    time_s=float(parts[2]),
                    dm=float(parts[5]),
                    width_log2=int(parts[3]),
                    label=0,
                    extra={
                        "sample_number": int(parts[1]),
                        "dm_idx": int(parts[4]),
                        "members": int(parts[6]) if len(parts) > 6 else 1,
                        "first_sample": int(parts[7]) if len(parts) > 7 else int(parts[1]),
                        "last_sample": int(parts[8]) if len(parts) > 8 else int(parts[1]),
                    },
                ))
            except (ValueError, IndexError):
                continue
    return out


def read_injections_csv(path: str) -> list:
    """Read an injection truth CSV.

    Expects columns: TOA, SNR, DM, SHAPE, FWHM_1, ...
    """
    out = []
    with open(path) as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                out.append(Injection(
                    toa_s=float(row["TOA"]),
                    snr=float(row["SNR"]),
                    dm=float(row["DM"]),
                    width_s=float(row["FWHM_1"]),
                    shape=row.get("SHAPE", "SGB"),
                ))
            except (KeyError, ValueError):
                continue
    return out


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

def match_candidates(
    candidates: list,
    injections: list,
    dm_tol_pct: float = 5.0,
    dm_tol_floor: float = 2.0,
    time_tol_ms: float = 100.0,
) -> dict:
    """Match candidates to injections.

    A candidate matches an injection if both DM and time are within tolerance.
    DM tolerance is max(dm_tol_pct% of injected DM, dm_tol_floor pc/cm^3).
    Time tolerance is fixed at time_tol_ms.

    Each candidate is associated with at most one injection (the closest by
    fractional DM error among matches). Each injection may absorb multiple
    candidates; the "best" candidate for the injection is the one with the
    highest reported SNR among its matches.

    Returns dict with:
        per_injection: list of dicts (one per injection) with keys
            'injection', 'detected', 'best_candidate', 'all_candidates',
            'n_matched_candidates'
        per_candidate: list of dicts (one per candidate) with keys
            'candidate', 'matched', 'matched_injection_idx'
        true_positives: candidates that matched
        false_positives: candidates that did not match
        completeness: fraction of injections detected
        n_injections, n_candidates, n_tp, n_fp
    """
    n_inj = len(injections)
    n_cand = len(candidates)
    cand_match_inj_idx = [None] * n_cand
    inj_matched_cands = [[] for _ in range(n_inj)]

    for ci, cand in enumerate(candidates):
        best_inj = None
        best_dm_err = float("inf")
        for ii, inj in enumerate(injections):
            dm_tol = max(dm_tol_pct / 100.0 * inj.dm, dm_tol_floor)
            dm_err = abs(cand.dm - inj.dm)
            time_err_ms = abs(cand.time_s - inj.toa_s) * 1000.0
            if dm_err <= dm_tol and time_err_ms <= time_tol_ms:
                # Use fractional DM error as the tiebreaker
                frac_err = dm_err / max(inj.dm, 1e-3)
                if frac_err < best_dm_err:
                    best_dm_err = frac_err
                    best_inj = ii
        if best_inj is not None:
            cand_match_inj_idx[ci] = best_inj
            inj_matched_cands[best_inj].append(ci)

    per_injection = []
    for ii, inj in enumerate(injections):
        matched_cand_ids = inj_matched_cands[ii]
        if matched_cand_ids:
            best_ci = max(matched_cand_ids, key=lambda c: candidates[c].snr)
            best_cand = candidates[best_ci]
            per_injection.append({
                "injection": asdict(inj),
                "detected": True,
                "best_candidate": {
                    "snr": best_cand.snr,
                    "dm": best_cand.dm,
                    "time_s": best_cand.time_s,
                    "width_log2": best_cand.width_log2,
                    "dm_err": best_cand.dm - inj.dm,
                    "time_err_ms": (best_cand.time_s - inj.toa_s) * 1000.0,
                },
                "n_matched_candidates": len(matched_cand_ids),
            })
        else:
            per_injection.append({
                "injection": asdict(inj),
                "detected": False,
                "best_candidate": None,
                "n_matched_candidates": 0,
            })

    n_tp = sum(1 for ci in cand_match_inj_idx if ci is not None)
    n_fp = n_cand - n_tp
    n_detected = sum(1 for r in per_injection if r["detected"])

    return {
        "per_injection": per_injection,
        "n_injections": n_inj,
        "n_candidates": n_cand,
        "n_tp": n_tp,
        "n_fp": n_fp,
        "completeness": n_detected / max(1, n_inj),
        "fp_count": n_fp,
        "cand_match_inj_idx": cand_match_inj_idx,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _color_heim(): return "tab:red"
def _color_sdg(): return "tab:green"
def _color_inj(): return "black"


def plot_dm_time_scatter(ax, heim_cands, sdg_cands, injections, dm_tol_pct,
                          time_tol_ms):
    """All candidates and injections in (time, DM) space."""
    if heim_cands:
        h_t = [c.time_s for c in heim_cands]
        h_dm = [c.dm for c in heim_cands]
        h_snr = [c.snr for c in heim_cands]
        ax.scatter(h_t, h_dm, s=[max(15, 6 * s) for s in h_snr],
                    c=_color_heim(), alpha=0.45, label=f"Heimdall ({len(heim_cands)})",
                    edgecolors="none")
    if sdg_cands:
        s_t = [c.time_s for c in sdg_cands]
        s_dm = [c.dm for c in sdg_cands]
        s_snr = [c.snr for c in sdg_cands]
        ax.scatter(s_t, s_dm, s=[max(15, 6 * s) for s in s_snr],
                    c=_color_sdg(), alpha=0.45, label=f"SDG ({len(sdg_cands)})",
                    marker="s", edgecolors="none")
    inj_t = [i.toa_s for i in injections]
    inj_dm = [i.dm for i in injections]
    ax.scatter(inj_t, inj_dm, s=120, marker="x", c=_color_inj(),
                label=f"injections ({len(injections)})", linewidths=1.8, zorder=10)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("DM (pc cm$^{-3}$)")
    ax.set_yscale("symlog", linthresh=10)
    ax.set_title("Candidates and injections in DM–time space\n"
                  "(marker size $\\propto$ S/N)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="best", fontsize=8)


def plot_recovery_accuracy(ax_dm, ax_time, heim_match, sdg_match):
    """Recovered DM/time vs injected for detected injections."""
    for label, match, color, marker in [
        ("Heimdall", heim_match, _color_heim(), "o"),
        ("SDG", sdg_match, _color_sdg(), "s"),
    ]:
        true_dm, rec_dm, true_t, rec_t = [], [], [], []
        for r in match["per_injection"]:
            if r["detected"]:
                true_dm.append(r["injection"]["dm"])
                rec_dm.append(r["best_candidate"]["dm"])
                true_t.append(r["injection"]["toa_s"])
                rec_t.append(r["best_candidate"]["time_s"])
        if not true_dm:
            continue
        ax_dm.scatter(true_dm, rec_dm, c=color, alpha=0.7, marker=marker, label=label)
        ax_time.scatter(true_t, rec_t, c=color, alpha=0.7, marker=marker, label=label)

    # 1:1 lines
    if any(r["detected"] for r in heim_match["per_injection"]) or \
            any(r["detected"] for r in sdg_match["per_injection"]):
        all_dm = [r["injection"]["dm"] for r in heim_match["per_injection"]]
        all_t = [r["injection"]["toa_s"] for r in heim_match["per_injection"]]
        ax_dm.plot([min(all_dm), max(all_dm)], [min(all_dm), max(all_dm)],
                    "k--", alpha=0.4)
        ax_time.plot([min(all_t), max(all_t)], [min(all_t), max(all_t)],
                      "k--", alpha=0.4)

    ax_dm.set_xlabel("Injected DM (pc cm$^{-3}$)")
    ax_dm.set_ylabel("Recovered DM (pc cm$^{-3}$)")
    ax_dm.set_xscale("log")
    ax_dm.set_yscale("log")
    ax_dm.set_title("DM recovery")
    ax_dm.grid(alpha=0.3, which="both")
    ax_dm.legend(fontsize=8)
    ax_time.set_xlabel("Injected TOA (s)")
    ax_time.set_ylabel("Recovered time (s)")
    ax_time.set_title("Time recovery")
    ax_time.grid(alpha=0.3)
    ax_time.legend(fontsize=8)


def plot_completeness_vs_snr(ax, injections, heim_match, sdg_match,
                                snr_bins):
    """Bin injections by SNR; show fraction detected by each pipeline per bin."""
    # Determine which injections were detected by each pipeline
    inj_snrs = np.array([i.snr for i in injections])
    heim_det = np.array([r["detected"] for r in heim_match["per_injection"]])
    sdg_det = np.array([r["detected"] for r in sdg_match["per_injection"]])

    # Compute per-bin completeness
    bin_centers = 0.5 * (snr_bins[:-1] + snr_bins[1:])
    heim_completeness = []
    sdg_completeness = []
    bin_counts = []
    for lo, hi in zip(snr_bins[:-1], snr_bins[1:]):
        mask = (inj_snrs >= lo) & (inj_snrs < hi)
        n = mask.sum()
        bin_counts.append(int(n))
        if n == 0:
            heim_completeness.append(np.nan)
            sdg_completeness.append(np.nan)
            continue
        heim_completeness.append(heim_det[mask].mean())
        sdg_completeness.append(sdg_det[mask].mean())

    # Plot as step lines, with per-bin counts shown above
    width = 0.4 * (snr_bins[1] - snr_bins[0])
    ax.bar(bin_centers - width / 2, heim_completeness, width=width,
            color=_color_heim(), alpha=0.6, label="Heimdall")
    ax.bar(bin_centers + width / 2, sdg_completeness, width=width,
            color=_color_sdg(), alpha=0.6, label="SDG")

    for x, n in zip(bin_centers, bin_counts):
        if n > 0:
            ax.text(x, 1.02, f"n={n}", ha="center", fontsize=7, color="black")
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("Injected S/N")
    ax.set_ylabel("Completeness")
    ax.set_title(f"Completeness vs injected S/N (n={len(injections)} injections)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")


def plot_snr_recovery(ax, heim_match, sdg_match):
    """Recovered SNR vs injected, for detected injections."""
    for label, match, color, marker in [
        ("Heimdall", heim_match, _color_heim(), "o"),
        ("SDG", sdg_match, _color_sdg(), "s"),
    ]:
        x, y = [], []
        for r in match["per_injection"]:
            if r["detected"]:
                x.append(r["injection"]["snr"])
                y.append(r["best_candidate"]["snr"])
        if x:
            ax.scatter(x, y, c=color, marker=marker, alpha=0.7, label=label)
    if ax.collections:
        all_x = [pt[0] for c in ax.collections for pt in c.get_offsets()]
        all_y = [pt[1] for c in ax.collections for pt in c.get_offsets()]
        if all_x and all_y:
            lo = min(min(all_x), min(all_y))
            hi = max(max(all_x), max(all_y))
            ax.plot([lo, hi], [lo, hi], "k--", alpha=0.4, label="1:1")
    ax.set_xlabel("Injected S/N")
    ax.set_ylabel("Recovered S/N")
    ax.set_title("S/N recovery")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


def plot_fp_snr_distribution(ax, heim_cands, sdg_cands, heim_match, sdg_match):
    """Distribution of false-positive S/N for each pipeline (log-x)."""
    heim_fp_snrs = [
        heim_cands[ci].snr for ci, m in enumerate(heim_match["cand_match_inj_idx"])
        if m is None
    ]
    sdg_fp_snrs = [
        sdg_cands[ci].snr for ci, m in enumerate(sdg_match["cand_match_inj_idx"])
        if m is None
    ]
    all_snrs = heim_fp_snrs + sdg_fp_snrs
    if not all_snrs:
        ax.text(0.5, 0.5, "no false positives", ha="center", va="center",
                  transform=ax.transAxes)
        return
    snr_max = max(all_snrs)
    snr_min = max(1.0, min(all_snrs))
    bins = np.linspace(snr_min, snr_max * 1.05, 25)
    ax.hist(heim_fp_snrs, bins=bins, alpha=0.55, color=_color_heim(),
              label=f"Heimdall ({len(heim_fp_snrs)} FPs)")
    ax.hist(sdg_fp_snrs, bins=bins, alpha=0.55, color=_color_sdg(),
              label=f"SDG ({len(sdg_fp_snrs)} FPs)")
    ax.set_xlabel("Reported S/N")
    ax.set_ylabel("Number of false positives")
    ax.set_title("False-positive S/N distribution")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset_dir")
    p.add_argument("--fil", default=None,
                    help="Explicit path to .fil (overrides auto-discovery)")
    p.add_argument("--heimdall-csv", default=None,
                    help="Explicit path to *all_candidates.csv")
    p.add_argument("--injections-csv", default=None,
                    help="Explicit path to *inj_params.csv")
    p.add_argument("--sdg-cand", default=None,
                    help="Explicit path to SDG .cand file")
    p.add_argument("--dm-tol-pct", type=float, default=5.0,
                    help="DM matching tolerance in %%")
    p.add_argument("--dm-tol-floor", type=float, default=2.0,
                    help="Absolute DM matching floor in pc/cm^3")
    p.add_argument("--time-tol-ms", type=float, default=100.0,
                    help="Time matching tolerance in ms")
    p.add_argument("--heimdall-label-filter", type=int, default=None,
                    help="If set, drop Heimdall candidates with label != this value")
    p.add_argument("--snr-bins", type=str, default="3,5,8,12,20,40",
                    help="Comma-separated SNR bin edges for the completeness plot")
    p.add_argument("--output-prefix", default="comparison",
                    help="Prefix for output files (placed in dataset_dir)")
    args = p.parse_args()

    if not os.path.isdir(args.dataset_dir):
        print(f"Not a directory: {args.dataset_dir}", file=sys.stderr)
        sys.exit(1)

    discovered = auto_discover(args.dataset_dir)
    fil_path = args.fil or discovered["fil"]
    heim_path = args.heimdall_csv or discovered["heimdall"]
    inj_path = args.injections_csv or discovered["injections"]
    sdg_path = args.sdg_cand or discovered["sdg"]

    print(f"Dataset directory: {args.dataset_dir}")
    print(f"  Filterbank:    {os.path.basename(fil_path) if fil_path else '(none — metadata only, OK)'}")
    print(f"  Heimdall CSV:  {os.path.basename(heim_path) if heim_path else 'NOT FOUND'}")
    print(f"  Injections:    {os.path.basename(inj_path) if inj_path else 'NOT FOUND'}")
    print(f"  SDG cand:      {os.path.basename(sdg_path) if sdg_path else 'NOT FOUND'}")

    missing = []
    if heim_path is None: missing.append("Heimdall *all_candidates.csv")
    if inj_path is None: missing.append("injection *inj_params.csv")
    if sdg_path is None: missing.append("SDG *.cand")
    if missing:
        print(f"\nMissing required input(s): {missing}", file=sys.stderr)
        sys.exit(1)

    # Load inputs
    heim_cands = read_heimdall_csv(heim_path)
    sdg_cands = read_sdg_cand(sdg_path)
    injections = read_injections_csv(inj_path)
    print(f"\nLoaded {len(heim_cands)} Heimdall candidates, "
            f"{len(sdg_cands)} SDG candidates, {len(injections)} injections")

    # Optional Heimdall label filter
    if args.heimdall_label_filter is not None:
        before = len(heim_cands)
        heim_cands = [c for c in heim_cands if c.label == args.heimdall_label_filter]
        print(f"  Heimdall label filter: kept {len(heim_cands)}/{before} "
                f"(label == {args.heimdall_label_filter})")

    # Match
    heim_match = match_candidates(
        heim_cands, injections,
        dm_tol_pct=args.dm_tol_pct, dm_tol_floor=args.dm_tol_floor,
        time_tol_ms=args.time_tol_ms,
    )
    sdg_match = match_candidates(
        sdg_cands, injections,
        dm_tol_pct=args.dm_tol_pct, dm_tol_floor=args.dm_tol_floor,
        time_tol_ms=args.time_tol_ms,
    )

    # Print headline metrics and per-injection table
    print("\n=== Headline metrics ===")
    print(f"  Heimdall: completeness {heim_match['completeness']*100:.1f}% "
            f"({sum(r['detected'] for r in heim_match['per_injection'])}/"
            f"{len(injections)}), {heim_match['fp_count']} false positives "
            f"out of {heim_match['n_candidates']} candidates")
    print(f"  SDG:      completeness {sdg_match['completeness']*100:.1f}% "
            f"({sum(r['detected'] for r in sdg_match['per_injection'])}/"
            f"{len(injections)}), {sdg_match['fp_count']} false positives "
            f"out of {sdg_match['n_candidates']} candidates")

    print("\n=== Per-injection detection table ===")
    print(f"{'#':>2}  {'TOA(s)':>7}  {'DM':>8}  {'inj_SNR':>7}  {'W(ms)':>6}  "
            f"{'Heim':>6}  {'SDG':>6}  {'Heim_dDM':>9}  {'SDG_dDM':>9}")
    for ii, r_h, r_s in zip(range(len(injections)),
                              heim_match["per_injection"],
                              sdg_match["per_injection"]):
        inj = injections[ii]
        h_str = f"{r_h['best_candidate']['snr']:.1f}" if r_h["detected"] else "miss"
        s_str = f"{r_s['best_candidate']['snr']:.1f}" if r_s["detected"] else "miss"
        h_dm = (f"{r_h['best_candidate']['dm_err']:+.1f}"
                if r_h["detected"] else "—")
        s_dm = (f"{r_s['best_candidate']['dm_err']:+.1f}"
                if r_s["detected"] else "—")
        print(f"{ii+1:>2}  {inj.toa_s:>7.2f}  {inj.dm:>8.2f}  {inj.snr:>7.2f}  "
                f"{inj.width_s*1000:>6.2f}  {h_str:>6}  {s_str:>6}  "
                f"{h_dm:>9}  {s_dm:>9}")

    # Save JSON summary
    summary = {
        "dataset_dir": args.dataset_dir,
        "files": {
            "fil": os.path.basename(fil_path) if fil_path else None,
            "heimdall": os.path.basename(heim_path),
            "injections": os.path.basename(inj_path),
            "sdg": os.path.basename(sdg_path),
        },
        "matching_tolerances": {
            "dm_tol_pct": args.dm_tol_pct,
            "dm_tol_floor": args.dm_tol_floor,
            "time_tol_ms": args.time_tol_ms,
        },
        "heimdall_label_filter": args.heimdall_label_filter,
        "n_injections": len(injections),
        "heimdall": {
            "n_candidates": heim_match["n_candidates"],
            "completeness": heim_match["completeness"],
            "fp_count": heim_match["fp_count"],
            "per_injection": [
                {**r, "injection": r["injection"]}
                for r in heim_match["per_injection"]
            ],
        },
        "sdg": {
            "n_candidates": sdg_match["n_candidates"],
            "completeness": sdg_match["completeness"],
            "fp_count": sdg_match["fp_count"],
            "per_injection": [
                {**r, "injection": r["injection"]}
                for r in sdg_match["per_injection"]
            ],
        },
        "fp_reduction_factor": (
            heim_match["fp_count"] / max(1, sdg_match["fp_count"])
        ),
    }
    json_path = os.path.join(args.dataset_dir, f"{args.output_prefix}.json")
    with open(json_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nJSON summary saved to {json_path}")

    # Build the figure: 3x2 grid
    fig = plt.figure(figsize=(13, 12))
    gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.28)

    # Top row (full-width): DM-time scatter
    ax_dt = fig.add_subplot(gs[0, :])
    plot_dm_time_scatter(
        ax_dt, heim_cands, sdg_cands, injections,
        args.dm_tol_pct, args.time_tol_ms,
    )

    # Middle row: completeness vs SNR (left), SNR recovery (right)
    ax_comp = fig.add_subplot(gs[1, 0])
    snr_bins = np.array([float(s) for s in args.snr_bins.split(",")])
    plot_completeness_vs_snr(ax_comp, injections, heim_match, sdg_match,
                                snr_bins)
    ax_snrrec = fig.add_subplot(gs[1, 1])
    plot_snr_recovery(ax_snrrec, heim_match, sdg_match)

    # Bottom row: DM recovery (left), time recovery and FP histogram (right side, split)
    ax_dmrec = fig.add_subplot(gs[2, 0])
    ax_trec = fig.add_subplot(gs[2, 1])
    plot_recovery_accuracy(ax_dmrec, ax_trec, heim_match, sdg_match)

    fig.suptitle(
        f"SDG vs Heimdall comparison — {os.path.basename(args.dataset_dir)}\n"
        f"Tolerances: DM ±{args.dm_tol_pct}% (floor {args.dm_tol_floor}), "
        f"time ±{args.time_tol_ms}ms",
        fontsize=11,
    )
    fig_path = os.path.join(args.dataset_dir, f"{args.output_prefix}.png")
    fig.savefig(fig_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Main plot saved to {fig_path}")

    # Second figure: FP S/N distribution (separate so it's not crammed)
    fig2, ax_fp = plt.subplots(1, 1, figsize=(8, 5))
    plot_fp_snr_distribution(ax_fp, heim_cands, sdg_cands, heim_match, sdg_match)
    fig2.tight_layout()
    fp_path = os.path.join(args.dataset_dir, f"{args.output_prefix}_fp_snr.png")
    fig2.savefig(fp_path, dpi=120)
    plt.close(fig2)
    print(f"FP plot saved to {fp_path}")

    # Optional CSV export of per-injection table for spreadsheet-friendly review
    csv_path = os.path.join(args.dataset_dir, f"{args.output_prefix}_per_injection.csv")
    with open(csv_path, "w") as fh:
        fh.write("idx,toa_s,dm,inj_snr,width_ms,"
                  "heim_detected,heim_snr,heim_dm,heim_dm_err,heim_time_err_ms,"
                  "sdg_detected,sdg_snr,sdg_dm,sdg_dm_err,sdg_time_err_ms\n")
        for ii, r_h, r_s in zip(range(len(injections)),
                                  heim_match["per_injection"],
                                  sdg_match["per_injection"]):
            inj = injections[ii]
            row = [
                ii + 1, inj.toa_s, inj.dm, inj.snr, inj.width_s * 1000,
                int(r_h["detected"]),
                r_h["best_candidate"]["snr"] if r_h["detected"] else "",
                r_h["best_candidate"]["dm"] if r_h["detected"] else "",
                r_h["best_candidate"]["dm_err"] if r_h["detected"] else "",
                r_h["best_candidate"]["time_err_ms"] if r_h["detected"] else "",
                int(r_s["detected"]),
                r_s["best_candidate"]["snr"] if r_s["detected"] else "",
                r_s["best_candidate"]["dm"] if r_s["detected"] else "",
                r_s["best_candidate"]["dm_err"] if r_s["detected"] else "",
                r_s["best_candidate"]["time_err_ms"] if r_s["detected"] else "",
            ]
            fh.write(",".join(str(x) for x in row) + "\n")
    print(f"Per-injection CSV saved to {csv_path}")


if __name__ == "__main__":
    main()