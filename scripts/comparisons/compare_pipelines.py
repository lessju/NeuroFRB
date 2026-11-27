"""Per-file SND vs Heimdall comparison over a batch_run_pipeline output directory.

For each per-file subdirectory produced by batch_run_pipeline, locates:
  snd_candidates.cand       — SND pipeline output
  *_all_candidates*         — Heimdall candidate CSV (symlinked by batch script)
  *_inj_params.csv          — injection truth CSV

Outputs into each subdirectory:
  comparison.json           — per-injection TP/FP/missed detail
  comparison.png            — 4-panel per-file summary plot

Skips subdirectories that already have comparison.json (use --force to redo).

Usage:
    python scripts/compare_pipelines.py <batch_output_dir> [options]
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from _analysis_utils import (
    Injection,
    load_heimdall_candidates_csv,
    load_injections_csv,
    match_candidates_to_injections,
)
from neurofrb import Instrument, read_candidates_cand_format

_COLORS = {"snd": "tab:green", "heimdall": "tab:red"}


# ---------------------------------------------------------------------------
# Per-file helpers
# ---------------------------------------------------------------------------

def _find_file(subdir: Path, glob: str) -> Path | None:
    matches = list(subdir.glob(glob))
    return matches[0] if matches else None


def _cand_pulse_width(cand) -> int:
    """Return pulse width in samples for any candidate type."""
    if hasattr(cand, "pulse_width_samples") and cand.pulse_width_samples > 0:
        return int(cand.pulse_width_samples)
    if hasattr(cand, "boxcar_log2") and cand.boxcar_log2 >= 0:
        return int(2 ** cand.boxcar_log2)
    return 0


def _serialise_result(match_result: dict, n_cands: int) -> dict:
    tps = []
    for cand, inj in match_result["true_positives"]:
        tps.append({
            "inj_dm": inj.dm,
            "inj_t0_s": inj.t0_s,
            "inj_snr": inj.snr,
            "inj_width_ms": inj.width_ms,
            "cand_dm": cand.dm,
            "cand_time_s": cand.time_s,
            "cand_snr": cand.snr,
            "cand_pulse_width_samples": _cand_pulse_width(cand),
            "dm_err_pct": (cand.dm - inj.dm) / max(1e-3, inj.dm) * 100.0,
            "time_err_ms": (cand.time_s - inj.t0_s) * 1000.0,
        })
    return {
        "n_candidates": n_cands,
        "n_tp": match_result["n_tp"],
        "completeness": match_result["completeness"],
        "fp_count": match_result["fp_count"],
        "true_positives": tps,
        "missed_injections": [
            {"dm": inj.dm, "t0_s": inj.t0_s, "snr": inj.snr, "width_ms": inj.width_ms}
            for inj in match_result["missed_injections"]
        ],
        "false_positives": [
            {"dm": c.dm, "time_s": c.time_s, "snr": c.snr,
             "pulse_width_samples": _cand_pulse_width(c)}
            for c in match_result["false_positives"]
        ],
    }


def _plot_comparison(subdir: Path, injections: list, sdg_res: dict,
                     heim_res: dict | None, out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    fig.suptitle(subdir.name, fontsize=11)

    # --- Panel 1: DM recovery scatter ---
    ax = axes[0, 0]
    inj_dms = [inj.dm for inj in injections]
    dm_min, dm_max = min(inj_dms), max(inj_dms)
    ax.plot([dm_min, dm_max], [dm_min, dm_max], "k--", alpha=0.4, lw=1)
    for label, res, col in [("Heimdall", heim_res, _COLORS["heimdall"]),
                            ("SND", sdg_res, _COLORS["snd"])]:
        if res is None:
            continue
        if res["true_positives"]:
            ax.scatter(
                [tp["inj_dm"] for tp in res["true_positives"]],
                [tp["cand_dm"] for tp in res["true_positives"]],
                label=label, color=col, alpha=0.7, s=30,
            )
    ax.set_xlabel("Injected DM (pc/cm³)")
    ax.set_ylabel("Recovered DM (pc/cm³)")
    ax.set_title("DM recovery")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # --- Panel 2: DM vs Time scatter (all candidates + injections) ---
    ax = axes[0, 1]
    # Injections as stars, size proportional to injected SNR
    ax.scatter(
        [inj.t0_s for inj in injections],
        [inj.dm for inj in injections],
        s=[max(20, inj.snr ** 2) for inj in injections],
        marker="*", color="gold", edgecolors="k", linewidths=0.5,
        zorder=5, label="Injections", alpha=0.9,
    )
    for label, res, col in [("Heimdall", heim_res, _COLORS["heimdall"]),
                            ("SND", sdg_res, _COLORS["snd"])]:
        if res is None:
            continue
        # TPs: filled
        if res["true_positives"]:
            ax.scatter(
                [tp["cand_time_s"] for tp in res["true_positives"]],
                [tp["cand_dm"] for tp in res["true_positives"]],
                s=[max(10, tp["cand_snr"] ** 1.5) for tp in res["true_positives"]],
                color=col, alpha=0.8, zorder=4, label=f"{label} TP",
            )
        # FPs: hollow
        if res["false_positives"]:
            ax.scatter(
                [fp["time_s"] for fp in res["false_positives"]],
                [fp["dm"] for fp in res["false_positives"]],
                s=[max(8, fp["snr"] ** 1.5) for fp in res["false_positives"]],
                facecolors="none", edgecolors=col, linewidths=0.8,
                alpha=0.5, zorder=3, label=f"{label} FP",
            )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("DM (pc/cm³)")
    ax.set_title("DM vs Time  (size ∝ SNR,  filled=TP  hollow=FP)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)

    # --- Panel 3: Detection matrix (injection × pipeline) ---
    ax = axes[1, 0]
    sorted_injs = sorted(injections, key=lambda x: x.snr)
    pipelines = [("SND", sdg_res), ("Heimdall", heim_res)]
    pipelines = [(lbl, r) for lbl, r in pipelines if r is not None]
    matrix = np.zeros((len(sorted_injs), len(pipelines)))
    for pi, (_, res) in enumerate(pipelines):
        detected_dms = {tp["inj_dm"] for tp in res["true_positives"]}
        for ii, inj in enumerate(sorted_injs):
            matrix[ii, pi] = 1.0 if inj.dm in detected_dms else 0.0
    im = ax.imshow(matrix.T, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1,
                   interpolation="nearest")
    ax.set_yticks(range(len(pipelines)))
    ax.set_yticklabels([lbl for lbl, _ in pipelines])
    ax.set_xlabel("Injection (sorted by SNR)")
    ax.set_xticks(range(len(sorted_injs)))
    ax.set_xticklabels([f"{inj.snr:.1f}" for inj in sorted_injs],
                       rotation=45, ha="right", fontsize=7)
    ax.set_title("Detected (green) / missed (red) per injection SNR")

    # --- Panel 4: FP SNR histogram ---
    ax = axes[1, 1]
    for label, res, col in [("Heimdall", heim_res, _COLORS["heimdall"]),
                            ("SND", sdg_res, _COLORS["snd"])]:
        if res is None:
            continue
        fp_snrs = [c["snr"] for c in res["false_positives"]]
        if fp_snrs:
            ax.hist(fp_snrs, bins=20, alpha=0.5, color=col,
                    label=f"{label} ({len(fp_snrs)} FP)")
    ax.set_xlabel("False-positive S/N")
    ax.set_ylabel("Count")
    ax.set_title("False-positive SNR distribution")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_png, dpi=110)
    plt.close(fig)


def process_subdir(subdir: Path, instrument, dm_floor: float, t_floor_ms: float,
                   force: bool, make_plot: bool = True) -> bool:
    out_json = subdir / "comparison.json"
    if out_json.exists() and not force:
        return False  # already done

    # SND candidate file: newer runs use snd_candidates.cand, older float
    # runs use sdg_candidates.cand — accept either.
    sdg_path = subdir / "snd_candidates.cand"
    if not sdg_path.exists():
        sdg_path = subdir / "sdg_candidates.cand"
    inj_path = _find_file(subdir, "*_inj_params.csv")
    heim_path = _find_file(subdir, "*_all_candidates*")

    if not sdg_path.exists():
        print(f"  skip {subdir.name}: snd/sdg_candidates.cand missing")
        return False
    if inj_path is None:
        print(f"  skip {subdir.name}: *_inj_params.csv missing")
        return False

    injections = load_injections_csv(inj_path)
    if not injections:
        print(f"  skip {subdir.name}: no injections loaded")
        return False

    sdg_cands = read_candidates_cand_format(str(sdg_path))
    sdg_match = match_candidates_to_injections(
        sdg_cands, injections, instrument=instrument,
        dm_floor=dm_floor, t_floor_ms=t_floor_ms)
    sdg_ser = _serialise_result(sdg_match, len(sdg_cands))

    heim_ser = None
    if heim_path is not None:
        heim_cands = load_heimdall_candidates_csv(heim_path)
        heim_match = match_candidates_to_injections(
            heim_cands, injections, instrument=instrument,
            dm_floor=dm_floor, t_floor_ms=t_floor_ms)
        heim_ser = _serialise_result(heim_match, len(heim_cands))

    result = {
        "subdir": subdir.name,
        "n_injections": len(injections),
        "match_criterion": "relative",
        "dm_floor_pc_cm3": dm_floor,
        "t_floor_ms": t_floor_ms,
        "snd": sdg_ser,
        "heimdall": heim_ser,
    }

    with open(out_json, "w") as fh:
        json.dump(result, fh, indent=2)

    if make_plot:
        _plot_comparison(subdir, injections, sdg_ser, heim_ser, subdir / "comparison.png")

    tp_sdg = sdg_ser["n_tp"]
    tp_h = heim_ser["n_tp"] if heim_ser else "—"
    fp_h = heim_ser["fp_count"] if heim_ser else "—"
    print(
        f"  {subdir.name}: "
        f"SND {tp_sdg}/{len(injections)} TP, {sdg_ser['fp_count']} FP  |  "
        f"Heimdall {tp_h}/{len(injections)} TP, {fp_h} FP"
    )
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output_dir",
                        help="batch_run_pipeline output directory")
    parser.add_argument("--dm-floor", type=float, default=10.0,
                        help="DM-tolerance floor in pc/cm³ for the relative "
                             "match criterion (default: %(default)s)")
    parser.add_argument("--t-floor-ms", type=float, default=25.0,
                        help="Time-tolerance floor in ms for the relative "
                             "match criterion (default: %(default)s)")
    parser.add_argument("--force", action="store_true",
                        help="Reprocess subdirs that already have comparison.json")
    parser.add_argument("--no-plot", action="store_true",
                        help="Skip per-file comparison.png (faster bulk re-match)")
    args = parser.parse_args()

    out_root = Path(args.output_dir)
    if not out_root.is_dir():
        print(f"Directory not found: {out_root}", file=sys.stderr)
        sys.exit(1)

    subdirs = sorted(d for d in out_root.iterdir() if d.is_dir())
    if not subdirs:
        print(f"No subdirectories found in {out_root}", file=sys.stderr)
        sys.exit(1)

    instrument = Instrument()  # Northern Cross default
    print(f"Found {len(subdirs)} subdirectory/ies in {out_root}")
    print(f"Match criterion: relative  (ΔDM ≤ max({args.dm_floor}, W_eff/κ) pc/cm³, "
          f"Δt ≤ max(0.5·W_eff, {args.t_floor_ms} ms))")
    n_done = 0
    for sub in subdirs:
        if process_subdir(sub, instrument, args.dm_floor, args.t_floor_ms,
                          args.force, make_plot=not args.no_plot):
            n_done += 1

    print(f"\nProcessed {n_done} file(s). Run aggregate_comparisons.py for global plots.")


if __name__ == "__main__":
    main()