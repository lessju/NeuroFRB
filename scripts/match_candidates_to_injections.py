"""Match a candidate file (.cand) against an injection truth file and compute TP/FP metrics.

Usage:
    python scripts/match_candidates_to_injections.py \\
        candidates.cand injections.json [--output-json metrics.json]

Injection JSON file format: a list of {dm, t0_s, width_ms, snr} dicts, or a
dict with key "injections" containing such a list.

DM tolerance defaults to 5%, time tolerance to 50ms — adjust as needed.

Outputs a JSON file with:
    - per-injection: detected (bool), best matching candidate
    - per-candidate: matched (bool), matched injection
    - aggregate: completeness, fp_count, fp_per_injection

This is the script the user runs after both Heimdall and SDG have produced
their respective candidate files. Run it twice — once for each pipeline —
and compare the metrics.
"""

import argparse
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _analysis_utils import (
    load_injections_json, match_candidates_to_injections,
)
from neurofrb_sdg import read_candidates_cand_format
from dataclasses import asdict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("candidates_cand")
    p.add_argument("injections_json")
    p.add_argument("--output-json", default=None)
    p.add_argument("--dm-tol-pct", type=float, default=5.0)
    p.add_argument("--time-tol-ms", type=float, default=50.0)
    p.add_argument("--label", default="pipeline",
                    help="Label for this run (e.g. 'heimdall' or 'sdg')")
    args = p.parse_args()

    cands = read_candidates_cand_format(args.candidates_cand)
    injs = load_injections_json(args.injections_json)
    print(f"Loaded {len(cands)} candidates from {args.candidates_cand}")
    print(f"Loaded {len(injs)} injections from {args.injections_json}")
    print(f"DM tolerance: {args.dm_tol_pct}%, Time tolerance: {args.time_tol_ms}ms")

    result = match_candidates_to_injections(
        cands, injs,
        dm_tolerance_pct=args.dm_tol_pct,
        time_tolerance_ms=args.time_tol_ms,
    )

    print(f"\n=== {args.label} ===")
    print(f"  Detected injections: {len(result['detected_injections'])}/{len(injs)} "
            f"({result['completeness']*100:.1f}%)")
    print(f"  False positives:     {result['fp_count']}")
    print(f"  FP per injection:    {result['fp_per_injection']:.2f}")
    print(f"\nMissed injections:")
    for inj in result["missed_injections"]:
        print(f"  DM={inj.dm:>7.2f}, t0={inj.t0_s:>6.3f}s, "
                f"width={inj.width_ms:>5.2f}ms, S/N={inj.snr:.1f}")

    if args.output_json:
        # Serialise to JSON-compatible structures
        out = {
            "label": args.label,
            "candidates_file": args.candidates_cand,
            "injections_file": args.injections_json,
            "n_candidates": len(cands),
            "n_injections": len(injs),
            "completeness": result["completeness"],
            "fp_count": result["fp_count"],
            "fp_per_injection": result["fp_per_injection"],
            "detected_injections": [asdict(i) for i in result["detected_injections"]],
            "missed_injections": [asdict(i) for i in result["missed_injections"]],
            "true_positives": [
                {"candidate_snr": c.snr, "candidate_dm": c.dm,
                  "candidate_time_s": c.time_s, "matched_injection_dm": inj.dm}
                for c, inj in result["true_positives"]
            ],
            "false_positive_summary": {
                "n": len(result["false_positives"]),
                "snr_distribution": {
                    "min": min((c.snr for c in result["false_positives"]), default=0.0),
                    "max": max((c.snr for c in result["false_positives"]), default=0.0),
                    "median": sorted([c.snr for c in result["false_positives"]])[len(result["false_positives"]) // 2]
                              if result["false_positives"] else 0.0,
                },
            },
        }
        with open(args.output_json, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"\nMetrics saved to {args.output_json}")


if __name__ == "__main__":
    main()
