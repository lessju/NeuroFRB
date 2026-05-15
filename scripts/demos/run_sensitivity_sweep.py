"""Sensitivity sweep: compare Taylor, FDMT (cumsum and no_smear), and SND
across a range of injected S/N values with multiple noise realisations.

Each (method, S/N, realisation) combination runs in its own subprocess so
that memory is reclaimed between runs. Results are saved incrementally to
JSON so the sweep can be resumed if interrupted.

Run from the package root:
    python scripts/run_sensitivity_sweep.py

This takes about 10-20 minutes on a modern laptop for the default
configuration (5 S/N values x 5 realisations x 4 methods = 100 subprocesses).
Adjust SNR_VALUES, N_REALISATIONS, and INSTRUMENT below to scale.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# ---- Configuration -----------------------------------------------------------
DM_INJECT = 50.0
T0_MS = 100.0
WIDTH_MS = 2.0

DEFAULT_SNR_VALUES = np.arange(1, 30)
DEFAULT_N_REALISATIONS = 10
DEFAULT_N_CHAN = 1024
DEFAULT_T_TOTAL_MS = 600.0
DEFAULT_MAX_DM = 300.0

METHODS = ["taylor", "fdmt_cumsum", "fdmt_no_smear", "snd"]


def call_runner(method, snr, seed_signal, seed_noise, n_chan, t_total_ms, max_dm,
                runner_script):
    cmd = [
        sys.executable, runner_script,
        method, str(snr), str(seed_signal), str(seed_noise),
        str(n_chan), str(t_total_ms), str(max_dm),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        print(f"  FAIL: {method} S/N={snr}\n    stderr: {proc.stderr[:300]}")
        return None
    line = proc.stdout.strip().splitlines()[-1]
    parts = line.split()
    if len(parts) != 3:
        print(f"  Bad output: {line}")
        return None
    peak_at_target, noise_floor, significance = map(float, parts)
    return {
        "peak_at_target": peak_at_target,
        "noise_floor": noise_floor,
        "significance": significance,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snr-values", type=float, nargs="+", default=DEFAULT_SNR_VALUES)
    parser.add_argument("--n-realisations", type=int, default=DEFAULT_N_REALISATIONS)
    parser.add_argument("--n-chan", type=int, default=DEFAULT_N_CHAN)
    parser.add_argument("--t-total-ms", type=float, default=DEFAULT_T_TOTAL_MS)
    parser.add_argument("--max-dm", type=float, default=DEFAULT_MAX_DM)
    parser.add_argument("--output-json", default="results/sensitivity/sensitivity_results.json")
    parser.add_argument("--output-png", default="results/sensitivity/sensitivity_curves.png")
    args = parser.parse_args()

    path = Path(args.output_json).parent
    path.mkdir(parents=True, exist_ok=True)

    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    runner_script = os.path.join(SCRIPT_DIR, "_sensitivity_one_run.py")
    if not os.path.exists(runner_script):
        print(f"Missing runner script: {runner_script}")
        sys.exit(1)

    if os.path.exists(args.output_json):
        with open(args.output_json, 'r') as f:
            results = json.load(f)
        print(f"Resuming from {args.output_json}")
    else:
        results = {m: {str(snr): [] for snr in args.snr_values} for m in METHODS}

    rng = np.random.default_rng(42)
    seeds_s = rng.integers(1, 10000, size=args.n_realisations).tolist()
    seeds_n = rng.integers(10001, 20000, size=args.n_realisations).tolist()

    total_runs = len(METHODS) * len(args.snr_values) * args.n_realisations
    runs_done = sum(
        len(results.get(m, {}).get(str(snr), []))
        for m in METHODS for snr in args.snr_values
    )
    print(f"Sweep plan: {len(METHODS)} methods x {len(args.snr_values)} S/N x "
          f"{args.n_realisations} realisations = {total_runs} runs")
    print(f"Already done: {runs_done}; remaining: {total_runs - runs_done}\n")

    t_start = time.time()
    for snr in args.snr_values:
        snr_key = str(snr)
        print(f"--- S/N = {snr} ---")
        for method in METHODS:
            n_done = len(results.get(method, {}).get(snr_key, []))
            for r in range(n_done, args.n_realisations):
                ss = int(seeds_s[r])
                sn = int(seeds_n[r])
                t0 = time.time()
                out = call_runner(
                    method, snr, ss, sn,
                    args.n_chan, args.t_total_ms, args.max_dm,
                    runner_script,
                )
                elapsed = time.time() - t0
                if out is None:
                    continue
                results.setdefault(method, {}).setdefault(snr_key, []).append(out)
                with open(args.output_json, "w") as f:
                    json.dump(results, f, indent=1)
                print(f"  {method:<15} r{r}: peak {out['peak_at_target']:>6.2f}  "
                      f"noise {out['noise_floor']:>5.2f}  sig {out['significance']:>5.2f}x  "
                      f"({elapsed:.1f}s)")
    print(f"\nTotal time: {time.time() - t_start:.1f}s")

    # Summary table
    print("\n=== Summary ===")
    header = f"{'inj S/N':>8}"
    for m in METHODS:
        header += f" | {m:>15}"
    print(header)
    print("-" * len(header))
    for snr in args.snr_values:
        row = f"{snr:>8.1f}"
        for m in METHODS:
            xs = results.get(m, {}).get(str(snr), [])
            if not xs:
                row += f" | {'-':>15}"
                continue
            sigs = [x["significance"] for x in xs]
            row += f" | {np.mean(sigs):>6.2f}+-{np.std(sigs):>4.2f} ({len(sigs)})"
        print(row)

    # Plot
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    snrs = np.array(args.snr_values)
    colors = {"taylor": "tab:blue", "fdmt_cumsum": "tab:red",
              "fdmt_no_smear": "tab:orange", "snd": "tab:green"}
    markers = {"taylor": "o", "fdmt_cumsum": "v", "fdmt_no_smear": "s", "snd": "^"}
    for m in METHODS:
        means = []
        stds = []
        for snr in snrs:
            xs = results.get(m, {}).get(str(snr), [])
            if not xs:
                means.append(np.nan); stds.append(np.nan); continue
            sigs = [x["significance"] for x in xs]
            means.append(np.mean(sigs))
            stds.append(np.std(sigs))
        means = np.array(means)
        stds = np.array(stds)
        valid = ~np.isnan(means)
        ax.errorbar(
            snrs[valid], means[valid], yerr=stds[valid],
            marker=markers[m], color=colors[m], label=m,
            capsize=3, linewidth=1.5, markersize=7,
        )
    ax.axhline(1.0, color="gray", linestyle=":", alpha=0.5, label="noise floor")
    ax.set_xlabel("Injected S/N (floating-point space)")
    ax.set_ylabel("Detection significance (peak / noise floor)")
    ax.set_title("Sensitivity comparison")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.output_png, dpi=110)
    print(f"\nSaved {args.output_png}")


if __name__ == "__main__":
    main()
