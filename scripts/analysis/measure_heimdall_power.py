#!/usr/bin/env python3
"""Measure Heimdall GPU power across multiple filterbank files.

Runs Heimdall on each supplied .fil file while monitoring GPU power and
utilization at 200 ms intervals.  The active processing window is detected
automatically from GPU utilization rather than relying on a fixed time trim,
so startup (plan loading, memory allocation) and teardown are excluded from
the reported power statistics.

Usage
-----
python scripts/measure_heimdall_power.py \\
    --gpu 1 \\
    --heimdall ./heimdall \\
    --output-dir output \\
    --dm-min 10 --dm-max 3000 \\
    --util-threshold 30 \\
    [file1.fil file2.fil ...]

Output
------
Per-file CSV log in <output-dir>/power_logs/,  plus a summary table printed
to stdout with mean/std power and duty-cycle-adjusted real-time equivalent
suitable for direct inclusion in a paper methods section.
"""

import argparse
import csv
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# nvidia-smi monitoring
# ──────────────────────────────────────────────────────────────────────────────

def start_monitor(gpu_id: int, log_path: Path, poll_ms: int = 200):
    """Start nvidia-smi dmon in background; returns the Popen object."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=timestamp,power.draw,utilization.gpu,memory.used",
        "--format=csv,noheader,nounits",
        f"--loop-ms={poll_ms}",
        f"--id={gpu_id}",
    ]
    log_file = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.DEVNULL)
    return proc, log_file


def stop_monitor(proc, log_file):
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
    log_file.close()


# ──────────────────────────────────────────────────────────────────────────────
# Log parsing
# ──────────────────────────────────────────────────────────────────────────────

def parse_log(log_path: Path):
    """Return arrays (times_s, power_w, util_pct) from a power CSV log."""
    times, powers, utils = [], [], []
    with open(log_path) as f:
        for line in f:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            try:
                ts = datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f")
                power = float(parts[1])
                util  = float(parts[2])
                times.append(ts)
                powers.append(power)
                utils.append(util)
            except (ValueError, IndexError):
                continue
    if not times:
        return None, None, None
    t0 = times[0]
    t_arr = np.array([(t - t0).total_seconds() for t in times])
    return t_arr, np.array(powers), np.array(utils)


def active_window(utils: np.ndarray, times: np.ndarray, threshold: float = 30.0):
    """Return (i_start, i_end) indices of the active utilization window.

    'Active' is defined as samples where GPU utilization >= threshold.
    We take the first and last such sample as the window boundaries,
    capturing the sustained processing plateau and excluding the brief
    spike that sometimes occurs during GPU initialization.

    If no samples exceed the threshold the full window is returned.
    """
    mask = utils >= threshold
    if not mask.any():
        return 0, len(utils) - 1
    idxs = np.where(mask)[0]
    return int(idxs[0]), int(idxs[-1])


# ──────────────────────────────────────────────────────────────────────────────
# Single-file measurement
# ──────────────────────────────────────────────────────────────────────────────

def run_single_file(fil_path: Path, args, log_dir: Path):
    fname = fil_path.stem
    log_path = log_dir / f"{fname}_power.csv"

    heimdall_cmd = [
        args.heimdall,
        "-f", str(fil_path),
        "-output_dir", args.output_dir,
        "-dm", str(args.dm_min), str(args.dm_max),
        "-dm_tol", str(args.dm_tol),
        "-boxcar_max", str(args.boxcar_max),
        "-gpu_id", str(args.gpu),
    ]

    print(f"\n{'─'*60}")
    print(f"File : {fil_path.name}")
    print(f"Log  : {log_path}")

    # Allow the monitor a moment to start writing before Heimdall begins
    monitor_proc, monitor_file = start_monitor(args.gpu, log_path, poll_ms=200)
    time.sleep(0.5)

    t_wall_start = time.perf_counter()
    result = subprocess.run(heimdall_cmd, capture_output=not args.verbose)
    t_wall_end = time.perf_counter()

    wall_s = t_wall_end - t_wall_start
    stop_monitor(monitor_proc, monitor_file)

    if result.returncode != 0:
        print(f"  WARNING: Heimdall exited with code {result.returncode}")
        if args.verbose and result.stderr:
            print(result.stderr.decode()[:400])

    t_arr, pow_arr, util_arr = parse_log(log_path)
    if t_arr is None:
        print("  ERROR: No power data captured.")
        return None

    i_start, i_end = active_window(util_arr, t_arr, args.util_threshold)
    active_powers = pow_arr[i_start : i_end + 1]
    active_utils  = util_arr[i_start : i_end + 1]
    active_times  = t_arr[i_start : i_end + 1]

    # Energy: trapezoidal integration over the full run (wall time)
    energy_j  = float(np.trapz(pow_arr, t_arr))
    energy_wh = energy_j / 3600.0

    # Active-window stats
    mean_p  = float(active_powers.mean())
    std_p   = float(active_powers.std())
    peak_p  = float(active_powers.max())
    t_active = float(active_times[-1] - active_times[0])

    print(f"  Wall time       : {wall_s:.2f} s")
    print(f"  Active window   : {t_arr[i_start]:.1f} – {t_arr[i_end]:.1f} s "
          f"({t_active:.1f} s, util ≥ {args.util_threshold}%)")
    print(f"  Mean GPU util   : {active_utils.mean():.0f}%")
    print(f"  Power (active)  : {mean_p:.1f} ± {std_p:.1f} W  (peak {peak_p:.1f} W)")
    print(f"  Total energy    : {energy_wh:.4f} Wh  ({energy_j:.1f} J)")

    return {
        "file":         fil_path.name,
        "wall_s":       wall_s,
        "t_active_s":   t_active,
        "mean_power_w": mean_p,
        "std_power_w":  std_p,
        "peak_power_w": peak_p,
        "energy_wh":    energy_wh,
        "n_samples":    len(active_powers),
        "mean_util_pct": float(active_utils.mean()),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────────────────────────────────────

def print_summary(results: list, file_duration_s: float = 130.0):
    valid = [r for r in results if r is not None]
    if not valid:
        print("\nNo valid measurements.")
        return

    mean_p   = np.array([r["mean_power_w"] for r in valid])
    wall_s   = np.array([r["wall_s"]       for r in valid])
    energy   = np.array([r["energy_wh"]    for r in valid])

    duty_cycles = wall_s / file_duration_s
    # Real-time equivalent: avg power * fraction of time the GPU is active
    rt_powers = mean_p * duty_cycles

    print(f"\n{'═'*60}")
    print("SUMMARY ACROSS ALL FILES")
    print(f"{'═'*60}")
    print(f"  Files measured             : {len(valid)}")
    print(f"  File duration (assumed)    : {file_duration_s:.0f} s")
    print()
    print(f"  Wall time      : {wall_s.mean():.1f} ± {wall_s.std():.1f} s")
    print(f"  Duty cycle     : {duty_cycles.mean()*100:.1f} ± {duty_cycles.std()*100:.1f} %")
    print()
    print(f"  Power (active window):")
    print(f"    Mean ± std   : {mean_p.mean():.1f} ± {mean_p.std():.1f} W")
    print(f"    Range        : {mean_p.min():.1f} – {mean_p.max():.1f} W")
    print()
    print(f"  Total energy per file:")
    print(f"    Mean ± std   : {energy.mean()*1000:.2f} ± {energy.std()*1000:.2f} mWh")
    print()
    print(f"  Duty-cycle-adjusted real-time equivalent:")
    print(f"    Mean ± std   : {rt_powers.mean():.1f} ± {rt_powers.std():.1f} W")
    print(f"    Calculation  : {mean_p.mean():.1f} W × {duty_cycles.mean()*100:.1f}% duty cycle")
    print(f"{'═'*60}")
    print()
    print("For paper (Methods section):")
    print(f"  Heimdall on RTX GPU, {len(valid)}-file mean: "
          f"{mean_p.mean():.1f} ± {mean_p.std():.1f} W average draw "
          f"over {wall_s.mean():.1f} ± {wall_s.std():.1f} s wall-clock "
          f"for a {file_duration_s:.0f} s file (GPU utilisation ≥ {args.util_threshold}% window only); "
          f"duty-cycle-adjusted real-time power {rt_powers.mean():.1f} W.")


# ──────────────────────────────────────────────────────────────────────────────
# CSV export
# ──────────────────────────────────────────────────────────────────────────────

def save_results_csv(results: list, out_path: Path):
    valid = [r for r in results if r is not None]
    if not valid:
        return
    fieldnames = list(valid[0].keys())
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(valid)
    print(f"Per-file results saved to: {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", metavar="FILE.fil",
                   help="Filterbank files to process")
    p.add_argument("--gpu", type=int, default=1, metavar="ID",
                   help="GPU device ID (default: 1)")
    p.add_argument("--heimdall", default="./heimdall",
                   help="Path to heimdall binary (default: ./heimdall)")
    p.add_argument("--output-dir", default="heimdall_output",
                   help="Heimdall output directory (default: heimdall_output)")
    p.add_argument("--dm-min", type=float, default=10.0)
    p.add_argument("--dm-max", type=float, default=3000.0)
    p.add_argument("--dm-tol", type=float, default=1.05)
    p.add_argument("--boxcar-max", type=int, default=1024)
    p.add_argument("--util-threshold", type=float, default=30.0, metavar="PCT",
                   help="GPU utilisation %% threshold for active window detection "
                        "(default: 30)")
    p.add_argument("--file-duration", type=float, default=130.0, metavar="S",
                   help="Observation duration per filterbank in seconds, used for "
                        "duty-cycle calculation (default: 130)")
    p.add_argument("--verbose", action="store_true",
                   help="Show Heimdall stdout/stderr")
    return p


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    log_dir = Path(args.output_dir) / "power_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    results = []
    for fil in args.files:
        fil_path = Path(fil)
        if not fil_path.exists():
            print(f"WARNING: File not found, skipping: {fil}")
            results.append(None)
            continue
        result = run_single_file(fil_path, args, log_dir)
        results.append(result)

    print_summary(results, file_duration_s=args.file_duration)
    save_results_csv(results, log_dir / "heimdall_power_summary.csv")
