"""Plan resource report: explore neurons/synapses/memory trade-offs.

Builds an SDG plan with the requested parameters and prints a per-level
breakdown plus rough hardware-mapping estimates. Useful for choosing the
branching factor and cluster size for a deployment target.

Usage:
    # Default: 1024 channels, Heimdall-style 7200 DMs
    python scripts/report_plan.py

    # Sweep branching factors
    python scripts/report_plan.py --sweep-branching

    # Custom configuration
    python scripts/report_plan.py --n-chan 512 --max-dm 300 --branching-factor 4 \\
        --cluster-size 8

    # Use a specific DM grid file (e.g. extracted from Heimdall)
    python scripts/report_plan.py --dm-grid-from-file heimdall_dms.txt

This script uses the new branching_factor parameter on SDGPlan, which lets
intermediate tree levels do k-ary merges instead of binary. Higher k means
fewer neurons but more synapses per neuron — a good trade for SpiNNaker 2
where synapse budget is ~1000x neuron budget per chip.
"""

import argparse
import sys
import time
import numpy as np

from neurofrb_sdg import (
    Instrument, integer_delta_dm_grid, SDGPlan,
    make_cluster_partition, heimdall_dm_grid,
)


def build_dm_grid(args, instr):
    if args.dm_grid_from_file:
        # Plain text, one DM per line
        with open(args.dm_grid_from_file) as f:
            dms = []
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    try:
                        dms.append(float(line))
                    except ValueError:
                        continue
        return np.array(sorted(set(dms)))
    # return integer_delta_dm_grid(max_dm=args.max_dm, instrument=instr)

    return heimdall_dm_grid(max_dm=args.max_dm, instrument=instr)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-chan", type=int, default=1024)
    p.add_argument("--bw-mhz", type=float, default=16.0)
    p.add_argument("--f-centre-mhz", type=float, default=408.0)
    p.add_argument("--dt-ms", type=float, default=0.5)
    p.add_argument("--t-total-ms", type=float, default=6000.0)
    p.add_argument("--max-dm", type=float, default=3000.0)
    p.add_argument("--cluster-size", type=int, default=4)
    p.add_argument("--branching-factor", type=int, default=8)
    p.add_argument("--dm-grid-from-file", default=None,
                    help="Plain-text DM grid file (one DM per line)")
    p.add_argument("--sweep-branching", action="store_true",
                    help="Sweep branching factor 2,4,8,16 and report comparison")
    p.add_argument("--sweep-cluster-size", action="store_true",
                    help="Sweep cluster size 2,4,8,16 and report comparison")
    args = p.parse_args()

    instr = Instrument(
        n_chan=args.n_chan, bw_mhz=args.bw_mhz,
        f_centre_mhz=args.f_centre_mhz, dt_ms=args.dt_ms,
        t_total_ms=args.t_total_ms,
    )
    dm_grid = build_dm_grid(args, instr)
    print(f"Configuration:")
    print(f"  Channels:   {args.n_chan}")
    print(f"  DM grid:    {len(dm_grid)} trials, {dm_grid[0]:.2f} to {dm_grid[-1]:.2f}")
    print(f"  Bandwidth:  {args.bw_mhz} MHz centred at {args.f_centre_mhz} MHz")
    print(f"  Sample dt:  {args.dt_ms} ms")
    print()

    if args.sweep_branching:
        print("Sweeping branching factor (cluster size held at "
                f"{args.cluster_size})...")
        sweep = [2, 4, 8, 16]
        results = []
        for bf in sweep:
            t0 = time.time()
            partition = make_cluster_partition(
                args.n_chan, cluster_size=args.cluster_size, balanced=True,
            )
            plan = SDGPlan(instr, dm_grid, cluster_partition=partition,
                            branching_factor=bf)
            build_time = time.time() - t0
            report = plan.report_plan()
            results.append((bf, plan.n_levels, report, build_time))
        print()
        print(f"  {'BF':>4} {'Levels':>7} {'Neurons':>10} {'Synapses':>11} "
                f"{'MaxFanIn':>9} {'MaxFanOut':>10} {'Mem(MB)':>9} {'Build(s)':>9}")
        for bf, levels, r, bt in results:
            print(f"  {bf:>4d} {levels:>7d} {r['total_neurons']:>10d} "
                    f"{r['total_synapses']:>11d} {r['max_fanin_overall']:>9d} "
                    f"{r['max_fanout_overall']:>10d} "
                    f"{r['memory_bytes_estimate']/1024/1024:>9.2f} {bt:>9.1f}")
        print()
        print(f"  SpiNNaker 2 chip: 152k neurons, 152M synapses, ~19 MB SRAM")
        for bf, levels, r, _ in results:
            chips = max(
                r['total_neurons'] / 152_000,
                r['total_synapses'] / 152_000_000,
                r['memory_bytes_estimate'] / (19 * 1024 * 1024),
            )
            print(f"  BF={bf:>2d}: {chips:>5.2f} chips needed "
                    f"({'one beam per chip OK' if chips <= 1.0 else 'over budget'})")
        return

    if args.sweep_cluster_size:
        print("Sweeping cluster size (branching factor held at "
                f"{args.branching_factor})...")
        sweep = [2, 4, 8, 16]
        # Filter to ones that divide n_chan
        sweep = [s for s in sweep if args.n_chan % s == 0]
        results = []
        for cs in sweep:
            t0 = time.time()
            partition = make_cluster_partition(
                args.n_chan, cluster_size=cs, balanced=True,
            )
            plan = SDGPlan(instr, dm_grid, cluster_partition=partition,
                            branching_factor=args.branching_factor)
            build_time = time.time() - t0
            report = plan.report_plan()
            results.append((cs, plan.n_levels, report, build_time))
        print()
        print(f"  {'CS':>4} {'Levels':>7} {'Neurons':>10} {'Synapses':>11} "
                f"{'MaxFanIn':>9} {'MaxFanOut':>10} {'Mem(MB)':>9} {'Build(s)':>9}")
        for cs, levels, r, bt in results:
            print(f"  {cs:>4d} {levels:>7d} {r['total_neurons']:>10d} "
                    f"{r['total_synapses']:>11d} {r['max_fanin_overall']:>9d} "
                    f"{r['max_fanout_overall']:>10d} "
                    f"{r['memory_bytes_estimate']/1024/1024:>9.2f} {bt:>9.1f}")
        return

    # Single configuration with full per-level report
    t0 = time.time()
    partition = make_cluster_partition(
        args.n_chan, cluster_size=args.cluster_size, balanced=True,
    )
    plan = SDGPlan(instr, dm_grid, cluster_partition=partition,
                    branching_factor=args.branching_factor)
    build_time = time.time() - t0
    print(f"Plan built in {build_time:.1f}s")
    plan.report_plan(verbose=True)


if __name__ == "__main__":
    main()
