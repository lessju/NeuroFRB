"""Activity-gating demo: show that quiet sky activates few branches while
an injected FRB activates the right branch.

Demonstrates the qualitative compute saving on neuromorphic-style activity
gating that GPUs cannot replicate.

Usage:
    python scripts/run_activity_gating_demo.py [--activation-mode MODE]

Activation modes:
    'maximum'  - activate iff branch's max coarse_mf > threshold (in S/N units)
    'relative' - activate iff branch's max coarse_mf > median + threshold * MAD
                 across all branches. More robust to single-DM grid mismatch.
                 The threshold for this mode is in robust-sigma units (try 4-6).

Caveats this script will help you discover:
  - At very high DMs (above the regime where the coarse trunk's matched filter
    can capture the smeared signal), gating breaks down regardless of mode.
    Use the dm_scaled matched filter (boxcar_matched_filter_dm_scaled in
    reference.py) for high-DM workloads.
"""

import argparse
import numpy as np

from neurofrb_sdg import (
    Instrument,
    make_filterbank,
    delta_encode,
    build_gated_plan,
    run_gated_sdg,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--activation-mode",
        choices=["maximum", "relative"],
        default="relative",
        help="Branch activation rule",
    )
    parser.add_argument(
        "--activation-threshold",
        type=float,
        default=4.0,
        help="In S/N units for 'maximum', in MAD-sigma units for 'relative'",
    )
    parser.add_argument(
        "--overlap-branches",
        action="store_true",
        default=True,
        help="Activate adjacent branches when a branch activates",
    )
    parser.add_argument("--n-chan", type=int, default=512)
    parser.add_argument("--t-total-ms", type=float, default=6000.0)
    parser.add_argument("--max-dm", type=float, default=3000.0)
    args = parser.parse_args()

    instr = Instrument(n_chan=args.n_chan, t_total_ms=args.t_total_ms)
    plan = build_gated_plan(
        instr,
        dm_max=args.max_dm,
        n_coarse=64,
        n_fine_branches=8,
        n_fine_per_branch=128,
        cluster_size=4,
    )
    plan.activation_threshold = args.activation_threshold

    print(f"Configuration: {args.n_chan} chan, {args.t_total_ms} ms, max DM={args.max_dm}")
    print(f"Activation mode: {args.activation_mode}, threshold={args.activation_threshold}, "
          f"overlap_branches={args.overlap_branches}")
    print()

    print("Gated SDG plan:")
    print(f"  Coarse trunk: {plan.coarse_plan.total_neurons():>7d} neurons, "
          f"{plan.coarse_plan.total_synapses():>7d} synapses")
    for i, fp in enumerate(plan.fine_plans):
        lo, hi = plan.fine_dm_ranges[i]
        print(f"  Fine branch {i} (DM {lo:>7.2f}-{hi:>7.2f}): "
              f"{fp.total_neurons():>7d} neurons, {fp.total_synapses():>7d} synapses")
    print(f"  Always-on:    {plan.total_neurons_always_on():>7d} neurons")
    print(f"  Worst-case:   {plan.total_neurons_max():>7d} neurons")
    print(f"  Always-on / worst-case: "
          f"{plan.total_neurons_always_on() / plan.total_neurons_max():.3f} (neurons)")

    print("\n--- Quiet sky (10 noise realisations) ---")
    quiet_neurons = []
    quiet_activations = []
    for seed in range(10):
        spec = make_filterbank(instr, include_frb=False, seed=seed)
        spikes = delta_encode(spec, threshold=1.0)
        result = run_gated_sdg(
            spikes, plan,
            activation_mode=args.activation_mode,
            overlap_branches=args.overlap_branches,
        )
        n_act = sum(d["activated"] for d in result["activation_decisions"])
        quiet_neurons.append(result["compute_used"]["neurons_used"])
        quiet_activations.append(n_act)
        print(f"  seed {seed}: {n_act}/{len(plan.fine_plans)} active, "
              f"neurons_used={result['compute_used']['neurons_used']}")
    print(f"\nQuiet sky stats:")
    print(f"  mean activations: {np.mean(quiet_activations):.2f} / {len(plan.fine_plans)}")
    print(f"  mean neurons used: {np.mean(quiet_neurons):.0f} "
          f"({np.mean(quiet_neurons)/plan.total_neurons_max():.1%} of worst case)")

    print("\n--- Bursting sky (FRB at different DMs) ---")
    test_dms = [10.0, 50.0, 150.0, 250.0, 500.0, 1000.0, 1500.0, 2000.0, 2500.0]
    test_dms = [d for d in test_dms if d <= args.max_dm]
    miss_count = 0
    for dm_inj in test_dms:
        spec = make_filterbank(instr, include_frb=True, dm_true=dm_inj, snr=80.0, seed=42)
        spikes = delta_encode(spec, threshold=1.0)
        result = run_gated_sdg(
            spikes, plan,
            activation_mode=args.activation_mode,
            overlap_branches=args.overlap_branches,
        )
        decisions = result["activation_decisions"]
        n_act = sum(d["activated"] for d in decisions)
        target_branch = next(
            (i for i, (lo, hi) in enumerate(plan.fine_dm_ranges) if lo <= dm_inj <= hi),
            None,
        )
        target_activated = (
            decisions[target_branch]["activated"] if target_branch is not None else False
        )
        if not target_activated:
            miss_count += 1
        print(f"  DM={dm_inj:>6.1f}, S/N=80: "
              f"{n_act}/{len(plan.fine_plans)} active, "
              f"target branch={target_branch} activated={target_activated}, "
              f"neurons={result['compute_used']['neurons_used']}")
    print(f"\nMissed targets: {miss_count}/{len(test_dms)}")

    print("\nKey observations:")
    print("  Quiet sky consumes ~coarse-only compute (a small fraction of the worst case).")
    print("  Bursting sky activates the relevant fine branch — others sleep.")
    print("  At very high DMs (typically > 1000 with default matched-filter widths),")
    print("  the matched filter's narrow boxcar widths miss the smeared signal. Use")
    print("  boxcar_matched_filter_dm_scaled() inside the gating logic for high-DM workloads.")


if __name__ == "__main__":
    main()

