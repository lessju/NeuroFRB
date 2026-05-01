"""Activity-gated SDG: coarse-DM trunk runs always, fine-DM branches activate on demand.

This implements the qualitative architectural advantage of SDG over GPU pipelines:
quiet sky activates only the coarse-DM trunk, while burst-active sky activates
fine-DM branches near regions of detected activity.

Implementation strategy:
  1. Build a coarse SDG plan with sparse DM trials covering the full range.
  2. Build several fine SDG plans, each covering a small DM sub-range with
     dense DM trials.
  3. Run the coarse plan on every input.
  4. For each tick of coarse output, identify (DM-range, time) regions where
     coarse output exceeds an activation threshold.
  5. Run fine plans only for those regions.
  6. Combine coarse and (activated) fine outputs into a single DM-time plane.

For now this is a software-level orchestration of the SDG plans. On real
neuromorphic hardware the gating would be implemented with neurons that gate
downstream cluster activations directly.
"""

from dataclasses import dataclass
import numpy as np
from .instrument import Instrument
from .sdg import SDGPlan, run_sdg, make_log_dm_grid


@dataclass
class GatedSDGPlan:
    """Coarse trunk + fine branches for activity-gated dedispersion."""
    instrument: Instrument
    coarse_plan: SDGPlan
    fine_plans: list                # list of SDGPlan, one per DM sub-range
    fine_dm_ranges: list            # list of (dm_min, dm_max) per fine plan
    activation_threshold: float = 6.0  # in matched-filter S/N units

    def total_neurons_always_on(self) -> int:
        return self.coarse_plan.total_neurons()

    def total_neurons_max(self) -> int:
        return self.coarse_plan.total_neurons() + sum(p.total_neurons() for p in self.fine_plans)

    def total_synapses_always_on(self) -> int:
        return self.coarse_plan.total_synapses()

    def total_synapses_max(self) -> int:
        return self.coarse_plan.total_synapses() + sum(p.total_synapses() for p in self.fine_plans)


def build_gated_plan(
    instrument: Instrument,
    dm_max: float = 300.0,
    n_coarse: int = 32,
    n_fine_branches: int = 8,
    n_fine_per_branch: int = 64,
    cluster_size: int = 4,
) -> GatedSDGPlan:
    """Build a gated plan with a coarse trunk and several fine branches.

    The coarse trunk has n_coarse log-spaced DM trials. The DM range is then
    partitioned into n_fine_branches contiguous sub-ranges, each covered by a
    fine SDGPlan with n_fine_per_branch DM trials.
    """
    from .sdg import make_cluster_partition
    cluster_partition = make_cluster_partition(instrument.n_chan, cluster_size, balanced=True)

    coarse_grid = make_log_dm_grid(dm_min=1.0, dm_max=dm_max, n_dms=n_coarse)
    coarse_grid = np.concatenate([[0.0], coarse_grid])  # always include DM=0
    coarse_plan = SDGPlan(instrument, coarse_grid, cluster_partition=cluster_partition)

    fine_plans = []
    fine_ranges = []
    # Logarithmic partition of the DM space into branches
    edges = np.geomspace(1.0, dm_max, n_fine_branches + 1)
    edges = np.concatenate([[0.0], edges])  # one extra edge for the [0,1] range
    for i in range(len(edges) - 1):
        dm_lo, dm_hi = edges[i], edges[i + 1]
        if dm_lo == 0.0:
            sub_grid = np.linspace(0.0, dm_hi, n_fine_per_branch)
        else:
            sub_grid = np.geomspace(dm_lo, dm_hi, n_fine_per_branch)
        fine_plans.append(SDGPlan(instrument, sub_grid, cluster_partition=cluster_partition))
        fine_ranges.append((dm_lo, dm_hi))

    return GatedSDGPlan(
        instrument=instrument,
        coarse_plan=coarse_plan,
        fine_plans=fine_plans,
        fine_dm_ranges=fine_ranges,
    )


def run_gated_sdg(
    spike_input: np.ndarray,
    plan: GatedSDGPlan,
    activation_mode: str = "relative",
    overlap_branches: bool = True,
):
    """Run gated SDG: coarse trunk always, fine branches per activation.

    activation_mode controls how a branch is decided to be active:
      'maximum'  : activate iff max coarse_mf in this branch's DM range
                   exceeds activation_threshold (in σ units). Sensitive to
                   single-DM grid-alignment misses.
      'relative' : activate iff this branch's max coarse_mf exceeds
                   (median across all branches) + activation_threshold *
                   (MAD across all branches). This makes the gating robust
                   to absolute response level differences across DM ranges
                   and to single-DM grid mismatches, by using the per-branch
                   ranking rather than absolute thresholds.

    overlap_branches: if True, also activate a branch's adjacent branches
                      when the branch is activated. Mitigates "pulse falls
                      between two branches' DM ranges" failures at the cost
                      of slightly more activated compute.

    Returns the same dict as before, with an added 'activation_mode' key.
    """
    from .reference import boxcar_matched_filter, measure_noise_sigma

    coarse_plane = run_sdg(spike_input, plan.coarse_plan)
    coarse_mf = boxcar_matched_filter(coarse_plane, widths=(1, 2, 4, 8))

    fine_outputs = {}
    activation_decisions = []
    coarse_grid = plan.coarse_plan.dm_grid
    neurons_used = plan.coarse_plan.total_neurons()
    synapses_used = plan.coarse_plan.total_synapses()

    # Compute max coarse_mf in each branch's DM range
    branch_max_mfs = []
    for branch_idx, (dm_lo, dm_hi) in enumerate(plan.fine_dm_ranges):
        in_range = (coarse_grid >= dm_lo) & (coarse_grid <= dm_hi)
        if not in_range.any():
            branch_max_mfs.append(0.0)
            continue
        sub_mf = coarse_mf[in_range]
        sub_finite = sub_mf[np.isfinite(sub_mf)]
        max_val = float(sub_finite.max()) if len(sub_finite) else 0.0
        branch_max_mfs.append(max_val)

    branch_max_mfs_arr = np.array(branch_max_mfs)

    # For relative mode, compute robust statistics across branches
    if activation_mode == "relative":
        positive = branch_max_mfs_arr[branch_max_mfs_arr > 0]
        if len(positive) > 0:
            median_max = float(np.median(positive))
            mad_max = float(np.median(np.abs(positive - median_max)))
            # Convert MAD to sigma-equivalent
            sigma_equiv = 1.4826 * mad_max if mad_max > 0 else 1.0
        else:
            median_max = 0.0
            sigma_equiv = 1.0
        relative_threshold = median_max + plan.activation_threshold * sigma_equiv
    else:
        median_max = 0.0
        sigma_equiv = 0.0
        relative_threshold = plan.activation_threshold

    # Determine primary activations
    primary_active = []
    for branch_idx, max_val in enumerate(branch_max_mfs):
        if activation_mode == "maximum":
            active = max_val > plan.activation_threshold
        elif activation_mode == "relative":
            active = max_val > relative_threshold
        else:
            raise ValueError(f"Unknown activation_mode: {activation_mode}")
        primary_active.append(active)

    # Apply overlap: also activate immediate neighbours of primary-active branches
    if overlap_branches:
        active_with_overlap = list(primary_active)
        for i, active in enumerate(primary_active):
            if active:
                if i > 0:
                    active_with_overlap[i - 1] = True
                if i < len(primary_active) - 1:
                    active_with_overlap[i + 1] = True
    else:
        active_with_overlap = list(primary_active)

    # Run activated fine plans and record decisions
    for branch_idx, ((dm_lo, dm_hi), max_val, active) in enumerate(
        zip(plan.fine_dm_ranges, branch_max_mfs, active_with_overlap)
    ):
        decision = {
            "branch_idx": branch_idx,
            "dm_range": (float(dm_lo), float(dm_hi)),
            "max_coarse_mf": max_val,
            "activated": active,
            "primary_activated": primary_active[branch_idx],
            "activated_by_overlap": (active and not primary_active[branch_idx]),
        }
        activation_decisions.append(decision)
        if active:
            fine_plan = plan.fine_plans[branch_idx]
            fine_plane = run_sdg(spike_input, fine_plan)
            fine_outputs[branch_idx] = (fine_plan.dm_grid, fine_plane)
            neurons_used += fine_plan.total_neurons()
            synapses_used += fine_plan.total_synapses()

    return {
        "coarse_plane": coarse_plane,
        "coarse_mf": coarse_mf,
        "fine_outputs": fine_outputs,
        "activation_decisions": activation_decisions,
        "activation_mode": activation_mode,
        "activation_threshold": plan.activation_threshold,
        "branch_max_mfs": branch_max_mfs,
        "branch_median_max": median_max,
        "branch_sigma_equiv": sigma_equiv,
        "compute_used": {
            "neurons_used": neurons_used,
            "synapses_used": synapses_used,
        },
        "compute_max": {
            "neurons_max": plan.total_neurons_max(),
            "synapses_max": plan.total_synapses_max(),
        },
    }
