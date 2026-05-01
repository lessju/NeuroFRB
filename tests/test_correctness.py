"""Correctness tests.

Run with `pytest tests/` from the package root, or `python -m pytest tests/`.
Each test checks one specific property; when something breaks, the failing
test name tells you immediately what assumption was violated.
"""

import numpy as np
import pytest

from neurofrb_sdg import (
    Instrument,
    make_filterbank,
    inject_frb,
    delta_encode,
    direct_dedisperse,
    heimdall_dm_grid,
    integer_delta_dm_grid,
    TaylorPlan,
    run_taylor,
    FDMTPlan,
    run_fdmt,
    SDGPlan,
    run_sdg,
    make_cluster_partition,
)


# Use a small instrument config so tests run quickly
@pytest.fixture
def instr_small():
    return Instrument(n_chan=64, t_total_ms=600.0)


@pytest.fixture
def dm_grid_small(instr_small):
    return integer_delta_dm_grid(max_dm=100.0, instrument=instr_small)


def test_dm_grid_starts_at_zero(dm_grid_small):
    assert dm_grid_small[0] == 0.0


def test_dm_grid_monotonic(dm_grid_small):
    assert np.all(np.diff(dm_grid_small) > 0)


def test_taylor_zero_dm_matches_direct(instr_small, dm_grid_small):
    """Taylor at DM=0 produces the same dedispersion as a flat sum (no shifts)."""
    spec = make_filterbank(instr_small, include_frb=True, dm_true=0.0, snr=80.0, seed=42)
    spikes = delta_encode(spec, threshold=1.0)
    direct = direct_dedisperse(spikes, 0.0, instr_small)
    plan = TaylorPlan(instr_small, dm_grid_small)
    plane = run_taylor(spikes, plan)
    row = plane[0]
    finite = row[~np.isnan(row)]
    assert np.allclose(finite[: len(direct)], direct, atol=1e-5)


def test_fdmt_zero_dm_matches_direct(instr_small):
    """FDMT at delta=0 (DM=0) matches direct dedispersion regardless of init mode."""
    spec = make_filterbank(instr_small, include_frb=True, dm_true=0.0, snr=80.0, seed=42)
    spikes = delta_encode(spec, threshold=1.0)
    direct = direct_dedisperse(spikes, 0.0, instr_small)
    plan = FDMTPlan(instr_small, max_dm=100.0)
    for init in ("cumsum", "no_smear"):
        plane = run_fdmt(spikes, plan, init_mode=init)
        row = plane[0]
        finite = row[~np.isnan(row)]
        assert np.allclose(finite[: len(direct)], direct, atol=1e-5), (
            f"FDMT init={init} disagrees with direct at DM=0"
        )


def test_sdg_zero_dm_matches_direct(instr_small, dm_grid_small):
    """SDG at DM=0 matches direct dedispersion."""
    spec = make_filterbank(instr_small, include_frb=True, dm_true=0.0, snr=80.0, seed=42)
    spikes = delta_encode(spec, threshold=1.0)
    direct = direct_dedisperse(spikes, 0.0, instr_small)
    plan = SDGPlan(instr_small, dm_grid_small)
    plane = run_sdg(spikes, plan)
    row = plane[0]
    finite = row[~np.isnan(row)]
    assert np.allclose(finite[: len(direct)], direct, atol=1e-5)


def test_taylor_nonzero_dm_matches_direct(instr_small, dm_grid_small):
    """Taylor at any trial DM matches direct dedispersion at that DM (graded mode)."""
    spec = make_filterbank(instr_small, include_frb=True, dm_true=50.0, snr=200.0, seed=42)
    spikes = delta_encode(spec, threshold=0.001)
    plan = TaylorPlan(instr_small, dm_grid_small)
    plane = run_taylor(spikes, plan)
    for k in [10, 50, 100, len(dm_grid_small) - 1]:
        if k >= len(dm_grid_small):
            continue
        dm = dm_grid_small[k]
        direct = direct_dedisperse(spikes, dm, instr_small)
        row = plane[k]
        finite = row[~np.isnan(row)]
        if len(direct) == 0:
            continue
        n_compare = min(len(direct), len(finite))
        assert np.allclose(direct[:n_compare], finite[:n_compare], atol=1e-5), (
            f"Taylor at DM={dm} disagrees with direct"
        )


def test_sdg_matches_taylor(instr_small, dm_grid_small):
    """SDG with default cluster_size=4 produces the same DM-time plane as Taylor."""
    spec = make_filterbank(instr_small, include_frb=True, dm_true=50.0, snr=200.0, seed=42)
    spikes = delta_encode(spec, threshold=0.001)
    taylor_plan = TaylorPlan(instr_small, dm_grid_small)
    sdg_plan = SDGPlan(instr_small, dm_grid_small)
    taylor_plane = run_taylor(spikes, taylor_plan)
    sdg_plane = run_sdg(spikes, sdg_plan)
    # Compare per row; note that Taylor and SDG compute the same arithmetic via
    # different group structures, so they should match exactly (not just up to
    # floating-point noise).
    for k in range(0, len(dm_grid_small), max(1, len(dm_grid_small) // 20)):
        ta = taylor_plane[k]
        sd = sdg_plane[k]
        valid = ~(np.isnan(ta) | np.isnan(sd))
        if not valid.any():
            continue
        assert np.allclose(ta[valid], sd[valid], atol=1e-5), f"SDG and Taylor disagree at DM idx {k}"


def test_fdmt_no_smear_doesnt_replicate_single_spike(instr_small):
    """A single spike at one (channel, time) should appear in exactly one
    output time bin per delta row when no_smear init is used.

    With cumsum init the spike replicates across multiple time bins (because
    the cumulative integration over delta+1 samples sees the spike for every
    integration window that includes it). This is the bug we're documenting:
    cumsum smears single spikes across the time axis, while no_smear preserves
    the spike's discrete location.
    """
    n_t = instr_small.n_samples
    spikes = np.zeros((instr_small.n_chan, n_t), dtype=np.float32)
    spikes[10, 50] = 1.0  # single spike

    plan = FDMTPlan(instr_small, max_dm=100.0)
    from neurofrb_sdg.fdmt import _initialise

    state_cs = _initialise(spikes, plan, "cumsum")
    state_ns = _initialise(spikes, plan, "no_smear")

    slab_cs = state_cs[10]
    slab_ns = state_ns[10]

    spike_count_per_delta_cs = (slab_cs > 0).sum(axis=1)
    spike_count_per_delta_ns = (slab_ns > 0).sum(axis=1)

    # cumsum: at delta=δ the integration window is δ+1 samples wide, so a
    # single input spike contributes to δ+1 output time bins.
    expected_cs = np.arange(1, len(spike_count_per_delta_cs) + 1)
    assert np.array_equal(spike_count_per_delta_cs, expected_cs), (
        f"Expected cumsum to smear spike across delta+1 time bins but got "
        f"{spike_count_per_delta_cs}"
    )

    # no_smear: every delta row contains the same input data unchanged, so
    # the single spike appears in exactly one time bin per delta row.
    assert np.all(spike_count_per_delta_ns == 1), (
        f"Expected no_smear to keep 1 spike per delta row but got "
        f"{spike_count_per_delta_ns}"
    )
    # And specifically that the spike is at t=50 in every row of no_smear:
    for d in range(slab_ns.shape[0]):
        assert slab_ns[d, 50] == 1.0
        # All other times should be zero
        assert slab_ns[d, :50].sum() + slab_ns[d, 51:].sum() == 0


def test_planning_neuron_counts_consistent(instr_small):
    """All algorithms produce non-zero neuron and synapse counts."""
    dm_grid = integer_delta_dm_grid(max_dm=100.0, instrument=instr_small)
    taylor = TaylorPlan(instr_small, dm_grid)
    fdmt = FDMTPlan(instr_small, max_dm=100.0)
    sdg = SDGPlan(instr_small, dm_grid)
    for name, plan in [("Taylor", taylor), ("FDMT", fdmt), ("SDG", sdg)]:
        assert plan.total_neurons() > 0, f"{name} has zero neurons"
        assert plan.total_synapses() > 0, f"{name} has zero synapses"


def test_imbalanced_cluster_partition(instr_small):
    """Imbalanced cluster partition spans all channels exactly once."""
    parts = make_cluster_partition(instr_small.n_chan, cluster_size=4, balanced=False)
    covered = set()
    for s, e in parts:
        for c in range(s, e):
            assert c not in covered, f"Channel {c} appears in two clusters"
            covered.add(c)
    assert covered == set(range(instr_small.n_chan)), "Not all channels covered"


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
