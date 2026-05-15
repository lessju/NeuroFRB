from dataclasses import dataclass, field
import numpy as np

from neurofrb.cython.sdg_kernels import combine_node_cython, run_cluster_layer_cython


def _count_level(arrays: list, dt_ms: float, name: str, power_tracker) -> None:
    """Count spike events across all node arrays at one SDG level and record them."""
    total_spikes = 0
    total_nt = 0
    n_neurons = 0
    for arr in arrays:
        if arr is not None and arr.size > 0:
            total_spikes += int(np.count_nonzero(arr))
            total_nt += int(arr.size)
            n_neurons += arr.shape[0]
    power_tracker.record_counts(name, total_spikes, total_nt, n_neurons, dt_ms)


def _run_cluster_layer(spike_padded: np.ndarray, plan, n_t: int,
                       leaf_threshold: int = 0,
                       graded_cap: int = 0) -> tuple[list, list]:
    cluster_outputs = []
    cluster_lengths = []

    for node in plan.levels[0]:
        patterns_arr = node["patterns_arr"]
        n_configs, W = patterns_arr.shape
        c_start = node["chan_start"]

        if n_configs == 0 or W == 0:
            cluster_outputs.append(np.zeros((0, n_t), dtype=np.float32))
            cluster_lengths.append(np.zeros(0, dtype=np.int32))
            continue

        out = run_cluster_layer_cython(spike_padded, patterns_arr, c_start, n_t,
                                       leaf_threshold, graded_cap)
        lengths = np.full(n_configs, n_t, dtype=np.int32)

        cluster_outputs.append(out)
        cluster_lengths.append(lengths)

    return cluster_outputs, cluster_lengths


def run_sdg(spike_input: np.ndarray, plan,
            leaf_threshold: int = 0, internal_threshold: int = 0,
            graded_cap: int = 0,
            power_tracker=None, stage_prefix: str = "SDG") -> np.ndarray:
    """Run the SDG tree on spike_input and return the DM-time output plane.

    Three tree modes (select at most one):

    A. **Binary** (leaf_threshold > 0 or internal_threshold > 0):
       Each node emits 1.0 if its accumulated sum >= threshold, else 0.0.
       Outputs are {0, 1} at every level.  No sqrt(n_chan) normalisation.

    B. **Graded** (graded_cap > 0, thresholds = 0):
       Each node emits min(sum_of_inputs, graded_cap) as an integer count.
       A node with all-zero inputs emits 0 (does not "fire").
       Recommended: graded_cap=15 (4-bit, sufficient for B=8 branching).
       No sqrt(n_chan) normalisation; the matched filter's MAD adapts.

    C. **Float** (graded_cap = 0, thresholds = 0, default):
       Full float32 accumulation throughout the tree.  The root output is
       normalised by sqrt(n_chan) to give per-channel-equivalent units.

    Parameters
    ----------
    spike_input : (n_chan, n_t) float32 — encoded channel spikes.
    plan : SDGPlan with pre-computed tree structure.
    leaf_threshold : int — binary threshold at leaf level (mode A).
    internal_threshold : int — binary threshold at internal levels (mode A).
    graded_cap : int — integer cap applied after each accumulation (mode B).
        0 = disabled.  15 = 4-bit graded (recommended).
    """
    instr = plan.instrument
    n_t = spike_input.shape[1]
    n_dm = len(plan.dm_grid)

    spike_input = np.ascontiguousarray(spike_input, dtype=np.float32)

    cluster_max_shift = int(max(
        (node["patterns_arr"].max() for node in plan.levels[0]
         if node["patterns_arr"].size > 0),
        default=0,
    ))

    if cluster_max_shift > 0:
        spike_padded = np.zeros((spike_input.shape[0], n_t + cluster_max_shift), dtype=np.float32)
        spike_padded[:, :n_t] = spike_input
    else:
        spike_padded = spike_input

    # Level 0: leaf clusters consume spike_padded and produce cluster-level outputs.
    prev_data, prev_lengths = _run_cluster_layer(spike_padded, plan, n_t,
                                                  leaf_threshold, graded_cap)
    del spike_padded

    if power_tracker is not None:
        _count_level(prev_data, plan.instrument.dt_ms, f"{stage_prefix} L0", power_tracker)

    for l_idx in range(1, plan.n_levels):
        n_nodes = len(plan.levels[l_idx])

        curr_data = [None] * n_nodes
        curr_lengths = [None] * n_nodes

        for i, node in enumerate(plan.levels[l_idx]):

            # Promoted nodes: a cluster whose DM range spans only one config
            # at the next level is passed straight through without combining.
            if node.get("combine_table") is None and "child_indices_arr" not in node:
                idx = next(j for j, pn in enumerate(plan.levels[l_idx - 1])
                           if pn["chan_start"] == node["chan_start"]
                           and pn["chan_end"] == node["chan_end"])
                curr_data[i] = prev_data[idx]
                curr_lengths[i] = prev_lengths[idx]
                prev_data[idx] = None
                prev_lengths[idx] = None
                continue

            out_data, out_lens = combine_node_cython(
                prev_data,
                prev_lengths,
                node["child_indices_arr"],
                node["child_cids_arr"],
                node["child_shifts_arr"],
                len(node["configs"]),
                internal_threshold,
                graded_cap,
            )

            curr_data[i] = out_data
            curr_lengths[i] = out_lens

            # Free child buffers immediately to keep peak memory low.
            for c_idx in node["child_indices_arr"]:
                prev_data[c_idx] = None
                prev_lengths[c_idx] = None

        prev_data = curr_data
        prev_lengths = curr_lengths

        if power_tracker is not None:
            _count_level(prev_data, plan.instrument.dt_ms,
                         f"{stage_prefix} L{l_idx}", power_tracker)

    root_state = prev_data[0]
    root_lens = prev_lengths[0]
    root_node = plan.levels[-1][0]

    if root_state is None or root_state.shape[0] == 0:
        return np.full((n_dm, n_t), np.nan, dtype=np.float32)

    max_len = int(np.max(root_lens)) if len(root_lens) > 0 else 0
    result = np.full((n_dm, max_len), np.nan, dtype=np.float32)
    cft = root_node["config_for_trial_arr"]

    for k in range(n_dm):
        cid = cft[k]
        if cid < root_state.shape[0]:
            valid_t = root_lens[cid]
            if valid_t > 0:
                result[k, :valid_t] = root_state[cid, :valid_t]

    # Float mode only: normalise to per-channel units so the matched filter
    # threshold is independent of n_chan.
    # Binary and graded modes skip this — the MAD normalisation in the
    # matched filter adapts to whatever scale the tree produces.
    if leaf_threshold == 0 and internal_threshold == 0 and graded_cap == 0:
        result /= np.sqrt(instr.n_chan)

    return result
