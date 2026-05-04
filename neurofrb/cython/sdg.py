from dataclasses import dataclass, field
import numpy as np

from neurofrb.cython.sdg_kernels import combine_node_cython, run_cluster_layer_cython


def _run_cluster_layer(spike_padded: np.ndarray, plan, n_t: int) -> tuple[list, list]:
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

        out = run_cluster_layer_cython(spike_padded, patterns_arr, c_start, n_t)
        # Level 0 hasn't shrunken yet, so all configs are valid up to n_t
        lengths = np.full(n_configs, n_t, dtype=np.int32)

        cluster_outputs.append(out)
        cluster_lengths.append(lengths)

    return cluster_outputs, cluster_lengths


def run_sdg(spike_input: np.ndarray, plan) -> np.ndarray:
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

    # Now tracks both data and valid lengths
    prev_data, prev_lengths = _run_cluster_layer(spike_padded, plan, n_t)

    for l_idx in range(1, plan.n_levels):
        curr_data = []
        curr_lengths = []
        for node in plan.levels[l_idx]:
            if node["combine_table"] is None:
                # Pass promoted nodes through
                idx = next(i for i, pn in enumerate(plan.levels[l_idx - 1])
                           if pn["chan_start"] == node["chan_start"]
                           and pn["chan_end"] == node["chan_end"])
                curr_data.append(prev_data[idx])
                curr_lengths.append(prev_lengths[idx])
                continue

            out_data, out_lens = combine_node_cython(
                prev_data,
                prev_lengths,
                node["child_indices_arr"],
                node["child_cids_arr"],
                node["child_shifts_arr"],
                len(node["configs"])
            )
            curr_data.append(out_data)
            curr_lengths.append(out_lens)

        prev_data = curr_data
        prev_lengths = curr_lengths

    root_state = prev_data[0]
    root_lens = prev_lengths[0]
    root_node = plan.levels[-1][0]

    if root_state.shape[0] == 0:
        return np.full((n_dm, n_t), np.nan, dtype=np.float32)

    # Crucial Fix: Create result array filled with NaN, NOT zeros
    max_len = int(np.max(root_lens)) if len(root_lens) > 0 else 0
    result = np.full((n_dm, max_len), np.nan, dtype=np.float32)
    cft = root_node["config_for_trial_arr"]

    for k in range(n_dm):
        cid = cft[k]
        if cid < root_state.shape[0]:
            valid_t = root_lens[cid]
            if valid_t > 0:
                result[k, :valid_t] = root_state[cid, :valid_t]

    return result / np.sqrt(instr.n_chan)