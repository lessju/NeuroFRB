# cython: boundscheck=False, wraparound=False, nonecheck=False, cdivision=True
import numpy as np
cimport numpy as cnp

def run_cluster_layer_cython(
        cnp.ndarray[cnp.float32_t, ndim=2] spike_padded,
        cnp.ndarray[cnp.int64_t, ndim=2] patterns_arr,
        int c_start,
        int n_t,
        int binary_threshold=0,
        int graded_cap=0,
):
    """Accumulate C channel spikes for each DM config.

    Modes (mutually exclusive; binary_threshold takes priority):
      binary_threshold > 0 : emit 1.0 if sum >= binary_threshold, else 0.0
      graded_cap > 0       : emit min(sum, graded_cap) as integer count
      both == 0            : emit raw float32 sum (float mode)
    """
    cdef int n_configs = patterns_arr.shape[0]
    cdef int W = patterns_arr.shape[1]
    cdef cnp.ndarray[cnp.float32_t, ndim=2] out = np.zeros((n_configs, n_t), dtype=np.float32)

    cdef int k, ci, t, shift
    cdef float v
    for k in range(n_configs):
        for ci in range(W):
            shift = patterns_arr[k, ci]
            for t in range(n_t):
                out[k, t] += spike_padded[c_start + ci, t + shift]
        if binary_threshold > 0:
            for t in range(n_t):
                out[k, t] = 1.0 if out[k, t] >= binary_threshold else 0.0
        elif graded_cap > 0:
            for t in range(n_t):
                v = out[k, t]
                if v > graded_cap:
                    out[k, t] = <float>graded_cap
    return out

def combine_node_cython(
        list prev_nodes,
        list prev_lengths,
        cnp.ndarray[cnp.intp_t, ndim=1] child_indices_arr,
        cnp.ndarray[cnp.intp_t, ndim=2] child_cids_arr,
        cnp.ndarray[cnp.intp_t, ndim=2] child_shifts_arr,
        int n_out_configs,
        int binary_threshold=0,
        int graded_cap=0,
):
    cdef int n_children = child_indices_arr.shape[0]
    if n_children == 0 or n_out_configs == 0:
        return np.zeros((0, 0), dtype=np.float32), np.zeros(0, dtype=np.int32)

    cdef cnp.ndarray[cnp.int32_t, ndim=1] out_lengths = np.zeros(n_out_configs, dtype=np.int32)

    cdef int cid, ci, c_idx, c_cid, shift, t, max_t, child_len, actual_max_nt
    cdef float v
    cdef cnp.ndarray[cnp.float32_t, ndim=2] child_data
    cdef cnp.ndarray[cnp.int32_t, ndim=1] child_lens

    # First pass: compute valid output length per config and the allocation size.
    actual_max_nt = 0
    for cid in range(n_out_configs):
        max_t = 2147483647

        for ci in range(n_children):
            c_idx = child_indices_arr[ci]
            c_cid = child_cids_arr[cid, ci]
            shift = child_shifts_arr[cid, ci]

            child_lens = prev_lengths[c_idx]
            child_len = child_lens[c_cid]

            if child_len - shift < max_t:
                max_t = child_len - shift

        if max_t < 0:
            max_t = 0

        out_lengths[cid] = max_t
        if max_t > actual_max_nt:
            actual_max_nt = max_t

    cdef cnp.ndarray[cnp.float32_t, ndim=2] out = np.zeros((n_out_configs, actual_max_nt), dtype=np.float32)

    # Second pass: accumulate, then threshold per config if binary mode is active.
    for cid in range(n_out_configs):
        max_t = out_lengths[cid]
        if max_t > 0:
            for ci in range(n_children):
                c_idx = child_indices_arr[ci]
                c_cid = child_cids_arr[cid, ci]
                shift = child_shifts_arr[cid, ci]
                child_data = prev_nodes[c_idx]

                for t in range(max_t):
                    out[cid, t] += child_data[c_cid, t + shift]

            if binary_threshold > 0:
                for t in range(max_t):
                    out[cid, t] = 1.0 if out[cid, t] >= binary_threshold else 0.0
            elif graded_cap > 0:
                for t in range(max_t):
                    v = out[cid, t]
                    if v > graded_cap:
                        out[cid, t] = <float>graded_cap

    return out, out_lengths
