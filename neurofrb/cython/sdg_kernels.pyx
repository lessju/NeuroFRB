# cython: boundscheck=False, wraparound=False, nonecheck=False, cdivision=True
import numpy as np
cimport numpy as cnp

def run_cluster_layer_cython(
        cnp.ndarray[cnp.float32_t, ndim=2] spike_padded,
        cnp.ndarray[cnp.int64_t, ndim=2] patterns_arr,
        int c_start,
        int n_t
):
    cdef int n_configs = patterns_arr.shape[0]
    cdef int W = patterns_arr.shape[1]
    cdef cnp.ndarray[cnp.float32_t, ndim=2] out = np.zeros((n_configs, n_t), dtype=np.float32)

    cdef int k, ci, t, shift
    for k in range(n_configs):
        for ci in range(W):
            shift = patterns_arr[k, ci]
            for t in range(n_t):
                out[k, t] += spike_padded[c_start + ci, t + shift]
    return out

def combine_node_cython(
        list prev_nodes,
        list prev_lengths,  # NEW: List of 1D arrays containing valid lengths
        cnp.ndarray[cnp.intp_t, ndim=1] child_indices_arr,
        cnp.ndarray[cnp.intp_t, ndim=2] child_cids_arr,
        cnp.ndarray[cnp.intp_t, ndim=2] child_shifts_arr,
        int n_out_configs
):
    cdef int n_children = child_indices_arr.shape[0]
    if n_children == 0 or n_out_configs == 0:
        return np.zeros((0, 0), dtype=np.float32), np.zeros(0, dtype=np.int32)

    cdef cnp.ndarray[cnp.float32_t, ndim=2] first_child = prev_nodes[child_indices_arr[0]]
    cdef int max_possible_nt = first_child.shape[1]

    cdef cnp.ndarray[cnp.float32_t, ndim=2] out = np.zeros((n_out_configs, max_possible_nt), dtype=np.float32)
    cdef cnp.ndarray[cnp.int32_t, ndim=1] out_lengths = np.zeros(n_out_configs, dtype=np.int32)

    cdef int cid, ci, c_idx, c_cid, shift, t, max_t, child_len
    cdef cnp.ndarray[cnp.float32_t, ndim=2] child_data
    cdef cnp.ndarray[cnp.int32_t, ndim=1] child_lens

    for cid in range(n_out_configs):
        max_t = 2147483647  # Large int to act as minimum tracker

        # 1. Determine the true shrinking length for this specific config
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

        # 2. Accumulate ONLY up to the valid max_t
        if max_t > 0:
            for ci in range(n_children):
                c_idx = child_indices_arr[ci]
                c_cid = child_cids_arr[cid, ci]
                shift = child_shifts_arr[cid, ci]
                child_data = prev_nodes[c_idx]

                for t in range(max_t):
                    out[cid, t] += child_data[c_cid, t + shift]

    return out, out_lengths