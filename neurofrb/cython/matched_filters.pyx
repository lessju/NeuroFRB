from libc.math cimport sqrt, fmax
import numpy as np
cimport numpy as cnp

def run_matched_filter_cython(
        cnp.ndarray[cnp.float32_t, ndim=2] dm_plane,
        cnp.ndarray[cnp.uint8_t, ndim=2] valid_mask,
        list row_widths,
        float noise_sigma_input,
        float noise_floor,
):
    """O(N) Cumulative Sum replacement for np.convolve boxcar filtering.

    Returns (snr_plane, best_width_plane) where best_width_plane[k, t] holds
    the boxcar width (in samples) that achieved the maximum SNR at that pixel.
    """
    cdef int n_dm = dm_plane.shape[0]
    cdef int n_t = dm_plane.shape[1]

    cdef cnp.ndarray[cnp.float32_t, ndim=2] out = np.full((n_dm, n_t), -np.inf, dtype=np.float32)
    cdef cnp.ndarray[cnp.int32_t, ndim=2] best_w = np.zeros((n_dm, n_t), dtype=np.int32)
    # The cumulative sum array is 1 element larger to allow easy difference calculations
    cdef cnp.ndarray[cnp.float32_t, ndim=1] cumsum = np.zeros(n_t + 1, dtype=np.float32)

    cdef int k, t, w_idx, W, shift, start, end, valid_count
    cdef float val, mu, sigma, sum_val, mf_val, inv_sigma_w
    cdef cnp.ndarray[cnp.int32_t, ndim=1] widths

    cdef float sum_x, sum_x2

    for k in range(n_dm):
        widths = row_widths[k]
        if widths.shape[0] == 0:
            continue

        # 1. Compute Valid Statistics and build the CumSum array in one pass
        valid_count = 0
        sum_x = 0.0
        sum_x2 = 0.0

        cumsum[0] = 0.0
        for t in range(n_t):
            if valid_mask[k, t]:
                val = dm_plane[k, t]
                valid_count += 1
                sum_x += val
                sum_x2 += val * val
                cumsum[t + 1] = cumsum[t] + val
            else:
                cumsum[t + 1] = cumsum[t]  # Treat NaNs as 0.0 in the sum

        if valid_count == 0:
            continue

        mu = sum_x / valid_count
        if noise_sigma_input > 0:
            sigma = noise_sigma_input
        else:
            # Fast variance calculation: E[x^2] - (E[x])^2
            sigma = sqrt(fmax(0.0, (sum_x2 / valid_count) - (mu * mu))) + 1e-9
            # For binary/sparse planes the natural sigma is tiny (~sqrt(p)),
            # making isolated single-fire events appear as high-SNR detections.
            # Floor sigma so that a single fire in the largest boxcar gives SNR < threshold.
            if noise_floor > 0.0:
                sigma = fmax(sigma, noise_floor)

        # 2. Extract Boxcar sums in O(1) time per pixel per width
        for w_idx in range(widths.shape[0]):
            W = widths[w_idx]
            if W > n_t:
                continue

            # Replicates np.convolve(mode="same") centering logic
            shift = (W - 1) // 2
            inv_sigma_w = 1.0 / (sigma * sqrt(float(W)))

            for t in range(n_t):
                if not valid_mask[k, t]:
                    continue

                start = t - W + 1 + shift
                end = t + shift

                # Zero-padding edge logic
                if start < 0: start = 0
                if end >= n_t: end = n_t - 1

                sum_val = cumsum[end + 1] - cumsum[start]
                mf_val = (sum_val - mu * float(W)) * inv_sigma_w

                if mf_val > out[k, t]:
                    out[k, t] = mf_val
                    best_w[k, t] = W

    return out, best_w