#!/usr/bin/env python3
"""§2.2 — Cascade noise table (tab:cascadeXX).

Covers all three SND tree modes:

MODE A — Binary (leaf_threshold K_L, internal_threshold K_I):
  Each node fires iff ≥ K_I of its B children fire (≥ K_L for leaf).
  The noise fire rate at the root follows the binomial cascade formula:
    p_{ℓ+1} = P(Bin(fanin, p_ℓ) ≥ K_I) = 1 − CDF_binom(K_I − 1, fanin, p_ℓ)
  Level 0 → 1 uses cluster_size C=4; subsequent levels use B=8 (B_root=4 at root).

MODE B — Graded 8-bit (graded_cap=255):
  Each node emits min(sum_of_children, cap). No threshold — always accumulates.
  Noise statistics (E[root], std[root]) are computed via Monte Carlo.
  S/N is (cap − E[noise]) / std[noise] for a saturating bright pulse.

MODE C — Float (no cap, no threshold):
  Each node emits the real-valued sum. Noise is Gaussian by CLT.
  S/N at the root is approximately sqrt(n_leaf) × pulse_amplitude.

NC tree parameters: C=4 cluster, B=8 internal, B_root=4, 4 levels total.
(1024 ch / C=4 = 256 leaves → /8 = 32 → /8 = 4 → /4 = 1 root)

Usage:
  python scripts/paper/cascade_table.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
from scipy.stats import binom, norm

# NC tree structure
C       = 4          # cluster size (leaf fanin)
B       = 8          # internal fanin (levels 1, 2)
B_ROOT  = 4          # root fanin (level 3 → root)
FANINS  = [C, B, B, B_ROOT]   # one entry per level transition
N_LEVELS = len(FANINS)
CAP     = 255        # graded mode cap (8-bit, full unsigned range)

THRESHOLDS = [1.0, 1.5, 2.0]
K_I_RANGE  = [1, 2, 3, 4, 5]
W_SAMPLES  = 8       # matched filter boxcar width


# ─────────────────────────────────────────────────────────────────────────────
# MODE A — Binary cascade
# ─────────────────────────────────────────────────────────────────────────────

def binary_cascade_noise_rate(p0: float, K_I: int) -> float:
    """Propagate binary noise fire rate through the cascaded threshold."""
    p = p0
    for ell, fanin in enumerate(FANINS):
        p = 1.0 - binom.cdf(K_I - 1, fanin, p)
    return p


def binary_predicted_snr(p_noise: float, W: int) -> float:
    if p_noise >= 1.0:
        return float("nan")
    if p_noise <= 0.0:
        return float("inf")
    denom = np.sqrt(p_noise * (1.0 - p_noise) * W)
    return (1.0 - p_noise) * W / denom if denom > 0 else float("inf")


# ─────────────────────────────────────────────────────────────────────────────
# MODE B — Graded cascade (Monte Carlo)
# ─────────────────────────────────────────────────────────────────────────────

def _graded_level(inputs: np.ndarray, fanin: int, cap: int) -> np.ndarray:
    """Combine a set of leaf/node values into parent values (vectorised).

    inputs : (n_nodes × fanin, N_samples) — each block of `fanin` rows is one parent.
    Returns (n_nodes, N_samples) array of capped sums.
    """
    n_total, N = inputs.shape
    n_parents = n_total // fanin
    out = inputs.reshape(n_parents, fanin, N).sum(axis=1)
    return np.clip(out, 0, cap)


def graded_cascade_stats(p0: float, n_samples: int = 200_000, seed: int = 0
                         ) -> dict:
    """Monte Carlo simulation of the graded cascade for a single DM trial.

    Simulates `n_samples` independent timesteps. At each step, each leaf input
    fires (1) with probability p0 (noise only; no signal).

    Returns dict with:
      noise_mean, noise_std, noise_p_nonzero,
      signal_output (bright signal = every input fires, all caps saturate),
      predicted_snr_W8 (matched-filter S/N for W=W_SAMPLES boxcar).
    """
    rng = np.random.default_rng(seed)

    # Leaf inputs: C × n_leaf leaf nodes × N samples
    n_leaves = 256           # 1024 channels / C=4
    # Each leaf node has C=4 binary inputs
    leaf_inputs = (rng.random((C * n_leaves, n_samples)) < p0).astype(np.float32)

    # Level 0 → leaf nodes
    level = _graded_level(leaf_inputs, C, CAP)  # (n_leaves, N)
    # Level 1
    level = _graded_level(level, B, CAP)         # (32, N)
    # Level 2
    level = _graded_level(level, B, CAP)         # (4, N)
    # Level 3 (root)
    root = _graded_level(level, B_ROOT, CAP)     # (1, N)
    root = root[0]  # (N,)

    noise_mean  = float(root.mean())
    noise_std   = float(root.std())
    noise_p_nz  = float((root > 0).mean())

    # Signal: all inputs fire → every level saturates at cap
    # leaf: min(C, cap) = 4; L1: min(8×4, cap)=min(32,15)=15; L2: min(8×15,15)=15; root: min(4×15,15)=15
    sig_out = float(min(C, CAP))
    for fanin in FANINS[1:]:
        sig_out = float(min(fanin * sig_out, CAP))

    # Predicted S/N for a W-sample boxcar matched filter on the root output
    # S/N ≈ (sig_out − noise_mean) × sqrt(W) / noise_std
    if noise_std > 0:
        pred_snr = (sig_out - noise_mean) * np.sqrt(W_SAMPLES) / noise_std
    else:
        pred_snr = float("inf")

    return dict(
        p0=p0,
        noise_mean=noise_mean,
        noise_std=noise_std,
        noise_p_nonzero=noise_p_nz,
        signal_output=sig_out,
        predicted_snr_W8=pred_snr,
    )


# ─────────────────────────────────────────────────────────────────────────────
# MODE C — Float cascade (analytical via CLT)
# ─────────────────────────────────────────────────────────────────────────────

def float_cascade_stats(p0: float) -> dict:
    """Analytical statistics for the float (no-cap, no-threshold) cascade.

    For i.i.d. binary inputs with fire rate p0, by CLT the root output is
    approximately Gaussian. The signal-to-noise ratio at the root for a bright
    pulse is approximately sqrt(n_total_leaf_inputs) × (1 - p0) / sqrt(p0(1-p0)).

    This is the theoretical upper bound; the matched filter achieves sqrt(W) of this.
    """
    n_total_inputs = C * 256   # C × n_leaves = 4 × 256 = 1024 inputs into tree
    # Root output for noise: E = n_total × p0, Var = n_total × p0(1-p0)
    root_noise_mean = n_total_inputs * p0
    root_noise_std  = np.sqrt(n_total_inputs * p0 * (1 - p0))
    # Signal: all inputs fire → root output = n_total = 1024
    root_signal_output = float(n_total_inputs)
    # S/N per sample: (signal − noise_mean) / noise_std
    if root_noise_std > 0:
        snr_per_sample = (root_signal_output - root_noise_mean) / root_noise_std
        pred_snr_W8 = snr_per_sample * np.sqrt(W_SAMPLES)
    else:
        snr_per_sample = pred_snr_W8 = float("inf")

    return dict(
        p0=p0,
        noise_mean=root_noise_mean,
        noise_std=root_noise_std,
        signal_output=root_signal_output,
        predicted_snr_W8=pred_snr_W8,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Print tables
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 75)
print("§2.2a  Mode A — Binary cascade noise table  (C=4, B=8, B_root=4, 4 levels)")
print("=" * 75)
print(f"  W = {W_SAMPLES} scrunched samples for MF S/N prediction")
print()

for theta in THRESHOLDS:
    p0 = 1.0 - norm.cdf(theta)
    print(f"  θ = {theta:.1f} σ  →  p₀(leaf input) = {p0:.5f}")
    print(f"  {'K_I':>5}  {'p_root_noise':>14}  {'predicted S/N':>15}  {'zero?':>6}")
    print("  " + "-" * 48)
    for K_I in K_I_RANGE:
        p_root = binary_cascade_noise_rate(p0, K_I)
        snr    = binary_predicted_snr(p_root, W_SAMPLES)
        zero_flag = "YES" if p_root < 1e-15 else ""
        if p_root < 1e-300:
            p_str = "< 1e-300"
        elif p_root < 1e-10:
            p_str = f"{p_root:.3e}"
        else:
            p_str = f"{p_root:.6f}"
        snr_str = ("saturated" if np.isnan(snr) else
                   "∞" if np.isinf(snr) else f"{snr:.2f}")
        print(f"  {K_I:>5}  {p_str:>14}  {snr_str:>15}  {zero_flag:>6}")
    print()

print("─" * 75)
print("Confirmation: K_I ≥ 5 → zero root fire rate (all tested θ):")
all_zero = True
for theta in THRESHOLDS:
    p0 = 1.0 - norm.cdf(theta)
    for K_I in range(5, 9):
        p_root = binary_cascade_noise_rate(p0, K_I)
        ok = p_root < 1e-15
        all_zero = all_zero and ok
        print(f"  θ={theta:.1f}, K_I={K_I}: p_root = {p_root:.3e}  {'✓' if ok else '✗'}")
print(f"  All K_I ≥ 5 → zero: {all_zero}\n")

# ─────────────────────────────────────────────────────────────────────────────

print("=" * 75)
print("§2.2b  Mode B — Graded cascade statistics  (cap=255, Monte Carlo N=200k)")
print("=" * 75)
print(f"  C={C}, B={B}, B_root={B_ROOT}, {N_LEVELS} levels.  "
      f"Bright signal saturates root at {int(min(C, CAP))} → "
      f"{int(min(B * min(C, CAP), CAP))} → "
      f"{int(min(B * min(B * min(C, CAP), CAP), CAP))} → "
      f"{int(min(B_ROOT * min(B * min(B * min(C, CAP), CAP), CAP), CAP))}")
print()
print(f"  {'θ (σ)':>7}  {'p₀':>8}  "
      f"{'E[noise]':>10}  {'std[noise]':>11}  "
      f"{'sig_out':>9}  {'pred S/N (W=8)':>15}  {'saturated?':>10}")
print("  " + "-" * 80)

# Include non-saturating operating points.
# E[root] < cap requires theta ≥ ~2.25σ for C=4, B=8, B_root=4, cap=15.
GRADED_THRESHOLDS = [1.0, 1.5, 2.0, 2.25, 2.5, 3.0]
graded_results = []
for theta in GRADED_THRESHOLDS:
    p0 = 1.0 - norm.cdf(theta)
    gs = graded_cascade_stats(p0, n_samples=200_000)
    graded_results.append((theta, gs))
    snr_str = f"{gs['predicted_snr_W8']:.2f}" if np.isfinite(gs['predicted_snr_W8']) else "∞"
    saturated = gs['noise_mean'] >= CAP - 0.5
    sat_str = "YES" if saturated else "no"
    print(f"  {theta:>7.2f}  {p0:>8.5f}  "
          f"{gs['noise_mean']:>10.3f}  {gs['noise_std']:>11.3f}  "
          f"{gs['signal_output']:>9.1f}  {snr_str:>15}  {sat_str:>10}")

print()
print("  Note: graded mode does NOT suppress noise via thresholding.")
print("  cap=255 (full unsigned 8-bit) avoids saturation for all practical thresholds;")
print("  at theta=1.5σ the root noise mean ≈68, well below 255.")
print("  Operating point for the paper: theta=2.5σ  (E[root]≈6.4, large dynamic range).")

# ─────────────────────────────────────────────────────────────────────────────

print()
print("=" * 75)
print("§2.2c  Mode C — Float cascade statistics  (analytical via CLT)")
print("=" * 75)
print(f"  {N_LEVELS} levels, no cap.  Root output sums {C * 256} leaf inputs.")
print()
print(f"  {'θ (σ)':>7}  {'p₀':>8}  "
      f"{'E[noise]':>10}  {'std[noise]':>11}  "
      f"{'sig_out':>9}  {'pred S/N (W=8)':>15}")
print("  " + "-" * 67)

for theta in THRESHOLDS:
    p0 = 1.0 - norm.cdf(theta)
    fs = float_cascade_stats(p0)
    snr_str = f"{fs['predicted_snr_W8']:.2f}" if np.isfinite(fs['predicted_snr_W8']) else "∞"
    print(f"  {theta:>7.1f}  {p0:>8.5f}  "
          f"{fs['noise_mean']:>10.2f}  {fs['noise_std']:>11.2f}  "
          f"{fs['signal_output']:>9.0f}  {snr_str:>15}")

# ─────────────────────────────────────────────────────────────────────────────
# LaTeX table rows
# ─────────────────────────────────────────────────────────────────────────────

print()
print("─" * 75)
print("LaTeX rows — Mode A binary (tab:cascadeXX):")
print("─" * 75)
for theta in THRESHOLDS:
    p0 = 1.0 - norm.cdf(theta)
    for K_I in K_I_RANGE[:4]:
        p_root = binary_cascade_noise_rate(p0, K_I)
        snr    = binary_predicted_snr(p_root, W_SAMPLES)
        p_str  = (f"${p_root:.1e}$" if p_root < 1e-10
                  else f"${p_root:.4f}$")
        snr_str = ("sat." if np.isnan(snr) else
                   "$\\infty$" if np.isinf(snr) else f"${snr:.1f}$")
        print(f"  {theta:.1f} & {K_I} & {p_str} & {snr_str} \\\\")
    print("  \\midrule")

print()
print("─" * 75)
print("LaTeX rows — Mode B graded (tab:cascadeXX):")
print("─" * 75)
for theta, gs in graded_results:
    snr_str = (f"${gs['predicted_snr_W8']:.1f}$"
               if np.isfinite(gs['predicted_snr_W8']) else "$\\infty$")
    print(f"  {theta:.1f} & ${gs['noise_mean']:.2f}$ & "
          f"${gs['noise_std']:.2f}$ & {snr_str} \\\\")
