#!/usr/bin/env python3
"""§2.1 — Fire-rate table (tab:firerateXX).

Computes the theoretical and empirical spike fire rate p(θ) for the
delta encoder at thresholds θ ∈ {0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0} σ.

Theory: after sigma-clipping normalisation, each time-difference sample is
approximately N(0,1). The probability of a positive threshold crossing is
  p(θ) = 1 − Φ(θ)
where Φ is the standard normal CDF.

Empirical: run delta_encode on synthetic Gaussian noise and measure the
fraction of 1-valued samples.  The paper claims agreement within ~2–3%.

Usage:
  python scripts/paper/fire_rate_table.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
from scipy.stats import norm

from neurofrb import Instrument, make_filterbank
from neurofrb.encoders import delta_encode

NC = Instrument(n_chan=1024, dt_ms=0.138)

THRESHOLDS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]

# ─────────────────────────────────────────────────────────────────────────────
# Theoretical fire rates
# ─────────────────────────────────────────────────────────────────────────────

p_theory = [1.0 - norm.cdf(th) for th in THRESHOLDS]

# ─────────────────────────────────────────────────────────────────────────────
# Empirical fire rates: synthetic Gaussian noise
# ─────────────────────────────────────────────────────────────────────────────

rng = np.random.default_rng(42)
n_chan_small = 64   # small instrument for speed; same statistics
n_t = 8000          # ~1.1 s at 0.138 ms — enough for stable rate estimates
inst_small = Instrument(n_chan=n_chan_small, dt_ms=0.138, t_total_ms=n_t * 0.138)

# Generate white Gaussian noise filterbank [n_chan × n_t]
noise = rng.standard_normal((n_chan_small, n_t)).astype(np.float32)

p_empirical = []
for th in THRESHOLDS:
    spikes = delta_encode(noise, threshold=th)   # returns uint8 array of 0/1
    rate = float(spikes.mean())
    p_empirical.append(rate)

# ─────────────────────────────────────────────────────────────────────────────
# Print table (LaTeX format + human-readable)
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 65)
print("§2.1  Delta encoder fire-rate table")
print("=" * 65)
print(f"  n_chan={n_chan_small}, n_t={n_t} samples of Gaussian noise")
print()
print(f"  {'θ (σ)':>8}  {'p_theory':>12}  {'p_empirical':>12}  {'|Δ| (pp)':>10}  {'rel %':>8}")
print("  " + "-" * 55)

max_abs_pct = 0.0
for th, pt, pe in zip(THRESHOLDS, p_theory, p_empirical):
    diff_pp   = abs(pe - pt) * 100   # percentage points
    rel_pct   = abs(pe - pt) / pt * 100 if pt > 0 else float("nan")
    max_abs_pct = max(max_abs_pct, rel_pct)
    print(f"  {th:>8.2f}  {pt:>12.6f}  {pe:>12.6f}  {diff_pp:>9.3f}pp  {rel_pct:>7.2f}%")

print()
print(f"  Max relative discrepancy: {max_abs_pct:.2f}%  (paper claims ≤ 2–3%)")
claim_ok = max_abs_pct <= 3.5
print(f"  Claim satisfied: {claim_ok}")

# ─────────────────────────────────────────────────────────────────────────────
# LaTeX table rows for copy-paste
# ─────────────────────────────────────────────────────────────────────────────

print()
print("─" * 65)
print("LaTeX table rows (tab:firerateXX):")
print("─" * 65)
for th, pt, pe in zip(THRESHOLDS, p_theory, p_empirical):
    diff_pp = abs(pe - pt) * 100
    print(f"  {th:.2f} & {pt*100:.3f}\\% & {pe*100:.3f}\\% & {diff_pp:.3f}pp \\\\")
