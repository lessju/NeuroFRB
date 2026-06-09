#!/usr/bin/env python3
"""§3.2 — Width-floor / threshold sweep table (tab:widthXX).

Sweeps binary-mode thresholds K_L (leaf, fanin C=4) and K_I (internal,
fanin B=8) over the viable parameter space and measures peak matched-filter
S/N for four representative (DM, width) test cases, one per scrunch band.

Structural constraints on K_I:
  - K_I ≥ B_ROOT = 4: root (fanin=4) would require ALL 4 inputs simultaneously.
    Integer-delay quantisation ensures at least one quadrant is systematically
    offset by ±0.5 samples, so ALL-4 is never met even for bright wide pulses.
    K_I ≥ B_ROOT is therefore excluded from the sweep.
  - K_I=1 with p_noise ≥ 0.99 (K_L=1 or K_L=2): the tree fires on essentially
    every sample, burying any signal. Marked [skip] and not simulated.

Tree geometry (NC: 1024 ch, C=4 leaf fanin, B=8 internal fanin):
  256 leaf clusters → 32 L1 nodes (B=8) → 4 L2 nodes (B=8) → 1 root (B_ROOT=4)
  Total: 4 levels (1 leaf + 3 internal).

Test cases cover one DM per scrunch band (S=1, 2, 4, 8):
  S=1: DM=50  / 5.0ms  (W_scrunched=36)   band 0–289 pc/cm³
  S=2: DM=400 / 2.0ms  (W_scrunched=7)    band 289–578 pc/cm³
  S=4: DM=800 / 1.0ms  (W_scrunched=2)    band 578–1157 pc/cm³
  S=8: DM=2000/ 0.5ms  (W_scrunched=1)    band 1157–2314 pc/cm³

Usage:
  python scripts/paper/width_floor_table.py [--n-inject N] [--no-latex]
"""

import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
from scipy.stats import binom, norm

from neurofrb import Instrument, inject_frb, heimdall_dm_grid
from neurofrb.multirate import auto_scrunch_bands
from neurofrb.encoders import encode
from neurofrb.matched_filters import boxcar_matched_filter_dm_scaled_fast
from neurofrb.snd import SNDPlan, make_cluster_partition
from neurofrb.instrument import channel_delays_samples

from neurofrb.cython.snd import run_snd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--n-inject", type=int, default=5,
                    help="Injections per test case (default 5)")
parser.add_argument("--no-latex", action="store_true",
                    help="Skip LaTeX output")
args = parser.parse_args()

# ─────────────────────────────────────────────────────────────────────────────
# Instrument and tree geometry
# ─────────────────────────────────────────────────────────────────────────────

NC = Instrument(n_chan=1024, dt_ms=0.138)

C      = 4   # leaf cluster fanin
B      = 8   # internal tree fanin (L1 and L2)
B_ROOT = 4   # root fanin: 4 L2 nodes feed 1 root  (= 256 / 8 / 8 = 4)
N_LEVELS = 4 # leaf + L1 + L2 + root

THETA        = 1.5   # encoder threshold (binary and float)
THETA_GRADED = 2.5   # recommended graded encoder threshold
GRADED_CAP   = 255   # 8-bit cap (full unsigned range; avoids saturation for all tested thresholds)
SNR_IN       = 20.0  # injected pulse S/N (bright; reliable detection)

# K_I ≥ B_ROOT=4 is excluded: ALL-4 root quorum is never met due to
# quantisation-induced quadrant misalignment (see module docstring).
K_L_RANGE = [1, 2, 3, 4]   # leaf threshold (1..C)
K_I_RANGE = [1, 2, 3]      # internal threshold (1..B_ROOT-1)

# Minimum p_noise above which a row is useless (tree always fires → no signal/noise contrast).
P_NOISE_SKIP = 0.99

# Test cases: one per scrunch band — (DM pc/cm³, width_ms)
# Band boundaries for NC: smearing(DM) = K_DM·DM·Δf/f_c³; S→2S when smearing = 2S·Δt.
# Results: S=1 for DM<289, S=2 for 289-578, S=4 for 578-1157, S=8 for 1157-2314 pc/cm³.
TEST_CASES = [
    ( 50,  5.0),   # S=1 band, W_scrunched=36
    (400,  2.0),   # S=2 band, W_scrunched≈7
    (800,  1.0),   # S=4 band, W_scrunched=2
    (2000, 0.5),   # S=8 band, W_scrunched=1
]

# ─────────────────────────────────────────────────────────────────────────────
# Cascade noise model
# ─────────────────────────────────────────────────────────────────────────────

def cascade_noise_rate(p0: float, K_L: int, K_I: int) -> float:
    """Analytic noise fire-rate at the tree root.

    Level 0 (leaf cluster): fanin=C=4, threshold=K_L.
    Levels 1–2 (L1, L2):    fanin=B=8, threshold=K_I.
    Level 3 (root):          fanin=B_ROOT=4, threshold=K_I.
    """
    p = 1.0 - binom.cdf(K_L - 1, C, p0)
    for _ in range(N_LEVELS - 2):                     # L1 and L2, fanin=B=8
        p = 1.0 - binom.cdf(K_I - 1, B, p)
    p = 1.0 - binom.cdf(K_I - 1, B_ROOT, p)          # root, fanin=B_ROOT=4
    return p

def predicted_snr(p_noise: float, W: int) -> float:
    """Matched-filter S/N assuming all W signal samples trigger the root."""
    if p_noise >= 1.0:
        return float("nan")
    if p_noise <= 0.0:
        return float("inf")
    denom = np.sqrt(p_noise * (1.0 - p_noise) * W)
    return (1.0 - p_noise) * W / denom if denom > 0 else float("inf")

# ─────────────────────────────────────────────────────────────────────────────
# Pre-compute per-test-case geometry and injected spikes
# ─────────────────────────────────────────────────────────────────────────────

nc_bands = auto_scrunch_bands(3000.0, NC)

def scrunch_for_dm(dm: float) -> int:
    for s, lo, hi in nc_bands:
        if lo <= dm <= hi:
            return s
    return nc_bands[-1][0]

print("Building plans and pre-injecting pulses …", flush=True)

cases = []
for dm, width_ms in TEST_CASES:
    S = scrunch_for_dm(dm)
    W_scrunched = max(1, int(round(width_ms / (NC.dt_ms * S))))

    dm_lo = max(1.0, dm - 200.0)
    dm_hi = min(3000.0, dm + 200.0)
    dm_grid = heimdall_dm_grid(dm_hi, NC, min_dm=dm_lo)

    inst_s = Instrument(f_centre_mhz=NC.f_centre_mhz, bw_mhz=NC.bw_mhz,
                        n_chan=NC.n_chan, dt_ms=NC.dt_ms * S)

    max_delay = int(channel_delays_samples(dm_hi, NC).max()
                    - channel_delays_samples(dm_hi, NC).min())
    n_t_native = max(max_delay * 2 + 1000, 4000)

    plan = SNDPlan(
        dm_grid=dm_grid,
        instrument=inst_s,
        cluster_partition=make_cluster_partition(NC.n_chan, cluster_size=C),
        branching_factor=B,
    )

    rng = np.random.default_rng(42 + int(dm))

    bin_spikes_list = []
    grd_spikes_list = []
    t_idx_list      = []

    for trial in range(args.n_inject):
        t0_native = n_t_native // 3 + trial * 200
        t0_ms = t0_native * NC.dt_ms

        noise = rng.standard_normal((NC.n_chan, n_t_native)).astype(np.float32)
        spec  = inject_frb(noise, t0_ms, dm, width_ms, SNR_IN, NC)

        n_t_s  = n_t_native // S
        spec_s = spec[:, :n_t_s * S].reshape(NC.n_chan, n_t_s, S).mean(axis=-1)

        bin_spikes_list.append(encode(spec_s, mode="delta", threshold=THETA))
        grd_spikes_list.append(encode(spec_s, mode="delta", threshold=THETA_GRADED))
        t_idx_list.append(t0_native // S)

    cases.append(dict(
        dm=dm, width_ms=width_ms, S=S, W_scrunched=W_scrunched,
        dm_grid=dm_grid, inst_s=inst_s, plan=plan,
        bin_spikes=bin_spikes_list, grd_spikes=grd_spikes_list,
        t_idx_list=t_idx_list, n_t_s=n_t_native // S,
    ))
    print(f"  DM={dm:>5.0f}  W={width_ms}ms  S={S}  W_scrunched={W_scrunched}", flush=True)

# ─────────────────────────────────────────────────────────────────────────────
# Helper: measure mean peak S/N for one set of pre-computed spikes
# ─────────────────────────────────────────────────────────────────────────────

def measure_snr(case: dict, spikes_list: list,
                K_L: int = 0, K_I: int = 0, graded_cap: int = 0) -> float:
    is_binary = (K_L > 0 or K_I > 0)
    plan      = case["plan"]
    dm_grid   = case["dm_grid"]
    inst_s    = case["inst_s"]
    dm_idx_t  = int(np.argmin(np.abs(dm_grid - case["dm"])))

    snr_list = []
    for spikes, t_idx in zip(spikes_list, case["t_idx_list"]):
        plane = run_snd(spikes, plan,
                        leaf_threshold=K_L, internal_threshold=K_I,
                        graded_cap=graded_cap)

        noise_floor = 0.15 if is_binary else 0.0
        mf, _ = boxcar_matched_filter_dm_scaled_fast(
            plane, dm_grid, inst_s,
            base_widths=(1, 2, 4, 8, 16),
            smearing_factor=0.1,
            noise_floor=noise_floor,
        )

        dm_win = 20
        t_win  = max(20, int(2 * case["width_ms"] / (NC.dt_ms * case["S"])))
        r_lo = max(0, dm_idx_t - dm_win);  r_hi = min(mf.shape[0], dm_idx_t + dm_win)
        c_lo = max(0, t_idx    - t_win);   c_hi = min(mf.shape[1], t_idx    + t_win)
        snr_list.append(float(np.nanmax(mf[r_lo:r_hi, c_lo:c_hi])))
    return float(np.mean(snr_list))

# ─────────────────────────────────────────────────────────────────────────────
# Reference rows: graded and float
# ─────────────────────────────────────────────────────────────────────────────

print("\nComputing reference rows (graded, float) …", flush=True)
ref_rows = {}
for label, kw, spikes_key in [
    ("graded", {"graded_cap": GRADED_CAP}, "grd_spikes"),
    ("float",  {},                          "bin_spikes"),
]:
    ref_rows[label] = [measure_snr(c, c[spikes_key], **kw) for c in cases]
    print(f"  {label} done", flush=True)

# ─────────────────────────────────────────────────────────────────────────────
# Binary threshold sweep
# ─────────────────────────────────────────────────────────────────────────────

p0_noise = 1.0 - norm.cdf(THETA)

print("\nSweeping (K_L, K_I) …", flush=True)

sweep_rows = []
for K_L in K_L_RANGE:
    for K_I in K_I_RANGE:
        p_noise = cascade_noise_rate(p0_noise, K_L, K_I)

        if p_noise >= P_NOISE_SKIP:
            print(f"  K_L={K_L}  K_I={K_I}  p_noise={p_noise:.2e}  [skip: tree always fires]",
                  flush=True)
            sweep_rows.append(dict(K_L=K_L, K_I=K_I, p_noise=p_noise,
                                   pred_snr=float("nan"), snrs=None))
            continue

        W_hard = min(c["W_scrunched"] for c in cases)
        pred   = predicted_snr(p_noise, W_hard)

        snrs = [measure_snr(c, c["bin_spikes"], K_L=K_L, K_I=K_I) for c in cases]
        sweep_rows.append(dict(K_L=K_L, K_I=K_I, p_noise=p_noise, pred_snr=pred, snrs=snrs))
        status = "  ".join(f"{s:6.1f}" for s in snrs)
        print(f"  K_L={K_L}  K_I={K_I}  p_noise={p_noise:.2e}  SNRs: {status}", flush=True)

# ─────────────────────────────────────────────────────────────────────────────
# Print table
# ─────────────────────────────────────────────────────────────────────────────

col_w = 9

def _pnoise_str(p):
    if p < 1e-15: return "< 1e-15"
    if p < 1e-9:  return f"{p:.2e}"
    return f"{p:.4f}"

def _snr_str(s):
    return f"{s:>{col_w}.1f}"

def _pred_str(p):
    return "∞" if np.isinf(p) else ("—" if np.isnan(p) else f"{p:.1f}")

tc_hdr = "  ".join(f"{'DM'+str(int(c['dm']))+'/W'+str(c['W_scrunched'])+'s':>{col_w}}" for c in cases)
print()
print("=" * 95)
print("§3.2  Binary threshold sweep  (θ=1.5σ, C=4, B=8, B_root=4, 4 levels)")
print("      K_I ≥ B_ROOT=4 excluded (root quorum impossible under quantisation)")
print("=" * 95)
print(f"  NC: {NC.n_chan} ch, dt={NC.dt_ms} ms  |  n_inject={args.n_inject}  |  SNR_in={SNR_IN}")
print()
print(f"  {'K_L':>4}  {'K_I':>4}  {'p_noise':>12}  {'pred(W=1)':>10}  {tc_hdr}")
print("  " + "─" * 93)

prev_KL = None
for r in sweep_rows:
    if r["K_L"] != prev_KL:
        if prev_KL is not None:
            print("  " + "─" * 93)
        prev_KL = r["K_L"]

    if r["snrs"] is None:
        print(f"  {r['K_L']:>4d}  {r['K_I']:>4d}  {_pnoise_str(r['p_noise']):>12}  "
              f"{'—':>10}  {'[always fires — skipped]':>{col_w * 4 + 6}}")
    else:
        snr_cols = "  ".join(_snr_str(s) for s in r["snrs"])
        print(f"  {r['K_L']:>4d}  {r['K_I']:>4d}  {_pnoise_str(r['p_noise']):>12}  "
              f"{_pred_str(r['pred_snr']):>10}  {snr_cols}")

print("  " + "─" * 93)
print()
print("  Reference rows  (no threshold sweep):")
for label in ("graded", "float"):
    theta_s  = f"θ={THETA_GRADED}σ" if label == "graded" else f"θ={THETA}σ"
    snr_cols = "  ".join(_snr_str(s) for s in ref_rows[label])
    print(f"  {'─':>4}  {'─':>4}  {'—':>12}  {'—':>10}  {snr_cols}  ← {label} ({theta_s})")

print()
print("  Test case geometry (one per scrunch band):")
for c in cases:
    print(f"    DM={c['dm']:>5.0f}  W={c['width_ms']}ms  S={c['S']}  "
          f"dt_s={NC.dt_ms*c['S']:.3f}ms  W_scrunched={c['W_scrunched']}")

# ─────────────────────────────────────────────────────────────────────────────
# LaTeX output
# ─────────────────────────────────────────────────────────────────────────────

if args.no_latex:
    sys.exit(0)

print()
print("─" * 95)
print("LaTeX table rows (tab:widthXX):")
print("─" * 95)
print("% Binary threshold sweep  (K_I≥B_ROOT=4 omitted; skipped rows omitted)")
prev_KL = None
for r in sweep_rows:
    if r["snrs"] is None:
        continue   # skip rows where tree always fires
    if r["K_L"] != prev_KL:
        if prev_KL is not None:
            print("  \\midrule")
        prev_KL = r["K_L"]

    p = r["p_noise"]
    if p < 1e-15:
        p_tex = r"$< 10^{-15}$"
    elif p < 1e-9:
        exp = int(np.floor(np.log10(p)))
        man = p / 10**exp
        p_tex = rf"${man:.1f}\times10^{{{exp}}}$"
    else:
        p_tex = f"${p:.4f}$"

    pred = r["pred_snr"]
    pred_tex = r"$\infty$" if np.isinf(pred) else ("—" if np.isnan(pred) else f"${pred:.1f}$")

    snr_cols = " & ".join(f"${s:.1f}$" for s in r["snrs"])
    print(f"  {r['K_L']} & {r['K_I']} & {p_tex} & {pred_tex} & {snr_cols} \\\\")

print()
print("% Reference rows")
for label in ("graded", "float"):
    theta_s   = THETA_GRADED if label == "graded" else THETA
    snr_cols  = " & ".join(f"${s:.1f}$" for s in ref_rows[label])
    mode_label = "Graded" if label == "graded" else "Float"
    print(f"  \\multicolumn{{2}}{{c}}{{{mode_label} (\\theta={theta_s}\\sigma)}} & — & — & {snr_cols} \\\\")
