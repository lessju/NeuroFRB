#!/usr/bin/env python3
"""§4 — Power table (tab:powerXX).

Estimates on-chip neuromorphic power consumption for the NC pipeline in
binary and float modes, using the power model from Methods:

    P_dyn  = N × r × f_S × E_spike          (dynamic, fire-rate-dependent)
    P_stat = N × f_S × (E_leak + E_SRAM)    (static, per neuron/timestep)
    P_hist = W_buf × f_S × E_mem             (history ring-buffer access)

Energy constants (SpiNNaker 2):
    E_spike = 10 pJ / synaptic event
    E_leak  = 0.2 pJ / neuron / timestep
    E_SRAM  = 0.5 pJ / neuron / timestep
    E_mem   = 25 pJ / 16-bit word (on-chip SRAM)
    On-chip SRAM capacity = 19 MB

GPU baseline (measured RTX 6000 Ada running Heimdall, 130 s file):
    Processing time:  30.45 s  (speedup 4.27×)
    Average GPU draw: 80.84 W
    Duty-cycle-adjusted real-time power: 80.84 / 4.27 = ~18.9 W  (≈ 20.6 W in paper)

Fills: tab:powerXX · abstract [N×] · Results [X] mW, [Y] mW, [Z] mW, [N]×, [X'] mW, [N']×

Usage:
  python scripts/paper/power_table.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
from neurofrb import (
    Instrument,
    heimdall_dm_grid,
    MultiRateOrchestrator,
    PowerModel,
    GpuReference,
)
from neurofrb.multirate import history_buffer_bytes

# ─────────────────────────────────────────────────────────────────────────────
# Instrument and pipeline configs
# ─────────────────────────────────────────────────────────────────────────────

NC = Instrument(n_chan=1024, dt_ms=0.138)
DM_MIN, DM_MAX = 10.0, 3000.0
dm_grid = heimdall_dm_grid(DM_MAX, NC, min_dm=DM_MIN)

# Binary mode: θ=1.5σ encoder, K_I=3, K_L=1
# Graded mode: θ=1.5σ encoder, cap=15, no thresholds
# Float mode:  θ=1.5σ encoder, no thresholds, no cap

def build(mode: str) -> MultiRateOrchestrator:
    # graded uses θ=2.5σ to keep the root below cap=15 for noise inputs
    thr = 2.5 if mode == "graded" else 1.5
    common = dict(instrument=NC, dm_grid=dm_grid, cluster_size=4, branching_factor=8,
                  encode_mode="delta", encoder_threshold=thr)
    if mode == "binary":
        return MultiRateOrchestrator(**common, leaf_threshold=1, internal_threshold=3)
    if mode == "graded":
        return MultiRateOrchestrator(**common, graded_cap=15)
    return MultiRateOrchestrator(**common)

# Empirical fire rate from fire_rate_table.py at θ=1.5σ
# Theory: p = 1 - Φ(1.5) ≈ 0.0668
from scipy.stats import norm as _norm
FIRE_RATE = 1.0 - _norm.cdf(1.5)

# For binary-mode tree root: fire rate is much lower due to cascade suppression
# Use the cascade model: p_root ≈ P(Bin(8, p_level) ≥ K_I)^4
from scipy.stats import binom as _binom
def _cascade(p0, K_I, C=4, B=8, n_levels=4):
    p = p0
    for ell in range(n_levels):
        fanin = C if ell == 0 else B
        p = 1.0 - _binom.cdf(K_I - 1, fanin, p)
    return p

FIRE_RATE_BINARY_LEAF = FIRE_RATE          # encoder/leaf output
FIRE_RATE_BINARY_ROOT = _cascade(FIRE_RATE, K_I=3)

# Graded mode uses θ=2.5σ to avoid root saturation (E[root]<cap requires θ≥2.25σ).
FIRE_RATE_GRADED = 1.0 - _norm.cdf(2.5)   # p ≈ 0.0062 at θ=2.5σ

model = PowerModel.spinnaker2()
gpu = GpuReference.heimdall_rtx6000ada_130s()

# ─────────────────────────────────────────────────────────────────────────────
# Compute power per mode
# ─────────────────────────────────────────────────────────────────────────────

def compute_power_breakdown(mode: str) -> dict:
    orch = build(mode)
    s = orch.resource_summary()

    N_enc  = s["total_encoder_neurons"]
    N_snd  = s["total_snd_neurons"]
    N_tot  = N_enc + N_snd
    n_bands = len(orch.bands)

    hist_bits = s["history_output_bits"]
    total_hist_b = s["total_history_buffer_bytes"]
    fits_sram = total_hist_b <= model.on_chip_sram_bytes
    hist_pj = model.history_sram_pj_per_word if fits_sram else model.history_dram_pj_per_word
    mem_label = "SRAM" if fits_sram else "DRAM"

    # Fire rate: use encoder fire rate for encoder neurons;
    # for tree neurons, approximate by leaf fire rate (conservative).
    if mode == "binary":
        r_enc = FIRE_RATE_BINARY_LEAF
        r_snd = FIRE_RATE_BINARY_LEAF   # conservative (tree rate is lower at root)
    elif mode == "graded":
        r_enc = FIRE_RATE_GRADED
        r_snd = FIRE_RATE_GRADED        # graded: almost every node outputs nonzero
    else:
        r_enc = FIRE_RATE
        r_snd = FIRE_RATE

    # Compute per-band contributions
    P_dyn_mw  = 0.0
    P_stat_mw = 0.0
    P_hist_mw = 0.0

    for band in orch.bands:
        S = band.scrunch_factor
        f_S = 1000.0 / (NC.dt_ms * S)   # Hz (scrunched timestep rate)
        dt_s = NC.dt_ms * S / 1000.0

        n_enc = band.encoder_neuron_count()
        band_plan_report = band.snd_plan.report_plan()
        n_snd_band = band_plan_report["total_neurons"]

        # Dynamic power
        P_dyn_mw  += (n_enc * r_enc + n_snd_band * r_snd) * f_S * model.energy_spike_pj * 1e-9

        # Static power (leak + SRAM state access)
        static_pj = model.leakage_pj_per_neuron_per_ts + model.state_sram_pj_per_neuron_per_ts
        P_stat_mw += (n_enc + n_snd_band) * f_S * static_pj * 1e-9

        # History buffer power
        _, _, band_hist_b = history_buffer_bytes(band.snd_plan, NC.n_chan,
                                                  output_bits=hist_bits, input_bits=1)
        words = band_hist_b // 2   # 16-bit words
        P_hist_mw += words * f_S * hist_pj * 1e-9

    P_total_mw = P_dyn_mw + P_stat_mw + P_hist_mw

    return dict(
        mode=mode,
        N_enc=N_enc,
        N_snd=N_snd,
        N_tot=N_tot,
        n_bands=n_bands,
        fire_rate_enc=r_enc,
        fire_rate_snd=r_snd,
        total_hist_mb=total_hist_b / (1 << 20),
        hist_fits_sram=fits_sram,
        mem_label=mem_label,
        P_dyn_mw=P_dyn_mw,
        P_stat_mw=P_stat_mw,
        P_hist_mw=P_hist_mw,
        P_total_mw=P_total_mw,
    )

# ─────────────────────────────────────────────────────────────────────────────
# Print report
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 72)
print("§4  NC pipeline power table  (SpiNNaker 2 operating point)")
print("=" * 72)
print(f"  Model: {model}")
print(f"  GPU reference: {gpu.label}")
print(f"    File {gpu.file_duration_s:.0f} s | Runtime {gpu.runtime_s:.2f} s | "
      f"Avg {gpu.avg_power_w:.1f} W | Duty-cycle real-time: {gpu.realtime_power_w:.2f} W")
print()

results = {}
for mode in ("float", "graded", "binary"):
    r = compute_power_breakdown(mode)
    results[mode] = r

    print(f"── Mode: {mode.upper()} ──")
    print(f"  Neurons: {r['N_enc']:,} encoder + {r['N_snd']:,} SND = {r['N_tot']:,} total")
    thr_label = "θ=2.5σ" if mode == "graded" else "θ=1.5σ"
    print(f"  Fire rate (encoder, {thr_label}): {r['fire_rate_enc']*100:.2f}%")
    print(f"  History buffer: {r['total_hist_mb']:.2f} MB  [{r['mem_label']} access, {model.history_sram_pj_per_word if r['hist_fits_sram'] else model.history_dram_pj_per_word:.2f} pJ/word]")
    print()
    print(f"  P_dyn  (dynamic):  {r['P_dyn_mw']:>8.3f} mW")
    print(f"  P_stat (static):   {r['P_stat_mw']:>8.3f} mW")
    print(f"  P_hist (mem):      {r['P_hist_mw']:>8.3f} mW")
    print(f"  ─────────────────────────")
    print(f"  P_total:           {r['P_total_mw']:>8.3f} mW  ({r['P_total_mw']/1000:.4f} W)")
    ratio = gpu.realtime_power_w / (r['P_total_mw'] / 1000.0)
    print(f"  GPU / neuromorphic: {ratio:.0f}×  (GPU duty-cycle power: {gpu.realtime_power_w:.2f} W)")
    print()

# ─────────────────────────────────────────────────────────────────────────────
# Paper placeholder summary
# ─────────────────────────────────────────────────────────────────────────────

rf = results["float"]
rg = results["graded"]
rb = results["binary"]

print("=" * 72)
print("PAPER PLACEHOLDER SUMMARY")
print("=" * 72)
gpu_rt = gpu.realtime_power_w
ratio_f = gpu_rt / (rf['P_total_mw'] / 1000.0)
ratio_g = gpu_rt / (rg['P_total_mw'] / 1000.0)
ratio_b = gpu_rt / (rb['P_total_mw'] / 1000.0)
print(f"  [X]  mW total   (float)  = {rf['P_total_mw']:.1f} mW")
print(f"  [Y]  mW dynamic (float)  = {rf['P_dyn_mw']:.1f} mW")
print(f"  [Z]  mW memory  (float)  = {rf['P_hist_mw']:.1f} mW")
print(f"  [N]× vs GPU    (float)   = {ratio_f:.0f}×")
print(f"  [G]  mW total   (graded) = {rg['P_total_mw']:.1f} mW")
print(f"  [Ng]× vs GPU   (graded)  = {ratio_g:.0f}×")
print(f"  [X'] mW total   (binary) = {rb['P_total_mw']:.1f} mW")
print(f"  [N']× vs GPU    (binary) = {ratio_b:.0f}×")
print()
print(f"  GPU duty-cycle real-time power: {gpu_rt:.2f} W")
print(f"  (GPU: {gpu.avg_power_w:.1f} W avg × {gpu.runtime_s:.1f} s / {gpu.file_duration_s:.0f} s file)")

# ─────────────────────────────────────────────────────────────────────────────
# LaTeX table rows
# ─────────────────────────────────────────────────────────────────────────────

print()
print("─" * 72)
print("LaTeX table rows (tab:powerXX):")
print("─" * 72)
for mode, r in results.items():
    gpu_rt_w = gpu.realtime_power_w
    ratio = gpu_rt_w / (r['P_total_mw'] / 1000.0)
    mem_note = f"{r['total_hist_mb']:.1f} MB ({r['mem_label']})"
    print(f"  {mode.capitalize()} & "
          f"{r['P_dyn_mw']:.1f} & {r['P_stat_mw']:.1f} & {r['P_hist_mw']:.1f} & "
          f"{r['P_total_mw']:.1f} & {ratio:.0f} & {mem_note} \\\\")
