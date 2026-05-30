#!/usr/bin/env python3
"""§1.1 / §1.2 / §1.3 — Resource counts for the NC pipeline.

Outputs the values needed to fill the following paper placeholders:
  tab:resourcesXX   — per-mode resource table
  abstract [A]      — total SND neurons
  abstract [B]      — total synapses
  abstract [C MB]   — total on-chip memory
  Results [N]       — number of scrunch bands
  Discussion [X MB] — float history buffer without scrunching
  Methods [D]       — DM threshold for hardware-rate limitation

Usage:
  python scripts/paper/compute_resources.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
from neurofrb import (
    Instrument,
    heimdall_dm_grid,
    MultiRateOrchestrator,
    intra_channel_smearing_ms,
    K_DM,
)
from neurofrb.multirate import auto_scrunch_bands, history_buffer_bytes
from neurofrb.snd import SNDPlan, make_cluster_partition

# ─────────────────────────────────────────────────────────────────────────────
# Instrument
# ─────────────────────────────────────────────────────────────────────────────

NC = Instrument(n_chan=1024, dt_ms=0.138)
DM_MIN, DM_MAX = 10.0, 3000.0
dm_grid = heimdall_dm_grid(DM_MAX, NC, min_dm=DM_MIN)

SPINNAKER2_SRAM_BYTES = 19 * 1024 * 1024  # 19 MB


def _fmt_mem(b: float) -> str:
    if b >= 1 << 30:
        return f"{b / (1 << 30):.2f} GB"
    if b >= 1 << 20:
        return f"{b / (1 << 20):.2f} MB"
    if b >= 1 << 10:
        return f"{b / (1 << 10):.2f} KB"
    return f"{b:.0f} B"


def _chips(total_mem_b: float, n_neurons: int, n_syn: int) -> float:
    return max(n_neurons / 152_000, n_syn / 152_000_000, total_mem_b / SPINNAKER2_SRAM_BYTES)


def build_orchestrator(mode: str) -> MultiRateOrchestrator:
    """Build a MultiRateOrchestrator for the NC at the given mode."""
    common = dict(
        instrument=NC,
        dm_grid=dm_grid,
        cluster_size=4,
        branching_factor=8,
        encode_mode="delta",
    )
    if mode == "binary":
        return MultiRateOrchestrator(**common, leaf_threshold=2, internal_threshold=3)
    if mode == "graded":
        return MultiRateOrchestrator(**common, graded_cap=15)
    # float
    return MultiRateOrchestrator(**common)


# ─────────────────────────────────────────────────────────────────────────────
# §1.1 — Resource summary for all three modes
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 72)
print("§1.1  NC pipeline resource summary  (binary / graded / float mode)")
print("=" * 72)
print(f"Instrument: {NC}")
print(f"DM range:   {DM_MIN:.0f} – {DM_MAX:.0f} pc/cm³   ({len(dm_grid)} Heimdall trials)")

results = {}
for mode in ("binary", "graded", "float"):
    print(f"\n── Mode {mode.upper()} ──")
    orch = build_orchestrator(mode)
    s = orch.resource_summary(verbose=False)
    results[mode] = s

    bands = s["bands"]
    band_desc = "  ".join(
        f"S={b['scrunch_factor']}:[{b['dm_min']:.0f},{b['dm_max']:.0f}]"
        for b in bands
    )
    print(f"  Bands ({s['n_bands']}):  {band_desc}")
    print(f"  Neuron state:    {s['snd_neuron_state_bytes']} B/neuron")
    synbytes = s['snd_synapse_bytes_per_synapse']
    print(f"  Synapse bytes:   {synbytes} B/synapse (per band)")
    print(f"  History bits:    {s['history_output_bits']} bits/entry")
    print()
    print(f"  Encoder neurons:           {s['total_encoder_neurons']:>10,d}")
    print(f"  SND neurons:               {s['total_snd_neurons']:>10,d}")
    print(f"  Leaf synapses:             {s['total_leaf_synapses']:>10,d}")
    print(f"  Internal synapses:         {s['total_internal_synapses']:>10,d}")
    print(f"  Total synapses:            {s['total_snd_synapses']:>10,d}")
    print()
    print(f"  History buffer:            {_fmt_mem(s['total_history_buffer_bytes'])}")
    print(f"  SND neuron+synapse mem:    {_fmt_mem(s['total_snd_neuron_synapse_memory_bytes'])}")
    print(f"  Encoder memory:            {_fmt_mem(s['total_encoder_memory_bytes'])}")
    print(f"  Total on-chip memory:      {_fmt_mem(s['total_memory_bytes'])}")
    chips = _chips(
        s["total_memory_bytes"],
        s["total_encoder_neurons"] + s["total_snd_neurons"],
        s["total_snd_synapses"],
    )
    fits = s["total_memory_bytes"] <= SPINNAKER2_SRAM_BYTES
    print(f"  SpiNNaker 2 chip count:    {chips:.2f}  {'(fits in 1 chip)' if fits else '(> 19 MB; needs >1 chip)'}")

# ─────────────────────────────────────────────────────────────────────────────
# §1.2 — Float history buffer without scrunching (single-rate, S=1 everywhere)
# ─────────────────────────────────────────────────────────────────────────────

print()
print("=" * 72)
print("§1.2  Float history buffer — single-rate (no scrunching, S=1)")
print("=" * 72)

# Single-rate plan: one SND tree covering the full DM range at S=1
plan_full = SNDPlan(
    dm_grid=dm_grid,
    instrument=NC,
    cluster_partition=make_cluster_partition(NC.n_chan, cluster_size=4),
    branching_factor=8,
)
hist_neuron_b, hist_spike_b, hist_total_b = history_buffer_bytes(
    plan_full, NC.n_chan, output_bits=32, input_bits=1
)
no_scrunch_total_mb = hist_total_b / (1 << 20)
print(f"  History buffer (float, S=1, full DM range): {_fmt_mem(hist_total_b)}")
print(f"  SpiNNaker 2 SRAM limit:                     19.00 MB")
fits_noscrunch = hist_total_b <= SPINNAKER2_SRAM_BYTES
print(f"  Fits in SpiNNaker 2 SRAM: {fits_noscrunch}")
print(f"  → Paper placeholder [X MB] = {no_scrunch_total_mb:.0f} MB")

# ─────────────────────────────────────────────────────────────────────────────
# §1.3 — DM threshold D for hardware-rate limitation
# ─────────────────────────────────────────────────────────────────────────────

print()
print("=" * 72)
print("§1.3  DM threshold D for intra-channel smearing = 8 × Δt")
print("=" * 72)

# Find DM where smearing = S_hw × Δt = 8 × 0.138 ms = 1.104 ms
# smearing(DM) = K_DM × DM × delta_f / f_centre^3
# → DM = target_ms × f_centre^3 / (K_DM × delta_f)
S_hw = 8
target_ms = S_hw * NC.dt_ms
D = target_ms * NC.f_centre_mhz**3 / (K_DM * NC.delta_f)

print(f"  S_hw = {S_hw},  target smearing = {S_hw} × {NC.dt_ms} ms = {target_ms:.3f} ms")
print(f"  D = {D:.0f} pc/cm³")
print(f"  Verification: smearing at D = {intra_channel_smearing_ms(D, NC):.4f} ms")
print(f"  → Paper placeholder [D] = {D:.0f} pc/cm³")

# ─────────────────────────────────────────────────────────────────────────────
# Summary for paper insertion
# ─────────────────────────────────────────────────────────────────────────────

print()
print("=" * 72)
print("PAPER PLACEHOLDER SUMMARY")
print("=" * 72)
s_bin = results["binary"]
s_flt = results["float"]
n_bands = s_bin["n_bands"]
print(f"  [N] bands         = {n_bands}")
print(f"  [A] SND neurons   = {s_flt['total_snd_neurons']:,}  (float mode; binary: {s_bin['total_snd_neurons']:,})")
print(f"  [B] synapses      = {s_flt['total_snd_synapses']:,}  (float mode; binary: {s_bin['total_snd_synapses']:,})")
print(f"  [C MB] memory     = {s_flt['total_memory_bytes'] / (1<<20):.0f} MB  (float mode)")
print(f"                    = {s_bin['total_memory_bytes'] / (1<<20):.0f} MB  (binary mode — fits in 19 MB SRAM)")
print(f"  [X MB] no-scrunch = {no_scrunch_total_mb:.0f} MB  (float, single-rate)")
print(f"  [D] pc/cm³        = {D:.0f}")
