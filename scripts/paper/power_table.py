#!/usr/bin/env python3
"""§4 — Power table (tab:powerXX).

Estimates on-chip neuromorphic power consumption for the NC pipeline in
binary, graded, and float modes, using the power model from Methods:

    P_dyn  = N × r × f_S × E_spike          (dynamic, fire-rate-dependent)
             NOTE: lower bound — fan-out correction ×B/2 ≈ ×4 for internal
             SND nodes (each spike is multicast to B/2 parent fan-in slots).
    P_stat = N × f_S × (E_leak + E_SRAM)    (static, per neuron/timestep)
    P_hist = A × f_S × E_mem                (history ring-buffer access)

    where A = total ring-buffer accesses per timestep
            = (SND reads: snd_internal_synapses + snd_leaf_synapses)
            + (writes: snd_neurons + encoder_channels)
    Each synapse = 1 ring-buffer read; each neuron = 1 ring-buffer write.
    This is the AGGREGATE bandwidth across all neurons simultaneously.

Memory energy constants (SpiNNaker 2, hoppner2024spinnaker):
    E_spike = 10 pJ / synaptic event
    E_leak  = 0.2 pJ / neuron / timestep
    E_SRAM  = 0.5 pJ / neuron / timestep
    E_mem   = 0.25 pJ / 16-bit word (on-chip SRAM, if buffer ≤ 19 MB)
            = 25 pJ / 16-bit word (off-chip LPDDR4 DRAM, if buffer > 19 MB)
            (literature range: SRAM 0.5–2 pJ; DRAM sequential 1–5 pJ,
             random access 10–30 pJ; 25 pJ is conservative / random-access)

    SpiNNaker 2 LPDDR4 peak bandwidth: 25.6 GB/s
    (4 × 16-bit channels @ 3200 MT/s, Hoppner et al. 2021)
    If required aggregate bandwidth > 25.6 GB/s, the chip CANNOT sustain
    the algorithm at 1× real-time and the power numbers are invalid.

    On-chip SRAM capacity = 19 MB  (SpiNNaker 2: 152 × 128 KB)

GPU baseline (measured RTX 6000 Ada running Heimdall, 130 s file):
    Processing time:  30.45 s  (speedup 4.27×)
    Average GPU draw: 80.84 W
    Duty-cycle-adjusted real-time power: 18.94 W

Fills: tab:powerXX · abstract [N×] · Results [X] mW, [Y] mW, [Z] mW, [N]×

Usage:
  # Theoretical fire rates (no sweep data):
  python scripts/paper/power_table.py

  # Empirical fire rates from sweep CSV (updates binary dynamic power):
  python scripts/paper/power_table.py --sweep-csv param_test.csv \\
      --binary-enc-thr 1.0 --binary-leaf 2 --binary-int 3
"""

import argparse, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
from scipy.stats import norm as _norm, binom as _binom

from neurofrb import Instrument, MultiRateOrchestrator, PowerModel, GpuReference
from neurofrb.instrument import heimdall_dm_grid
from neurofrb.multirate import history_buffer_bytes

# ---------------------------------------------------------------------------
# Physical constraint: SpiNNaker 2 LPDDR4 peak bandwidth
# ---------------------------------------------------------------------------
SPINNAKER2_LPDDR4_BW_GBS = 25.6  # GB/s  (4 × 16-bit @ 3200 MT/s)

# ---------------------------------------------------------------------------
# Instrument
# ---------------------------------------------------------------------------

NC = Instrument(n_chan=1024, bw_mhz=16, f_centre_mhz=408, dt_ms=0.13824)
DM_MIN, DM_MAX = 10.0, 3000.0
dm_grid = heimdall_dm_grid(min_dm=DM_MIN, max_dm=DM_MAX, instrument=NC)

# ---------------------------------------------------------------------------
# Operating-point configuration
# ---------------------------------------------------------------------------
# BINARY: update leaf/int after the parameter sweep identifies the best config.
# Current best candidate from single-beam analysis: enc=1.0σ, leaf=2, int=3.
BINARY_ENC_THR  = 1.0   # σ  — update from sweep CSV
BINARY_LEAF_THR = 2     # K_L  — update from sweep CSV
BINARY_INT_THR  = 3     # K_I  — update from sweep CSV

# GRADED: cap=255 (full unsigned 8-bit) as used throughout the paper.
GRADED_ENC_THR  = 2.5   # σ  — keeps root mean well below cap=255
GRADED_CAP      = 255

# FLOAT: no thresholding.
FLOAT_ENC_THR   = 1.5   # σ

# ---------------------------------------------------------------------------
# Fire-rate model
# ---------------------------------------------------------------------------

def _cascade_fire_rate(p_encoder: float, K_L: int, K_I: int,
                       C: int = 4, B: int = 8, n_levels: int = 4) -> tuple[float, float]:
    """Cascade fire rate through the SND tree.

    Level 0 (leaf clusters) uses K_L threshold on C inputs.
    Levels 1+ (internal nodes) use K_I threshold on B inputs.
    NC has n_levels=4 (1 leaf + 3 internal, root fan-in = B_root = 4).

    Returns (p_leaf, p_root).
    """
    p = p_encoder
    p_leaf = 1.0 - _binom.cdf(K_L - 1, C, p)   # after leaf threshold
    p = p_leaf
    for ell in range(1, n_levels):
        fanin = B if ell < n_levels - 1 else 4   # root fan-in = 4 for NC (1024/4/8/8=4)
        p = 1.0 - _binom.cdf(K_I - 1, fanin, p)
    return p_leaf, p


def _theoretical_rates(mode: str, enc_thr: float, leaf_thr: int,
                       int_thr: int) -> dict[str, float]:
    """Theoretical fire rates at each pipeline stage."""
    p_enc = 1.0 - _norm.cdf(enc_thr)
    if mode == "binary":
        p_leaf, p_root = _cascade_fire_rate(p_enc, leaf_thr, int_thr)
        return {"encoder": p_enc, "leaf": p_leaf, "internal": p_root, "root": p_root}
    return {"encoder": p_enc, "leaf": p_enc, "internal": p_enc, "root": p_enc}


def _empirical_rates_from_sweep(csv_path: str, enc_thr: float, leaf_thr: int,
                                int_thr: int) -> dict[str, float] | None:
    """Read empirical fire rates for a specific outer config from the sweep CSV."""
    try:
        import pandas as pd
        df = pd.read_csv(csv_path, on_bad_lines="skip")
        mask = (
            (df["encoder_threshold"].round(3) == round(enc_thr, 3)) &
            (df["leaf_threshold"]   == leaf_thr) &
            (df["internal_threshold"] == int_thr) &
            (df["graded_cap"].astype(str) == "0")
        )
        rows = df[mask]
        if rows.empty:
            return None
        row = rows.iloc[0]
        return {
            "encoder":  float(row["encoder_fire_rate"]),
            "leaf":     float(row["snd_l0_fire_rate_mean"]),
            "internal": float(row["snd_l0_fire_rate_mean"]),
            "root":     float(row["snd_root_fire_rate"]),
        }
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Power computation
# ---------------------------------------------------------------------------

model = PowerModel.spinnaker2()
gpu   = GpuReference.heimdall_rtx6000ada_130s()


def build_orchestrator(mode: str) -> MultiRateOrchestrator:
    common = dict(instrument=NC, dm_grid=dm_grid, cluster_size=4, branching_factor=8,
                  encode_mode="delta")
    if mode == "binary":
        return MultiRateOrchestrator(
            **common, encoder_threshold=BINARY_ENC_THR,
            leaf_threshold=BINARY_LEAF_THR, internal_threshold=BINARY_INT_THR,
        )
    if mode == "graded":
        return MultiRateOrchestrator(
            **common, encoder_threshold=GRADED_ENC_THR, graded_cap=GRADED_CAP,
        )
    return MultiRateOrchestrator(**common, encoder_threshold=FLOAT_ENC_THR)


def compute_power(mode: str, rates: dict[str, float]) -> dict:
    """
    Compute power for a given mode.

    Memory access model
    -------------------
    The ring-buffer power is proportional to the AGGREGATE number of
    read + write accesses per timestep across all neurons, NOT the total
    buffer size.  Each synapse = 1 ring-buffer read; each neuron = 1 write.

    Bandwidth check
    ---------------
    The aggregate access rate sets a hard bandwidth requirement.  If this
    exceeds the LPDDR4 bus bandwidth, the chip cannot sustain real-time
    processing, and the power figures are physically infeasible.
    """
    orch = build_orchestrator(mode)
    s    = orch.resource_summary()

    hist_bits    = s["history_output_bits"]
    total_hist_b = s["total_history_buffer_bytes"]
    fits_sram    = total_hist_b <= model.on_chip_sram_bytes
    hist_pj      = model.history_sram_pj_per_word if fits_sram else model.history_dram_pj_per_word
    mem_label    = "SRAM" if fits_sram else "DRAM"

    # Physical bytes per ring-buffer value (minimum 1 byte for sub-byte types)
    access_bytes = max(1, hist_bits // 8)

    P_dyn_mw = P_stat_mw = P_hist_mw = 0.0
    required_bw_bytes_per_s = 0.0  # aggregate ring-buffer bandwidth

    band_reports = s["bands"]
    for band, brep in zip(orch.bands, band_reports):
        S   = band.scrunch_factor
        f_S = 1000.0 / (NC.dt_ms * S)
        static_pj = model.leakage_pj_per_neuron_per_ts + model.state_sram_pj_per_neuron_per_ts

        n_enc  = brep["encoder_neurons"]      # = NC.n_chan (one encoder per channel)
        n_snd  = brep["snd_neurons"]
        n_syn  = brep["snd_synapses"]         # leaf + internal (one ring-buffer read each)

        # Dynamic: encoder uses encoder rate; SND uses leaf rate (conservative).
        P_dyn_mw  += (n_enc * rates["encoder"] + n_snd * rates["leaf"]) * f_S * model.energy_spike_pj * 1e-9
        P_stat_mw += (n_enc + n_snd) * f_S * static_pj * 1e-9

        # ── Ring-buffer memory (corrected access-count model) ──────────────────
        # Reads per timestep  = n_syn  (one per synapse: reads a historical value)
        # Writes per timestep = n_snd + n_enc  (each neuron writes its current output)
        # Total accesses per timestep in units of hist_pj (pJ/16-bit word):
        #   = (n_syn + n_snd + n_enc) × (access_bytes / 2)
        # The access_bytes/2 factor converts from the physical byte width of one
        # value to the number of 16-bit words (the pricing unit in PowerModel).
        accesses_per_ts = n_syn + n_snd + n_enc
        words_per_ts    = accesses_per_ts * access_bytes / 2.0   # 16-bit word equivalents
        P_hist_mw      += words_per_ts * f_S * hist_pj * 1e-9

        # Aggregate bandwidth in bytes/s (hard physical constraint)
        required_bw_bytes_per_s += accesses_per_ts * access_bytes * f_S

    required_bw_gbs   = required_bw_bytes_per_s / 1e9
    available_bw_gbs  = SPINNAKER2_LPDDR4_BW_GBS if not fits_sram else float("inf")
    realtime_fraction = min(1.0, available_bw_gbs / required_bw_gbs) if required_bw_gbs > 0 else 1.0

    # Note on old model for comparison
    P_hist_old_mw = sum(
        (history_buffer_bytes(band.snd_plan, NC.n_chan, output_bits=hist_bits, input_bits=1)[2] // 2)
        * (1000.0 / (NC.dt_ms * band.scrunch_factor))
        * hist_pj * 1e-9
        for band in orch.bands
    )

    return dict(
        mode=mode,
        N_enc=s["total_encoder_neurons"],
        N_snd=s["total_snd_neurons"],
        fire_rate_enc=rates["encoder"],
        fire_rate_leaf=rates["leaf"],
        fire_rate_root=rates["root"],
        total_hist_mb=total_hist_b / (1 << 20),
        hist_bits=hist_bits,
        hist_fits_sram=fits_sram,
        mem_label=mem_label,
        hist_pj=hist_pj,
        P_dyn_mw=P_dyn_mw,
        P_stat_mw=P_stat_mw,
        P_hist_mw=P_hist_mw,
        P_hist_old_mw=P_hist_old_mw,
        P_total_mw=P_dyn_mw + P_stat_mw + P_hist_mw,
        required_bw_gbs=required_bw_gbs,
        available_bw_gbs=available_bw_gbs,
        realtime_fraction=realtime_fraction,
        bw_feasible=(realtime_fraction >= 1.0),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep-csv", default=None,
                        help="Sweep CSV to read empirical binary fire rates from.")
    parser.add_argument("--binary-enc-thr", type=float, default=BINARY_ENC_THR)
    parser.add_argument("--binary-leaf",    type=int,   default=BINARY_LEAF_THR)
    parser.add_argument("--binary-int",     type=int,   default=BINARY_INT_THR)
    args = parser.parse_args()

    bin_enc_thr  = args.binary_enc_thr
    bin_leaf_thr = args.binary_leaf
    bin_int_thr  = args.binary_int

    # Fire rates
    rate_sources = {}
    for mode, enc_thr, leaf_thr, int_thr in [
        ("binary", bin_enc_thr, bin_leaf_thr, bin_int_thr),
        ("graded", GRADED_ENC_THR, 0, 0),
        ("float",  FLOAT_ENC_THR,  0, 0),
    ]:
        empirical = None
        if args.sweep_csv and mode == "binary":
            empirical = _empirical_rates_from_sweep(
                args.sweep_csv, enc_thr, leaf_thr, int_thr
            )
        if empirical is not None:
            rate_sources[mode] = ("empirical (sweep CSV)", empirical)
        else:
            theo = _theoretical_rates(mode, enc_thr, leaf_thr, int_thr)
            rate_sources[mode] = ("theoretical (cascade)", theo)

    # ── Header ───────────────────────────────────────────────────────────────
    print("=" * 78)
    print("§4  NC pipeline power table  (SpiNNaker 2 operating point)")
    print("=" * 78)
    print(f"  Model: {model}")
    print(f"  GPU reference: {gpu.label}")
    print(f"    File {gpu.file_duration_s:.0f} s | Runtime {gpu.runtime_s:.2f} s | "
          f"Avg {gpu.avg_power_w:.1f} W | Duty-cycle real-time: {gpu.realtime_power_w:.2f} W")
    print()
    print("  Memory model notes:")
    print("    · Access count = ring-buffer reads (= n_synapses) + writes (= n_neurons)")
    print("      Each neuron contributes exactly one read and one write per timestep.")
    print(f"    · SRAM: 0.25 pJ/word (lit. range 0.5–2 pJ/word at 22 nm FD-SOI)")
    print(f"    · DRAM: 25 pJ/word (lit. range: sequential 1–5 pJ, random 10–30 pJ;")
    print(f"      25 pJ = conservative/random-access assumption for LPDDR4)")
    print(f"    · LPDDR4 bandwidth limit: {SPINNAKER2_LPDDR4_BW_GBS:.1f} GB/s "
          f"(4×16-bit @ 3200 MT/s, Höppner et al. 2022 [arXiv:2103.08392])")
    print(f"    · If required BW > {SPINNAKER2_LPDDR4_BW_GBS:.1f} GB/s, chip cannot run "
          f"at 1× real-time → power is infeasible, not just expensive.")
    print()
    print("  NOTE: P_dyn is a lower bound. Fan-out correction ×B/2 ≈ ×4 applies")
    print("        to SND internal-node spike routing (B=8 branching factor).")
    print()

    results = {}
    for mode in ("float", "graded", "binary"):
        src, rates = rate_sources[mode]
        r = compute_power(mode, rates)
        results[mode] = r

        op = (f"enc={bin_enc_thr}σ K_L={bin_leaf_thr} K_I={bin_int_thr}" if mode == "binary"
              else f"enc={GRADED_ENC_THR}σ cap={GRADED_CAP}" if mode == "graded"
              else f"enc={FLOAT_ENC_THR}σ")
        print(f"── Mode: {mode.upper()} ({op}) ──")
        print(f"  Neurons: {r['N_enc']:,} encoder + {r['N_snd']:,} SND = {r['N_enc']+r['N_snd']:,} total")
        print(f"  Fire rates ({src}):")
        print(f"    encoder={rates['encoder']*100:.2f}%  leaf={rates['leaf']*100:.3f}%  root={rates['root']*100:.3f}%")
        print(f"  History buffer: {r['total_hist_mb']:.2f} MB  "
              f"({r['hist_bits']}-bit/value)  [{r['mem_label']} @ {r['hist_pj']:.2f} pJ/word]")

        bw_str = f"{r['required_bw_gbs']:.1f} GB/s"
        if r['hist_fits_sram']:
            bw_note = f"on-chip SRAM — bandwidth not a constraint"
        elif r['bw_feasible']:
            bw_note = f"< {SPINNAKER2_LPDDR4_BW_GBS:.1f} GB/s limit — feasible"
        else:
            bw_note = (f"⚠ EXCEEDS {SPINNAKER2_LPDDR4_BW_GBS:.1f} GB/s LPDDR4 limit  "
                       f"→ max real-time fraction = {r['realtime_fraction']*100:.1f}%  "
                       f"[POWER FIGURE INVALID AT 1× REAL-TIME]")
        print(f"  Aggregate ring-buffer BW: {bw_str}  {bw_note}")

        print()
        print(f"  P_dyn  (dynamic, lower bound):           {r['P_dyn_mw']:>8.3f} mW")
        print(f"  P_stat (static leakage + SRAM state):    {r['P_stat_mw']:>8.3f} mW")
        print(f"  P_hist (ring-buffer, corrected access):  {r['P_hist_mw']:>8.3f} mW")
        print(f"    [old model — total_buf_words×rate]:   ({r['P_hist_old_mw']:>8.3f} mW)")
        print(f"  ─────────────────────────────────────────────────────")
        print(f"  P_total:                                 {r['P_total_mw']:>8.3f} mW  ({r['P_total_mw']/1000:.5f} W)")
        ratio = gpu.realtime_power_w / (r['P_total_mw'] / 1000.0)
        if not r['bw_feasible'] and not r['hist_fits_sram']:
            print(f"  GPU / neuromorphic: {ratio:.0f}×  ⚠ (INVALID — BW constraint violated)")
        else:
            print(f"  GPU / neuromorphic: {ratio:.0f}×")
        print()

    # ── Paper placeholder summary ──────────────────────────────────────────
    rf, rg, rb = results["float"], results["graded"], results["binary"]
    gpu_rt = gpu.realtime_power_w
    print("=" * 78)
    print("PAPER PLACEHOLDER VALUES")
    print("=" * 78)
    for label, r in [("float", rf), ("graded", rg), ("binary", rb)]:
        ratio = gpu_rt / (r["P_total_mw"] / 1000.0)
        bw_warn = "  ⚠ BW-infeasible" if not r["bw_feasible"] and not r["hist_fits_sram"] else ""
        print(f"  [{label}]  total={r['P_total_mw']:.1f} mW  dyn={r['P_dyn_mw']:.3f} mW  "
              f"mem={r['P_hist_mw']:.1f} mW  ratio={ratio:.0f}×{bw_warn}")
    print()
    print(f"  [N×] abstract power savings (binary vs GPU): {gpu_rt / (rb['P_total_mw']/1000):.0f}×")
    print(f"  GPU duty-cycle real-time power: {gpu_rt:.2f} W")
    print()
    print("  Bandwidth feasibility summary:")
    for label, r in [("binary", rb), ("graded", rg), ("float", rf)]:
        status = ("on-chip SRAM" if r["hist_fits_sram"]
                  else f"DRAM {r['required_bw_gbs']:.1f}/{SPINNAKER2_LPDDR4_BW_GBS:.1f} GB/s "
                       + ("✓" if r["bw_feasible"] else f"⚠ {r['realtime_fraction']*100:.0f}% real-time max"))
        print(f"    {label:8s}: {r['total_hist_mb']:.1f} MB  [{status}]")

    # ── LaTeX table rows ───────────────────────────────────────────────────
    print()
    print("─" * 78)
    print("LaTeX table rows (tab:powerXX):")
    print("─" * 78)
    for mode, r in results.items():
        ratio = gpu_rt / (r["P_total_mw"] / 1000.0)
        bw_flag = r"$\dagger$" if not r["bw_feasible"] and not r["hist_fits_sram"] else ""
        print(f"  {mode.capitalize():8s} & {r['P_dyn_mw']:.3f} & {r['P_stat_mw']:.3f} & "
              f"{r['P_hist_mw']:.1f} & {r['P_total_mw']:.1f}{bw_flag} & {ratio:.0f} \\\\")
    print()
    print("  GPU reference row:")
    print(f"  GPU (Heimdall) & --- & --- & --- & {gpu_rt*1000:.0f} & 1 \\\\")
    print()
    print("  $\\dagger$ Aggregate ring-buffer bandwidth exceeds SpiNNaker 2 LPDDR4")
    print(f"  capacity ({SPINNAKER2_LPDDR4_BW_GBS:.1f} GB/s). Power figure is not achievable")
    print("  at 1× real-time on this platform.")


if __name__ == "__main__":
    main()
