"""Parameter sweep over encoding/threshold combinations for a filterbank file.

Tree modes (outer loop):
  A. Binary  (leaf_threshold > 0, internal_threshold > 0): 1-bit outputs
  B. Graded  (graded_cap=128, thresholds=0): 7-bit integer-count outputs
  C. Float   (all zero): full float32 outputs (sensitivity ceiling)

Outer loop: (encoder_threshold, leaf_threshold, internal_threshold, graded_cap)
  → encode spikes and run SND once per combo per chunk; cache the output plane.

Inner loop: (detection_threshold, binary_noise_floor)
  → re-run only matched filter + CCL on cached planes; much cheaper than SND.
  For graded and float modes binary_noise_floor is always 0.0 (not swept).

Output:
  <output_prefix>.csv  — one row per (outer × inner) parameter combo
  <output_prefix>.json — per-injection details + full stats for each combo

Usage:
    python scripts/filterbank/parameter_sweep.py \\
        --input-fil /path/to/file.fil \\
        --injection-json /path/to/injections.json \\
        --output-prefix results/sweep/nc_sweep \\
        --num-workers 4

Hardware parameters (cluster-size, branching-factor, etc.) mirror the notebook
defaults. The SND tree is built once per worker; only encoding/threshold
parameters change per outer combo.

Parallelisation note: --num-workers N forks N worker processes, each building
its own orchestrator (~30 s) once and then processing a subset of outer combos.
File reads are per-worker (read-only), so N workers can saturate an SSD.
"""

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict

import numpy as np

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REPO_DIR = os.path.dirname(_SCRIPTS_DIR)
sys.path.insert(0, _REPO_DIR)
sys.path.insert(0, os.path.join(_SCRIPTS_DIR, "comparisons"))

from neurofrb import (
    Instrument,
    SigprocReader,
    MultiRateOrchestrator,
    PowerTracker,
    PowerModel,
)
from neurofrb.encoders import encode
from neurofrb.matched_filters import boxcar_matched_filter_dm_scaled_fast
from neurofrb.streaming import _detect_candidates_in_plane_ccl
from neurofrb.instrument import heimdall_dm_grid
from neurofrb.multirate import temporal_coincidence_veto, merge_multiband_candidates
from neurofrb.rfi import preprocess_filterbank

from _analysis_utils import (
    load_injections_json,
    load_injections_csv,
    match_candidates_to_injections,
)

from neurofrb.cython.snd import run_snd


# ---------------------------------------------------------------------------
# Hardcoded search grids
# ---------------------------------------------------------------------------

ENCODER_THRESHOLDS = [0.75, 1.0, 1.25, 1.5, 2.0]

# (leaf_threshold, internal_threshold) pairs for binary mode (mode A) — uniform across all bands.
LEAF_INT_PAIRS = [
    (1, 1),
    (1, 2),
    (1, 3),
    (2, 2),
    (2, 3),
    (2, 4),
    (3, 3),
    (3, 4),
]


# graded_cap for mode B (uniform across all bands).
# Must be > n_chan × encoder_fire_rate to avoid saturation at the root.
# NC: n_chan=1024. At enc=0.75, fire_rate≈0.20 → expected root≈205 → need cap>205.
# cap=255 (max unsigned 8-bit: 0–255) is safe for all encoder thresholds in the sweep.
# cap=128 saturates at enc≤1.0 (expected root 151–205); cap=256 requires 9 bits.
GRADED_CAP = 255

# Mixed-mode per-band configs: binary for low-S bands, graded for high-S bands.
# Format: (name, leaf_thr, int_thr, graded_cap_list)
# leaf_thr / int_thr are scalars applied uniformly to all binary bands.
# graded_cap_list has one entry per band: 0 = binary (or float), >0 = graded.
# NC: 5 bands (S=1,2,4,8,16).  Binary is efficient for S≤4; high-S bands use
# graded (cap=255) to tolerate the timing scatter that defeats binary coincidence.
MIXED_MODE_CONFIGS = [
    # (name,         leaf, int, [gcap per band S=1..16])
    # binary S=1,2,4  +  graded S=8,16
    ("bin3_grad255",  3, 2, [0, 0, 0, 255, 255]),
    ("bin2_grad255",  2, 2, [0, 0, 0, 255, 255]),
    # binary S=1,2  +  graded S=4,8,16
    ("bin2_s12_grad", 2, 2, [0, 0, 255, 255, 255]),
    # binary S=1,2,4,8  +  graded S=16 only
    ("bin2_grad_s16", 2, 2, [0, 0, 0, 0, 255]),
]

DETECTION_THRESHOLDS = [6.0, 7.0, 8.0, 9.0, 10.0]

# Only swept in binary mode (modes B and C use noise_floor=0.0).
# Fine granularity between 0.10 and 0.15 to locate the sensitivity/FP tradeoff cliff.
BINARY_NOISE_FLOORS = [0.0, 0.10, 0.15, 0.20]

# Zero-DM subtraction thresholds (sigma units).  None = disabled.
# Applied during preprocessing before encoding; broadband RFI spikes above
# this threshold are subtracted channel-by-channel before spike encoding.
# Specifically targets correlated noise that causes false coincidences at all DMs.
ZERO_DM_THRESHOLDS: list = [None, 5.0]

# Per-channel spike occupancy threshold.  0.0 = disabled.
# Channels whose z-scored firing rate exceeds this fraction are zeroed before
# encoding.  Targets narrowband RFI sources that variance flagging misses.
# Outer dimension: affects preprocessing → SND planes differ per value.
SPIKE_OCCUPANCY_THRESHOLDS: list = [0.0, 0.20]

# Minimum boxcar width as a fraction of intra-channel smearing at each DM.
# Eliminates implausibly narrow detections at high DM (a width-1 hit at
# DM=2000 is unphysical; smearing alone spreads the pulse over ~14 samples).
# Inner dimension: only affects matched filter, SND planes are reused.
MIN_SMEARING_FACTORS: list = [0.0]

# Upper cap on boxcar width as a fraction of total band sweep at each DM.
# Suppresses wide-boxcar RFI artifacts (512–2048 sample integrations) that
# smearing_factor=0.1 would otherwise allow at high DMs.
# 0.0 = disabled (default). Only effective when < BOXCAR_SMEARING.
MAX_SMEARING_FACTORS: list = [0.0, 0.05]

# Minimum pulse width (native samples) below which a CCL candidate is dropped.
# Single-sample (width=1) candidates at DM<25 are broadband spikes unresolvable
# as real FRBs; width=2 eliminates this class entirely with negligible TP loss.
MIN_PULSE_WIDTH_SAMPLES: list[int] = [1, 2, 4]

# Fixed pipeline parameters (match notebook defaults)
CLUSTER_SIZE = 4
BRANCHING_FACTOR = 8
BOXCAR_WIDTHS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
BOXCAR_SMEARING = 0.1
DM_CLUSTER_RADIUS = 16
T_CLUSTER_RADIUS = 64
MINIMUM_MEMBERS = 10
MAX_SCRUNCH_FACTOR = 64
MIN_DM = 10.0
MAX_DM = 2500.0


# ---------------------------------------------------------------------------
# Worker globals — populated by _worker_init in each worker process
# ---------------------------------------------------------------------------

_g_orchestrator: "MultiRateOrchestrator | None" = None
_g_instr: "Instrument | None" = None
_g_worker_id: int = 0


def _worker_init(build_config: dict) -> None:
    """Build orchestrator once per process (called at pool creation or directly)."""
    global _g_orchestrator, _g_instr
    _g_instr = Instrument(**build_config["instr_kwargs"])
    dm_grid = np.array(build_config["dm_grid"])
    _g_orchestrator = MultiRateOrchestrator(
        instrument=_g_instr,
        dm_grid=dm_grid,
        scrunch_factors=None,
        max_scrunch_factor=build_config["max_scrunch_factor"],
        cluster_size=build_config["cluster_size"],
        branching_factor=build_config["branching_factor"],
        encoder_threshold=1.0,
        encode_mode="delta",
        leaf_threshold=0,
        internal_threshold=0,
        detection_threshold=8.0,
        boxcar_widths_base=tuple(build_config["boxcar_widths"]),
        boxcar_smearing_factor=build_config["boxcar_smearing"],
        dm_cluster_radius=build_config["dm_cluster_radius"],
        t_cluster_radius=build_config["t_cluster_radius"],
        minimum_members=build_config["minimum_members"],
        binary_noise_floor=0.0,
    )


def _worker_init_parallel(
    build_config: dict,
    counter: "mp.Value",
    lock: "mp.Lock",
    stagger_s: float,
) -> None:
    """Pool initializer: assigns a unique worker ID and staggers the start.

    Workers 1, 2, … sleep for id × stagger_s seconds before building the
    orchestrator so that file reads are spread out in time.
    """
    global _g_worker_id
    with lock:
        _g_worker_id = counter.value
        counter.value += 1
    if _g_worker_id > 0 and stagger_s > 0:
        time.sleep(_g_worker_id * stagger_s)
    _worker_init(build_config)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _derive_instrument(header) -> Instrument:
    return Instrument(
        n_chan=header.nchans,
        bw_mhz=header.bw_mhz,
        f_centre_mhz=header.f_centre_mhz,
        dt_ms=header.tsamp * 1000.0,
        t_total_ms=header.n_samples * header.tsamp * 1000.0,
    )


def _load_injections(path: str) -> list:
    if path.endswith(".csv"):
        return load_injections_csv(path)
    return load_injections_json(path)


def _is_binary_mode(leaf_thr: int, int_thr: int) -> bool:
    """True if any binary threshold is active."""
    return leaf_thr > 0 or int_thr > 0


def _inner_combos_for(leaf_thr: int, int_thr: int, graded_cap,
                      binary_inner: list, non_binary_inner: list) -> list:
    """Return the appropriate inner combos for this tree mode.

    Mixed-mode configs (binary + graded bands) use binary_inner so that the
    noise_floor sweep covers the binary bands.
    """
    if _is_binary_mode(leaf_thr, int_thr):
        return binary_inner
    return non_binary_inner


def _outer_key_for(enc_thr: float, leaf_thr: int, int_thr: int, graded_cap,
                   zero_dm_thr=None, max_occ: float = 0.0) -> str:
    """Build a stable string key for an outer combo."""
    if isinstance(graded_cap, list):
        g_str = "-".join(str(v) for v in graded_cap)
        base = f"enc{enc_thr}_leaf{leaf_thr}_int{int_thr}_gradedband{g_str}"
    else:
        base = f"enc{enc_thr}_leaf{leaf_thr}_int{int_thr}_graded{graded_cap}"
    if zero_dm_thr is not None:
        base = f"{base}_zdm{zero_dm_thr}"
    if max_occ > 0.0:
        base = f"{base}_occ{max_occ}"
    return base


# ---------------------------------------------------------------------------
# Per-chunk SND plane computation
# ---------------------------------------------------------------------------

def _compute_snd_planes(
    spec_raw: np.ndarray,
    orchestrator: MultiRateOrchestrator,
    encoder_threshold: float,
    leaf_threshold: int,
    internal_threshold: int,
    graded_cap,         # int or list[int]; >0 → graded for that band, takes priority
    chunk_idx: int,
    native_overlap: int,
    power_tracker: PowerTracker,
) -> list:
    """Encode + run SND on all bands; return list of (plane, band, valid_lo_s, n_t_s)."""
    n_bands = len(orchestrator.bands)
    gcap_list = graded_cap if isinstance(graded_cap, list) else [graded_cap] * n_bands

    results = []
    for band_idx, band in enumerate(orchestrator.bands):
        gcap = gcap_list[band_idx]
        # Graded bands: binary thresholds must be zero so run_snd uses graded mode.
        lthr = 0 if gcap > 0 else leaf_threshold
        ithr = 0 if gcap > 0 else internal_threshold
        S = band.scrunch_factor
        scrunched = band.scrunch_spec(spec_raw)
        n_t_s = scrunched.shape[1]

        spikes = encode(scrunched, mode="delta", threshold=encoder_threshold)

        if power_tracker is not None:
            power_tracker.record(
                f"Encoder (S={S})", spikes,
                band.instrument_native.n_chan,
                band.instrument_native.dt_ms * S,
            )

        plane = run_snd(
            spikes, band.snd_plan,
            leaf_threshold=lthr,
            internal_threshold=ithr,
            graded_cap=gcap,
            power_tracker=power_tracker,
            stage_prefix=f"SND (S={S})",
        )
        del spikes

        band_max_sweep_native = band.max_sweep_samples_native()
        if chunk_idx == 0:
            valid_lo_s = band_max_sweep_native // S
        else:
            valid_lo_s = max(0, (native_overlap - band_max_sweep_native) // S)

        results.append((plane, band, valid_lo_s, n_t_s))
    return results


# ---------------------------------------------------------------------------
# Per-plane matched filter + detection
# ---------------------------------------------------------------------------

def _detect_on_planes(
    plane_data: list,
    orchestrator: MultiRateOrchestrator,
    detection_threshold: float,
    noise_floor: float,
    min_smearing_factor: float,
    chunk_sample_offset: int,
    max_smearing_factor: float = 0.0,
    min_pulse_width_samples: int = 0,
) -> list:
    """Run matched filter + CCL detection on cached SND planes."""
    all_candidates = []

    for plane, band, valid_lo_s, n_t_s in plane_data:
        S = band.scrunch_factor
        instr_s = band.instrument_scrunched

        mf, best_w = boxcar_matched_filter_dm_scaled_fast(
            plane, band.dm_grid, instr_s,
            base_widths=BOXCAR_WIDTHS,
            smearing_factor=BOXCAR_SMEARING,
            noise_sigma=None,
            noise_floor=noise_floor,
            min_smearing_factor=min_smearing_factor,
            max_smearing_factor=max_smearing_factor,
        )

        chunk_offset_s = chunk_sample_offset // S

        cands = _detect_candidates_in_plane_ccl(
            mf, best_w, band.dm_grid, detection_threshold,
            instr_s, chunk_offset_s, (valid_lo_s, n_t_s),
            minimum_members=MINIMUM_MEMBERS,
            min_pulse_width_samples=min_pulse_width_samples,
        )
        del mf, best_w

        for c in cands:
            c.sample_number       *= S
            c.first_sample        *= S
            c.last_sample         *= S
            c.pulse_width_samples *= S
            c.boxcar_log2 = int(round(np.log2(max(1, c.pulse_width_samples))))
            c.time_s = c.sample_number * orchestrator.instrument.dt_ms * 1e-3

        all_candidates.extend(cands)

    if len(orchestrator.bands) > 1:
        all_candidates = merge_multiband_candidates(
            all_candidates, dm_tol=20.0, t_tol_ms=200.0
        )
    return all_candidates


# ---------------------------------------------------------------------------
# Per-injection detail extraction
# ---------------------------------------------------------------------------

def _per_injection_details(match_result: dict, injections: list) -> list:
    """Build per-injection summary dicts with detection status and candidate info."""
    detected_set = {id(inj): cand for cand, inj in match_result["true_positives"]}

    details = []
    for inj in injections:
        matched_cand = detected_set.get(id(inj))
        details.append({
            "dm": inj.dm,
            "t0_s": inj.t0_s,
            "width_ms": inj.width_ms,
            "inj_snr": inj.snr,
            "detected": matched_cand is not None,
            "cand_snr": matched_cand.snr if matched_cand else None,
            "cand_dm": matched_cand.dm if matched_cand else None,
            "cand_t_s": matched_cand.time_s if matched_cand else None,
            "cand_width_samples": (matched_cand.pulse_width_samples
                                   if matched_cand else None),
        })
    return details


def _summarise_fire_rates(tracker: PowerTracker) -> dict:
    """Extract mean fire rates for key stages from a PowerTracker."""
    rates = {}
    for name, stage in tracker._stages.items():
        rates[name] = {
            "fire_rate": stage.fire_rate,
            "n_neurons": stage.n_neurons,
            "spikes_per_second": stage.spikes_per_second,
        }
    return rates


def _per_band_completeness(
    injections: list,
    inj_details: list,
    band_scrunch_factors: list,
    band_dm_ranges: list,
) -> dict:
    """Return completeness per scrunch band keyed by 'completeness_S{S}'.

    Each injection is assigned to the band whose DM range contains its DM.
    Injections outside all band ranges (shouldn't happen) are skipped.
    """
    result = {}
    for S, (dm_lo, dm_hi) in zip(band_scrunch_factors, band_dm_ranges):
        band_injs = [
            det for inj, det in zip(injections, inj_details)
            if dm_lo <= inj.dm <= dm_hi
        ]
        if band_injs:
            n_det = sum(1 for d in band_injs if d["detected"])
            comp = n_det / len(band_injs)
        else:
            comp = float("nan")
        result[f"completeness_S{S}"] = comp
    return result


# ---------------------------------------------------------------------------
# Worker task — processes one outer (enc_thr, leaf_thr, int_thr, graded_cap) combo
# ---------------------------------------------------------------------------

def _worker_task(task: dict) -> dict:
    """Process one outer combo. Uses _g_orchestrator built by _worker_init.

    Returns a serializable dict with results for all inner (det_thr, noise_floor)
    combos so that the main process can write CSV/JSON.
    """
    global _g_orchestrator, _g_instr

    enc_thr      = task["enc_thr"]
    leaf_thr     = task["leaf_thr"]
    int_thr      = task["int_thr"]
    graded_cap   = task["graded_cap"]
    zero_dm_thr  = task["zero_dm_thr"]
    max_occ      = task["max_occ"]
    inner_combos = task["inner_combos"]
    injections   = task["injections"]
    power_model  = task["power_model"]
    rsrc         = task["rsrc"]

    orchestrator   = _g_orchestrator
    instr          = _g_instr
    native_overlap = orchestrator.min_chunk_samples
    chunk_samples  = task["chunk_samples"]

    power_tracker = PowerTracker()
    # Compute correct output bit-width(s) for this combo's tree mode.
    # The shared orchestrator was built with float defaults, so we must override.
    import math as _math
    from neurofrb.multirate import _round_to_hw_bits as _rhwb

    def _bits_for(gcap: int) -> int:
        """Bits for a band given its gcap (0 = binary or float based on thresholds)."""
        if gcap > 0:
            return _rhwb(_math.ceil(_math.log2(gcap + 1)))
        if leaf_thr > 0 or int_thr > 0:
            return 1
        return 32

    if isinstance(graded_cap, list):
        n_bands = len(orchestrator.bands)
        _per_band_bits = [_bits_for(g) for g in graded_cap]
        orchestrator.register_history_buffers(
            power_tracker, per_band_output_bits=_per_band_bits
        )
    else:
        orchestrator.register_history_buffers(
            power_tracker, output_bits=_bits_for(graded_cap)
        )

    inner_candidates: dict[tuple, list] = defaultdict(list)
    t_snd_start = time.time()
    chunk_idx = 0

    for sample_start, spec in SigprocReader(task["input_fil"]).iter_chunks(
        chunk_samples=chunk_samples,
        overlap_samples=native_overlap,
    ):
        n_t = spec.shape[1]
        if n_t < native_overlap + 100:
            break

        spec, _ = preprocess_filterbank(
            spec,
            channel_flag_sigma=task["channel_flag_sigma"],
            window_size=task["channel_flag_window"],
            zero_dm_threshold_sigma=zero_dm_thr,
            encoder_threshold=enc_thr,
            max_spike_occupancy=max_occ,
        )

        plane_data = _compute_snd_planes(
            spec, orchestrator,
            enc_thr, leaf_thr, int_thr, graded_cap,
            chunk_idx, native_overlap,
            power_tracker,
        )

        for det_thr, noise_floor, min_smear, min_pw, max_smear in inner_combos:
            cands = _detect_on_planes(
                plane_data, orchestrator,
                det_thr, noise_floor, min_smear,
                sample_start,
                max_smearing_factor=max_smear,
                min_pulse_width_samples=min_pw,
            )
            inner_candidates[(det_thr, noise_floor, min_smear, min_pw, max_smear)].extend(cands)

        del plane_data
        chunk_idx += 1

    t_snd_wall = time.time() - t_snd_start

    # ------------------------------------------------------------------
    # Fire rates and power
    fire_rates = _summarise_fire_rates(power_tracker)

    enc_rate = float(np.mean([
        v["fire_rate"] for k, v in fire_rates.items() if "Encoder" in k
    ])) if any("Encoder" in k for k in fire_rates) else 0.0

    l0_rates = [v["fire_rate"] for k, v in fire_rates.items()
                if "SND" in k and "L0" in k]
    snd_l0_rate = float(np.mean(l0_rates)) if l0_rates else 0.0

    root_rates = []
    for band in orchestrator.bands:
        S = band.scrunch_factor
        last_level = band.snd_plan.n_levels - 1
        key = f"SND (S={S}) L{last_level}"
        if key in fire_rates:
            root_rates.append(fire_rates[key]["fire_rate"])
    snd_root_rate = float(np.mean(root_rates)) if root_rates else 0.0

    stage_dyn = stage_leak = stage_sram = 0.0
    for stage in power_tracker._stages.values():
        stage_dyn  += stage.power_mw(power_model.energy_spike_pj)
        stage_leak += stage.leakage_mw(power_model.leakage_pj_per_neuron_per_ts)
        stage_sram += stage.state_access_mw(power_model.state_sram_pj_per_neuron_per_ts)

    total_buf_bytes = sum(buf for _, buf, _ in power_tracker._dram_buffers)
    fits_sram = total_buf_bytes <= power_model.on_chip_sram_bytes
    hist_pj_per_word = (power_model.history_sram_pj_per_word if fits_sram
                        else power_model.history_dram_pj_per_word)
    hist_mw = sum(
        (buf // 2) * rate * hist_pj_per_word * 1e-9
        for _, buf, rate in power_tracker._dram_buffers
    )
    grand_total_mw = stage_dyn + stage_leak + stage_sram + hist_mw
    t_total_wall = time.time() - t_snd_start

    # ------------------------------------------------------------------
    # Per inner-combo: veto + match + build row/json
    outer_key_prefix = _outer_key_for(enc_thr, leaf_thr, int_thr, graded_cap,
                                       zero_dm_thr, max_occ)
    band_scrunch_factors = task["band_scrunch_factors"]
    band_dm_ranges       = task["band_dm_ranges"]
    results = []

    for (det_thr, noise_floor, min_smear, min_pw, max_smear), candidates in inner_candidates.items():
        outer_inner_key = (f"{outer_key_prefix}_det{det_thr}"
                           f"_floor{noise_floor}_msf{min_smear}"
                           f"_mpw{min_pw}_mxsf{max_smear}")

        vetoed = temporal_coincidence_veto(
            candidates,
            window_ms=task["veto_window_ms"],
            min_dm_span_pc=task["veto_min_dm_span"],
        )

        if injections:
            match      = match_candidates_to_injections(vetoed, injections)
            n_tp       = match["n_tp"]
            n_fp       = match["fp_count"]
            completeness = match["completeness"]
            fp_per_inj = match["fp_per_injection"]
            inj_details = _per_injection_details(match, injections)
            band_comp   = _per_band_completeness(
                injections, inj_details,
                band_scrunch_factors, band_dm_ranges,
            )
        else:
            n_tp, n_fp, completeness, fp_per_inj, inj_details = (
                0, len(vetoed), 0.0, 0.0, []
            )
            band_comp = {f"completeness_S{S}": float("nan")
                         for S in band_scrunch_factors}

        graded_cap_str = ("-".join(str(v) for v in graded_cap)
                          if isinstance(graded_cap, list) else graded_cap)
        row = {
            "encoder_threshold":  enc_thr,
            "leaf_threshold":     leaf_thr,
            "internal_threshold": int_thr,
            "graded_cap":         graded_cap_str,
            "zero_dm_threshold":  "" if zero_dm_thr is None else zero_dm_thr,
            "max_spike_occupancy": max_occ,
            "detection_threshold":    det_thr,
            "binary_noise_floor":     noise_floor,
            "min_smearing_factor":    min_smear,
            "max_smearing_factor":    max_smear,
            "min_pulse_width_samples": min_pw,
            "n_injections":  len(injections),
            "n_tp":          n_tp,
            "n_fp":          n_fp,
            "completeness":  f"{completeness:.4f}",
            "fp_per_injection": f"{fp_per_inj:.4f}",
        }
        # Per-band completeness columns (nan → empty string for CSV readability)
        for S in band_scrunch_factors:
            key = f"completeness_S{S}"
            val = band_comp.get(key, float("nan"))
            row[key] = "" if (isinstance(val, float) and val != val) else f"{val:.4f}"
        row.update({
            "total_encoder_neurons": rsrc["total_encoder_neurons"],
            "total_snd_neurons":     rsrc["total_snd_neurons"],
            "total_snd_synapses":    rsrc["total_snd_synapses"],
            "history_buffer_mb": f"{rsrc['total_history_buffer_bytes'] / (1<<20):.3f}",
            "total_memory_mb":   f"{rsrc['total_memory_bytes'] / (1<<20):.3f}",
            "dynamic_total_mw":  f"{stage_dyn:.5f}",
            "leakage_total_mw":  f"{stage_leak:.5f}",
            "sram_total_mw":     f"{stage_sram:.5f}",
            "history_total_mw":  f"{hist_mw:.5f}",
            "grand_total_mw":    f"{grand_total_mw:.5f}",
            "encoder_fire_rate":      f"{enc_rate:.6f}",
            "snd_l0_fire_rate_mean":  f"{snd_l0_rate:.6f}",
            "snd_root_fire_rate":     f"{snd_root_rate:.8f}",
            "snd_wall_time_s":   f"{t_snd_wall:.2f}",
            "total_wall_time_s": f"{t_total_wall:.2f}",
        })

        json_entry = {
            "params": {
                "encoder_threshold":    enc_thr,
                "leaf_threshold":       leaf_thr,
                "internal_threshold":   int_thr,
                "graded_cap":           graded_cap,
                "zero_dm_threshold":    zero_dm_thr,
                "max_spike_occupancy":  max_occ,
                "detection_threshold":  det_thr,
                "binary_noise_floor":   noise_floor,
                "min_smearing_factor":  min_smear,
                "max_smearing_factor":  max_smear,
                "min_pulse_width_samples": min_pw,
            },
            "performance": {
                "n_injections":   len(injections),
                "n_tp":           n_tp,
                "n_fp":           n_fp,
                "completeness":   completeness,
                "fp_per_injection": fp_per_inj,
                "n_candidates_before_veto": len(candidates),
                "n_candidates_after_veto":  len(vetoed),
                "per_band_completeness": {
                    k: (None if (isinstance(v, float) and v != v) else v)
                    for k, v in band_comp.items()
                },
            },
            "injections":  inj_details,
            "fire_rates":  fire_rates,
            "power": {
                "dynamic_mw":         stage_dyn,
                "leakage_mw":         stage_leak,
                "sram_mw":            stage_sram,
                "history_mw":         hist_mw,
                "history_fits_sram":  fits_sram,
                "grand_total_mw":     grand_total_mw,
            },
            "resource": {
                "total_encoder_neurons": rsrc["total_encoder_neurons"],
                "total_snd_neurons":     rsrc["total_snd_neurons"],
                "total_snd_synapses":    rsrc["total_snd_synapses"],
                "history_buffer_bytes":  rsrc["total_history_buffer_bytes"],
                "total_memory_bytes":    rsrc["total_memory_bytes"],
                "n_bands":  rsrc["n_bands"],
                "bands":    rsrc["bands"],
            },
            "timing": {
                "n_chunks":         chunk_idx,
                "snd_wall_time_s":  t_snd_wall,
                "total_wall_time_s": t_total_wall,
            },
        }

        results.append((outer_inner_key, row, json_entry))

    return {
        "outer_key_prefix": outer_key_prefix,
        "results":          results,
        "t_snd_wall":       t_snd_wall,
        "t_total_wall":     t_total_wall,
        "n_chunks":         chunk_idx,
        "enc_rate":         enc_rate,
        "snd_root_rate":    snd_root_rate,
        "leaf_thr":         leaf_thr,
        "int_thr":          int_thr,
        "graded_cap":       graded_cap,
        # sample combo for progress display
        "sample_n_cands": len(inner_candidates.get(
            (DETECTION_THRESHOLDS[2],
             BINARY_NOISE_FLOORS[2] if _is_binary_mode(leaf_thr, int_thr) else 0.0,
             0.0, 1, 0.0),
            []
        )),
    }


# ---------------------------------------------------------------------------
# CSV schema
# ---------------------------------------------------------------------------

def _build_csv_fields(band_scrunch_factors: list) -> list:
    """Build CSV field list, inserting per-band completeness columns after fp_per_injection."""
    base_pre = [
        "encoder_threshold",
        "leaf_threshold",
        "internal_threshold",
        "graded_cap",
        "zero_dm_threshold",
        "max_spike_occupancy",
        "detection_threshold",
        "binary_noise_floor",
        "min_smearing_factor",
        "max_smearing_factor",
        "min_pulse_width_samples",
        "n_injections",
        "n_tp",
        "n_fp",
        "completeness",
        "fp_per_injection",
    ]
    band_cols = [f"completeness_S{S}" for S in band_scrunch_factors]
    base_post = [
        "total_encoder_neurons",
        "total_snd_neurons",
        "total_snd_synapses",
        "history_buffer_mb",
        "total_memory_mb",
        "dynamic_total_mw",
        "leakage_total_mw",
        "sram_total_mw",
        "history_total_mw",
        "grand_total_mw",
        "encoder_fire_rate",
        "snd_l0_fire_rate_mean",
        "snd_root_fire_rate",
        "snd_wall_time_s",
        "total_wall_time_s",
    ]
    return base_pre + band_cols + base_post


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-fil", required=True,
                        help="Path to input SIGPROC filterbank file")
    parser.add_argument("--injection-json", default=None,
                        help="JSON or CSV file with injection truth (optional)")
    parser.add_argument("--output-prefix", default="results/sweep/sweep",
                        help="Output file prefix; writes <prefix>.csv and <prefix>.json")
    parser.add_argument("--chunk-samples", type=int, default=65536)
    parser.add_argument("--min-dm", type=float, default=MIN_DM)
    parser.add_argument("--max-dm", type=float, default=MAX_DM)
    parser.add_argument("--channel-flag-sigma", type=float, default=5.0)
    parser.add_argument("--channel-flag-window", type=int, default=8192,
                        metavar="N",
                        help="Sub-window size in samples for windowed channel flagging "
                             "(default 8192).")
    parser.add_argument("--zero-dm", action="store_true")
    parser.add_argument("--zero-dm-threshold", type=float, default=None)
    parser.add_argument("--veto-window-ms", type=float, default=100.0)
    parser.add_argument("--veto-min-dm-span", type=float, default=500.0)
    parser.add_argument("--num-workers", type=int, default=1, metavar="N",
                        help="Number of parallel worker processes (default: 1). "
                             "Each worker builds its own orchestrator and reads "
                             "the filterbank file independently.")
    parser.add_argument("--worker-stagger-s", type=float, default=10.0, metavar="S",
                        help="Seconds between successive worker start times to avoid "
                             "I/O contention (default: 10.0; set to 0 to disable). "
                             "Worker k sleeps for k × S before building its orchestrator.")
    parser.add_argument("--verbose", action="store_true",
                        help="Print per-chunk progress (only useful with --num-workers 1)")
    args = parser.parse_args()

    if not os.path.exists(args.input_fil):
        print(f"Input file not found: {args.input_fil}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_prefix)), exist_ok=True)

    # ------------------------------------------------------------------
    # Load filterbank header
    print(f"Opening {args.input_fil}...")
    reader = SigprocReader(args.input_fil)
    hdr = reader.header
    print(f"  nchans={hdr.nchans}, tsamp={hdr.tsamp*1000:.3f} ms, "
          f"n_samples={hdr.n_samples} ({hdr.n_samples * hdr.tsamp:.1f} s)")
    instr = _derive_instrument(hdr)

    # ------------------------------------------------------------------
    # Load injection truth
    injections = []
    if args.injection_json:
        injections = _load_injections(args.injection_json)
        print(f"  Loaded {len(injections)} injections from {args.injection_json}")
    else:
        print("  No injection file provided — FP counts only, no TP/completeness")

    # ------------------------------------------------------------------
    # Build DM grid
    dm_grid = heimdall_dm_grid(
        min_dm=args.min_dm, max_dm=args.max_dm, dm_tol=1.05, instrument=instr
    )
    print(f"  DM grid: {len(dm_grid)} trials, "
          f"[{dm_grid[0]:.1f}, {dm_grid[-1]:.1f}] pc/cm³")

    # ------------------------------------------------------------------
    # Serialisable config for orchestrator construction (used in workers)
    build_config = {
        "instr_kwargs": {
            "n_chan":       instr.n_chan,
            "bw_mhz":      instr.bw_mhz,
            "f_centre_mhz": instr.f_centre_mhz,
            "dt_ms":       instr.dt_ms,
            "t_total_ms":  instr.t_total_ms,
        },
        "dm_grid":           dm_grid.tolist(),
        "max_scrunch_factor": MAX_SCRUNCH_FACTOR,
        "cluster_size":       CLUSTER_SIZE,
        "branching_factor":   BRANCHING_FACTOR,
        "boxcar_widths":      list(BOXCAR_WIDTHS),
        "boxcar_smearing":    BOXCAR_SMEARING,
        "dm_cluster_radius":  DM_CLUSTER_RADIUS,
        "t_cluster_radius":   T_CLUSTER_RADIUS,
        "minimum_members":    MINIMUM_MEMBERS,
    }

    # Build orchestrator in the main process (used for resource_summary only)
    print("\nBuilding orchestrator...")
    t_build = time.time()
    _worker_init(build_config)
    print(f"  Built in {time.time()-t_build:.1f} s  ({len(_g_orchestrator.bands)} bands)")
    _g_orchestrator.resource_summary(verbose=True)
    rsrc = _g_orchestrator.resource_summary(verbose=False)

    # Extract per-band geometry for task dispatch and CSV schema
    band_scrunch_factors = [b.scrunch_factor for b in _g_orchestrator.bands]
    band_dm_ranges = [
        (float(b.dm_grid[0]), float(b.dm_grid[-1]))
        for b in _g_orchestrator.bands
    ]
    n_bands = len(band_scrunch_factors)

    # ------------------------------------------------------------------
    # Chunk setup
    native_overlap = _g_orchestrator.min_chunk_samples
    chunk_samples = max(args.chunk_samples, 2 * native_overlap)
    stride = chunk_samples - native_overlap
    print(f"\n  chunk_samples={chunk_samples}, overlap={native_overlap}, "
          f"stride={stride}")

    # ------------------------------------------------------------------
    # Per-band injection coverage warning
    if injections:
        print("\n  Per-band injection coverage:")
        any_missing = False
        for S, (dm_lo, dm_hi) in zip(band_scrunch_factors, band_dm_ranges):
            band_n = sum(1 for inj in injections if dm_lo <= inj.dm <= dm_hi)
            flag = "" if band_n > 0 else "  *** WARNING: no injections in this band ***"
            print(f"    S={S:>2d}  DM [{dm_lo:.0f}, {dm_hi:.0f}]: {band_n} injections{flag}")
            if band_n == 0:
                any_missing = True
        if any_missing:
            print("  NOTE: bands with zero injections will report NaN completeness.")

    # ------------------------------------------------------------------
    # Define sweep combos — 6-tuple: (enc_thr, leaf_thr, int_thr, graded_cap,
    #                                  zero_dm_thr, max_occ)
    # max_occ is swept for binary/mixed; graded and float always use 0.0.
    binary_combos = [
        (enc_thr, leaf_thr, int_thr, 0, zdm, max_occ)
        for enc_thr in ENCODER_THRESHOLDS
        for leaf_thr, int_thr in LEAF_INT_PAIRS
        for zdm in ZERO_DM_THRESHOLDS
        for max_occ in SPIKE_OCCUPANCY_THRESHOLDS
    ]
    # Mixed-mode configs: validate band count before adding
    mixed_combos = []
    for cfg_name, leaf, int_t, gcap_list in MIXED_MODE_CONFIGS:
        if len(gcap_list) != n_bands:
            print(
                f"  WARNING: MIXED_MODE_CONFIGS entry '{cfg_name}' has "
                f"{len(gcap_list)} gcap entries but orchestrator has {n_bands} bands — skipping."
            )
            continue
        mixed_combos.extend([
            (enc_thr, leaf, int_t, list(gcap_list), zdm, max_occ)
            for enc_thr in ENCODER_THRESHOLDS
            for zdm in ZERO_DM_THRESHOLDS
            for max_occ in SPIKE_OCCUPANCY_THRESHOLDS
        ])
    graded_combos = [
        (enc_thr, 0, 0, GRADED_CAP, zdm, 0.0)
        for enc_thr in ENCODER_THRESHOLDS
        for zdm in ZERO_DM_THRESHOLDS
    ]
    float_combos = [
        (enc_thr, 0, 0, 0, zdm, 0.0)
        for enc_thr in ENCODER_THRESHOLDS
        for zdm in ZERO_DM_THRESHOLDS
    ]
    outer_combos = binary_combos + mixed_combos + graded_combos + float_combos

    # Inner combos — 5-tuple: (det_thr, noise_floor, min_smear, min_pulse_width, max_smear)
    binary_inner = [
        (det_thr, noise_floor, min_smear, min_pw, max_smear)
        for det_thr in DETECTION_THRESHOLDS
        for noise_floor in BINARY_NOISE_FLOORS
        for min_smear in MIN_SMEARING_FACTORS
        for min_pw in MIN_PULSE_WIDTH_SAMPLES
        for max_smear in MAX_SMEARING_FACTORS
    ]
    non_binary_inner = [
        (det_thr, 0.0, min_smear, min_pw, max_smear)
        for det_thr in DETECTION_THRESHOLDS
        for min_smear in MIN_SMEARING_FACTORS
        for min_pw in MIN_PULSE_WIDTH_SAMPLES
        for max_smear in MAX_SMEARING_FACTORS
    ]

    n_binary_outer = len(binary_combos) + len(mixed_combos)
    n_total = (n_binary_outer * len(binary_inner)
               + (len(graded_combos) + len(float_combos)) * len(non_binary_inner))
    print(f"\n  Outer combos: {len(outer_combos)}  "
          f"({len(binary_combos)} uniform-binary, {len(mixed_combos)} mixed-mode, "
          f"{len(graded_combos)} graded, {len(float_combos)} float)  "
          f"× {len(ZERO_DM_THRESHOLDS)} zero-DM × {len(SPIKE_OCCUPANCY_THRESHOLDS)} occupancy")
    print(f"  Binary inner: {len(binary_inner)}  "
          f"(det={DETECTION_THRESHOLDS}, floor={BINARY_NOISE_FLOORS}, "
          f"msf={MIN_SMEARING_FACTORS}, mpw={MIN_PULSE_WIDTH_SAMPLES}, "
          f"mxsf={MAX_SMEARING_FACTORS})")
    print(f"  Graded/float inner: {len(non_binary_inner)}  "
          f"(det={DETECTION_THRESHOLDS}, msf={MIN_SMEARING_FACTORS}, "
          f"mpw={MIN_PULSE_WIDTH_SAMPLES}, mxsf={MAX_SMEARING_FACTORS})")
    print(f"  Total combinations: {n_total}")

    # ------------------------------------------------------------------
    # Build CSV field list (depends on band count)
    csv_fields = _build_csv_fields(band_scrunch_factors)

    # ------------------------------------------------------------------
    # Open output files; resume support
    csv_path  = args.output_prefix + ".csv"
    json_path = args.output_prefix + ".json"

    completed: set[str] = set()
    all_json_results: dict = {}
    if os.path.exists(json_path):
        with open(json_path) as fh:
            all_json_results = json.load(fh)
        completed = set(all_json_results.keys())
        print(f"  Resuming: {len(completed)}/{n_total} combos already done")

    def _flush_json():
        with open(json_path, "w") as fh:
            json.dump(all_json_results, fh, indent=2)

    csv_exists = os.path.exists(csv_path)
    csv_fh = open(csv_path, "a", newline="")
    csv_writer = csv.DictWriter(csv_fh, fieldnames=csv_fields, extrasaction="ignore")
    if not csv_exists:
        csv_writer.writeheader()

    # ------------------------------------------------------------------
    # Build pending task list
    power_model = PowerModel.spinnaker2()

    pending_tasks = []
    for enc_thr, leaf_thr, int_thr, graded_cap, zero_dm_thr, max_occ in outer_combos:
        outer_key_prefix = _outer_key_for(enc_thr, leaf_thr, int_thr, graded_cap,
                                          zero_dm_thr, max_occ)
        inner_combos = _inner_combos_for(
            leaf_thr, int_thr, graded_cap, binary_inner, non_binary_inner
        )
        pending_inner = [
            (det_thr, nf, msf, mpw, mxsf)
            for det_thr, nf, msf, mpw, mxsf in inner_combos
            if f"{outer_key_prefix}_det{det_thr}_floor{nf}_msf{msf}_mpw{mpw}_mxsf{mxsf}"
            not in completed
        ]
        if not pending_inner:
            continue
        pending_tasks.append({
            "enc_thr":      enc_thr,
            "leaf_thr":     leaf_thr,
            "int_thr":      int_thr,
            "graded_cap":   graded_cap,
            "zero_dm_thr":  zero_dm_thr,
            "max_occ":      max_occ,
            "inner_combos": pending_inner,
            "injections":   injections,
            "power_model":  power_model,
            "rsrc":         rsrc,
            "input_fil":    args.input_fil,
            "chunk_samples":        chunk_samples,
            "channel_flag_sigma":   args.channel_flag_sigma,
            "channel_flag_window":  args.channel_flag_window,
            "veto_window_ms":       args.veto_window_ms,
            "veto_min_dm_span":     args.veto_min_dm_span,
            "verbose":              args.verbose,
            "band_scrunch_factors": band_scrunch_factors,
            "band_dm_ranges":       band_dm_ranges,
        })

    n_pending = len(pending_tasks)
    n_done_at_start = len(outer_combos) - n_pending
    print(f"\n  {n_pending} outer combos to process "
          f"({n_done_at_start} already done)")

    if not pending_tasks:
        csv_fh.close()
        print("All combos complete.")
        return

    # ------------------------------------------------------------------
    # Execute tasks — serial or parallel
    print(f"\nStarting sweep (num_workers={args.num_workers})...\n")
    outer_done = n_done_at_start

    if args.num_workers == 1:
        # Serial: _g_orchestrator already built above; run tasks in-process
        results_iter = map(_worker_task, pending_tasks)
        pool = None
    else:
        # Parallel: each worker builds its own orchestrator, staggered in time
        _start_counter = mp.Value("i", 0)
        _start_lock    = mp.Lock()
        pool = mp.Pool(
            processes=args.num_workers,
            initializer=_worker_init_parallel,
            initargs=(build_config, _start_counter, _start_lock,
                      args.worker_stagger_s),
        )
        results_iter = pool.imap_unordered(_worker_task, pending_tasks)

    try:
        for task_result in results_iter:
            # Write all inner-combo results for this outer combo
            for outer_inner_key, row, json_entry in task_result["results"]:
                csv_writer.writerow(row)
                all_json_results[outer_inner_key] = json_entry
                completed.add(outer_inner_key)
            csv_fh.flush()
            _flush_json()

            outer_done += 1
            leaf_thr   = task_result["leaf_thr"]
            int_thr    = task_result["int_thr"]
            graded_cap = task_result["graded_cap"]
            if _is_binary_mode(leaf_thr, int_thr):
                if isinstance(graded_cap, list) and any(g > 0 for g in graded_cap):
                    g_str = "-".join(str(v) for v in graded_cap)
                    mode_label = f"mixed leaf={leaf_thr} int={int_thr} gcap=[{g_str}]"
                else:
                    mode_label = f"binary leaf={leaf_thr} int={int_thr}"
            elif isinstance(graded_cap, list):
                g_str = "-".join(str(v) for v in graded_cap)
                mode_label = f"graded(per-band) cap=[{g_str}]"
            elif graded_cap > 0:
                mode_label = f"graded cap={graded_cap}"
            else:
                mode_label = "float"
            print(f"[{outer_done}/{len(outer_combos)}]  {task_result['outer_key_prefix']}  "
                  f"{mode_label}  "
                  f"SND={task_result['t_snd_wall']:.1f}s, "
                  f"enc_rate={task_result['enc_rate']:.3f}, "
                  f"root_rate={task_result['snd_root_rate']:.5f}, "
                  f"~{task_result['sample_n_cands']} cands @ "
                  f"det={DETECTION_THRESHOLDS[2]}")
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    csv_fh.close()
    print(f"\nSweep complete. Results written to:")
    print(f"  {csv_path}")
    print(f"  {json_path}")


if __name__ == "__main__":
    mp.set_start_method("fork", force=True)
    main()
