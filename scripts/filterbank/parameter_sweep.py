"""Parameter sweep over encoding/threshold combinations for a filterbank file.

Tree modes (outer loop):
  A. Binary  (leaf_threshold > 0, internal_threshold > 0): 1-bit outputs
  B. Graded  (graded_cap=15, thresholds=0): 4-bit integer-count outputs
  C. Float   (all zero): full float32 outputs (sensitivity ceiling)

Outer loop: (encoder_threshold, leaf_threshold, internal_threshold, graded_cap)
  → encode spikes and run SDG once per combo per chunk; cache the output plane.

Inner loop: (detection_threshold, binary_noise_floor)
  → re-run only matched filter + CCL on cached planes; much cheaper than SDG.
  For graded and float modes binary_noise_floor is always 0.0 (not swept).

Output:
  <output_prefix>.csv  — one row per (outer × inner) parameter combo
  <output_prefix>.json — per-injection details + full stats for each combo

Usage:
    python scripts/filterbank/parameter_sweep.py \\
        --input-fil /path/to/file.fil \\
        --injection-json /path/to/injections.json \\
        --output-prefix results/sweep/nc_sweep

Hardware parameters (cluster-size, branching-factor, etc.) mirror the notebook
defaults. The SDG tree is built once; only encoding/threshold parameters change.
"""

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import asdict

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

try:
    from neurofrb.cython.sdg import run_sdg
except ImportError:
    from neurofrb.sdg import run_sdg  # type: ignore


# ---------------------------------------------------------------------------
# Hardcoded search grids
# ---------------------------------------------------------------------------

ENCODER_THRESHOLDS = [0.75, 1.0, 1.25, 1.5, 2.0]

# (leaf_threshold, internal_threshold) pairs for binary mode (mode A)
LEAF_INT_PAIRS = [
    (1, 1),
    (1, 2),
    (1, 3),
    (2, 1),
    (2, 2),
    (2, 3),
    (2, 4),
    (3, 3),
    (3, 4),
]

# graded_cap for mode B (4-bit: values 0–15)
GRADED_CAP = 15

DETECTION_THRESHOLDS = [6.0, 7.0, 8.0, 9.0, 10.0]

# Only swept in binary mode (modes B and C use noise_floor=0.0)
BINARY_NOISE_FLOORS = [0.0, 0.1, 0.15, 0.2]

# Fixed pipeline parameters (match notebook defaults)
CLUSTER_SIZE = 4
BRANCHING_FACTOR = 8
BOXCAR_WIDTHS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
BOXCAR_SMEARING = 0.1
DM_CLUSTER_RADIUS = 16
T_CLUSTER_RADIUS = 64
MINIMUM_MEMBERS = 10
MAX_SCRUNCH_FACTOR = 4
MIN_DM = 10.0
MAX_DM = 2500.0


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


def _fmt_bytes(b: int) -> str:
    if b >= 1 << 20:
        return f"{b / (1 << 20):.2f} MB"
    if b >= 1 << 10:
        return f"{b / (1 << 10):.2f} KB"
    return f"{b} B"


# ---------------------------------------------------------------------------
# Per-chunk SDG plane computation
# ---------------------------------------------------------------------------

def _compute_sdg_planes(
    spec_raw: np.ndarray,
    orchestrator: MultiRateOrchestrator,
    encoder_threshold: float,
    leaf_threshold: int,
    internal_threshold: int,
    graded_cap: int,
    chunk_idx: int,
    native_overlap: int,
    power_tracker: PowerTracker,
) -> list:
    """Encode + run SDG on all bands; return list of (plane, band, valid_lo_s, n_t_s).

    power_tracker accumulates per-stage fire statistics (encoder + SDG levels).
    Returns raw SDG output planes so that matched filter and detection can be
    swept independently over (detection_threshold, noise_floor) combinations.
    """
    results = []
    for band in orchestrator.bands:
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

        plane = run_sdg(
            spikes, band.sdg_plan,
            leaf_threshold=leaf_threshold,
            internal_threshold=internal_threshold,
            graded_cap=graded_cap,
            power_tracker=power_tracker,
            stage_prefix=f"SDG (S={S})",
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
    chunk_sample_offset: int,
) -> list:
    """Run matched filter + CCL detection on cached SDG planes.

    plane_data: list of (plane, band, valid_lo_s, n_t_s) from _compute_sdg_planes.
    Returns candidates with times in native sample units.
    """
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
        )

        chunk_offset_s = chunk_sample_offset // S

        cands = _detect_candidates_in_plane_ccl(
            mf, best_w, band.dm_grid, detection_threshold,
            instr_s, chunk_offset_s, (valid_lo_s, n_t_s),
            minimum_members=MINIMUM_MEMBERS,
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


# ---------------------------------------------------------------------------
# CSV schema
# ---------------------------------------------------------------------------

CSV_FIELDS = [
    # parameters
    "encoder_threshold",
    "leaf_threshold",
    "internal_threshold",
    "graded_cap",
    "detection_threshold",
    "binary_noise_floor",
    # detection performance
    "n_injections",
    "n_tp",
    "n_fp",
    "completeness",
    "fp_per_injection",
    # resource (from orchestrator resource_summary, computed once)
    "total_encoder_neurons",
    "total_sdg_neurons",
    "total_sdg_synapses",
    "history_buffer_mb",
    "total_memory_mb",
    # power (dynamic lower bound from PowerModel)
    "dynamic_total_mw",
    "leakage_total_mw",
    "sram_total_mw",
    "history_total_mw",
    "grand_total_mw",
    # fire rates (per outer combo; mean across chunks)
    "encoder_fire_rate",
    "sdg_l0_fire_rate_mean",
    "sdg_root_fire_rate",
    # timing
    "sdg_wall_time_s",    # wall time for all SDG chunks in this outer combo
    "total_wall_time_s",  # wall time for MF+detection inner sweep too
]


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
    parser.add_argument("--zero-dm", action="store_true")
    parser.add_argument("--zero-dm-threshold", type=float, default=None)
    parser.add_argument("--veto-window-ms", type=float, default=100.0)
    parser.add_argument("--veto-min-dm-span", type=float, default=500.0)
    parser.add_argument("--verbose", action="store_true",
                        help="Print per-chunk progress for each outer combo")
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
    # Build orchestrator ONCE (tree structure is fixed across all sweep points)
    print("\nBuilding MultiRateOrchestrator (once)...")
    t_build = time.time()
    orchestrator = MultiRateOrchestrator(
        instrument=instr,
        dm_grid=dm_grid,
        scrunch_factors=None,          # auto-derive bands
        max_scrunch_factor=MAX_SCRUNCH_FACTOR,
        cluster_size=CLUSTER_SIZE,
        branching_factor=BRANCHING_FACTOR,
        encoder_threshold=1.0,         # placeholder; overridden per sweep point
        encode_mode="delta",
        leaf_threshold=0,              # placeholder
        internal_threshold=0,          # placeholder
        detection_threshold=8.0,       # placeholder
        boxcar_widths_base=BOXCAR_WIDTHS,
        boxcar_smearing_factor=BOXCAR_SMEARING,
        dm_cluster_radius=DM_CLUSTER_RADIUS,
        t_cluster_radius=T_CLUSTER_RADIUS,
        minimum_members=MINIMUM_MEMBERS,
        binary_noise_floor=0.0,        # ignored; passed per call
    )
    print(f"  Built in {time.time()-t_build:.1f} s  ({len(orchestrator.bands)} bands)")
    orchestrator.resource_summary(verbose=True)

    # Resource summary (fixed for all combos)
    rsrc = orchestrator.resource_summary(verbose=False)

    # ------------------------------------------------------------------
    # Chunk setup
    native_overlap = orchestrator.min_chunk_samples
    chunk_samples = max(args.chunk_samples, 2 * native_overlap)
    stride = chunk_samples - native_overlap
    print(f"\n  chunk_samples={chunk_samples}, overlap={native_overlap}, "
          f"stride={stride}")

    # Pre-load all chunks to avoid re-reading the file per outer combo
    # For large files, this can be a lot of RAM. For the Northern Cross 130s file:
    # n_chunks ~ 130s / (stride * dt_ms * 1e-3) ~ 130 / (23036 * 0.138e-3) ~ 41 chunks
    # Each chunk: 1024 * 65536 * 4 bytes ~ 256 MB → 41 chunks ~ 10 GB — too large!
    # Instead, re-read the file for each outer combo (cheaper: IO vs memory).
    print("  Will re-read the filterbank file for each outer parameter combination.")

    # ------------------------------------------------------------------
    # Define sweep combos
    # Outer combo: (enc_thr, leaf_thr, int_thr, graded_cap)
    # Mode A — binary: leaf/int thresholds active, graded_cap=0
    binary_combos = [
        (enc_thr, leaf_thr, int_thr, 0)
        for enc_thr in ENCODER_THRESHOLDS
        for leaf_thr, int_thr in LEAF_INT_PAIRS
    ]
    # Mode B — graded: graded_cap=15, thresholds=0
    graded_combos = [
        (enc_thr, 0, 0, GRADED_CAP)
        for enc_thr in ENCODER_THRESHOLDS
    ]
    # Mode C — float: all zeros (sensitivity ceiling)
    float_combos = [
        (enc_thr, 0, 0, 0)
        for enc_thr in ENCODER_THRESHOLDS
    ]
    outer_combos = binary_combos + graded_combos + float_combos

    # Inner combos: binary mode sweeps noise_floor; graded/float always use 0.0
    binary_inner = [
        (det_thr, noise_floor)
        for det_thr in DETECTION_THRESHOLDS
        for noise_floor in BINARY_NOISE_FLOORS
    ]
    non_binary_inner = [(det_thr, 0.0) for det_thr in DETECTION_THRESHOLDS]

    n_total = (len(binary_combos) * len(binary_inner)
               + (len(graded_combos) + len(float_combos)) * len(non_binary_inner))
    print(f"\n  Outer combos: {len(outer_combos)}  "
          f"({len(binary_combos)} binary, {len(graded_combos)} graded, "
          f"{len(float_combos)} float)")
    print(f"  Binary inner: {len(binary_inner)}  "
          f"(det_thr={DETECTION_THRESHOLDS}, floor={BINARY_NOISE_FLOORS})")
    print(f"  Graded/float inner: {len(non_binary_inner)}  "
          f"(det_thr={DETECTION_THRESHOLDS}, floor=0.0)")
    print(f"  Total combinations: {n_total}")

    # ------------------------------------------------------------------
    # Open output files
    csv_path  = args.output_prefix + ".csv"
    json_path = args.output_prefix + ".json"

    # Resume support: load already-completed combos
    completed = set()
    all_json_results = {}
    if os.path.exists(json_path):
        with open(json_path) as fh:
            all_json_results = json.load(fh)
        completed = set(all_json_results.keys())
        print(f"  Resuming: {len(completed)}/{n_total} combos already done")

    def _inner_combos_for(leaf_thr: int, int_thr: int, graded_cap: int):
        """Return the appropriate inner combos for this tree mode."""
        if leaf_thr > 0 or int_thr > 0:
            return binary_inner   # mode A — sweep noise_floor
        return non_binary_inner   # modes B and C — noise_floor=0.0 always

    csv_exists = os.path.exists(csv_path)
    csv_fh = open(csv_path, "a", newline="")
    csv_writer = csv.DictWriter(csv_fh, fieldnames=CSV_FIELDS)
    if not csv_exists:
        csv_writer.writeheader()

    def _flush_json():
        with open(json_path, "w") as fh:
            json.dump(all_json_results, fh, indent=2)

    # ------------------------------------------------------------------
    # Main sweep loop
    zero_dm_active = args.zero_dm or (args.zero_dm_threshold is not None)
    power_model = PowerModel.spinnaker2()

    print(f"\nStarting sweep ({len(outer_combos)} outer combos)...\n")
    outer_done = 0

    for enc_thr, leaf_thr, int_thr, graded_cap in outer_combos:
        outer_key_prefix = (
            f"enc{enc_thr}_leaf{leaf_thr}_int{int_thr}_graded{graded_cap}"
        )
        inner_combos = _inner_combos_for(leaf_thr, int_thr, graded_cap)

        # Check if ALL inner combos for this outer are done
        all_inner_done = all(
            f"{outer_key_prefix}_det{det_thr}_floor{noise_floor}" in completed
            for det_thr, noise_floor in inner_combos
        )
        if all_inner_done:
            outer_done += 1
            continue

        if leaf_thr > 0 or int_thr > 0:
            mode_label = f"binary leaf={leaf_thr} int={int_thr}"
        elif graded_cap > 0:
            mode_label = f"graded cap={graded_cap}"
        else:
            mode_label = "float"
        print(f"[{outer_done+1}/{len(outer_combos)}]  "
              f"enc_thr={enc_thr}  {mode_label}")

        # Create a PowerTracker for this outer combo (accumulates across all chunks)
        power_tracker = PowerTracker()
        orchestrator.register_history_buffers(power_tracker)

        # Accumulate all candidates per (det_thr, noise_floor) across all chunks
        inner_candidates: dict[tuple, list] = defaultdict(list)

        t_sdg_start = time.time()
        chunk_idx = 0

        for sample_start, spec in SigprocReader(args.input_fil).iter_chunks(
            chunk_samples=chunk_samples,
            overlap_samples=native_overlap,
        ):
            n_t = spec.shape[1]
            if n_t < native_overlap + 100:
                break

            # Pre-processing (CPU)
            spec, _ = preprocess_filterbank(
                spec,
                zero_dm=zero_dm_active,
                channel_flag_sigma=args.channel_flag_sigma,
                zero_dm_threshold_sigma=args.zero_dm_threshold,
            )

            # Compute SDG planes for all bands
            plane_data = _compute_sdg_planes(
                spec, orchestrator,
                enc_thr, leaf_thr, int_thr, graded_cap,
                chunk_idx, native_overlap,
                power_tracker,
            )

            # Inner sweep: MF + detection for each (det_thr, noise_floor)
            for det_thr, noise_floor in inner_combos:
                combo_key = (det_thr, noise_floor)
                outer_inner_key = f"{outer_key_prefix}_det{det_thr}_floor{noise_floor}"
                if outer_inner_key in completed:
                    continue

                cands = _detect_on_planes(
                    plane_data, orchestrator,
                    det_thr, noise_floor,
                    sample_start,
                )
                inner_candidates[combo_key].extend(cands)

            # Free SDG planes
            del plane_data

            if args.verbose:
                t_s = sample_start * instr.dt_ms / 1000.0
                print(f"    chunk {chunk_idx:>3d}  t={t_s:.1f}s")
            chunk_idx += 1

        t_sdg_wall = time.time() - t_sdg_start

        # ------------------------------------------------------------------
        # Post-pipeline veto and matching for each inner combo
        t_inner_start = time.time()

        # Extract fire rates (same for all inner combos under this outer)
        fire_rates = _summarise_fire_rates(power_tracker)

        # Compute mean fire rates for CSV summary columns
        enc_rate = np.mean([
            v["fire_rate"] for k, v in fire_rates.items() if "Encoder" in k
        ]) if any("Encoder" in k for k in fire_rates) else 0.0

        l0_rates = [v["fire_rate"] for k, v in fire_rates.items()
                    if "SDG" in k and "L0" in k]
        sdg_l0_rate = float(np.mean(l0_rates)) if l0_rates else 0.0

        # Root fire rate: last SDG level across bands
        root_rates = []
        for band in orchestrator.bands:
            S = band.scrunch_factor
            last_level = band.sdg_plan.n_levels - 1
            key = f"SDG (S={S}) L{last_level}"
            if key in fire_rates:
                root_rates.append(fire_rates[key]["fire_rate"])
        sdg_root_rate = float(np.mean(root_rates)) if root_rates else 0.0

        # Compute power from PowerTracker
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

        t_total_wall = t_sdg_wall + (time.time() - t_inner_start)

        for (det_thr, noise_floor), candidates in inner_candidates.items():
            outer_inner_key = f"{outer_key_prefix}_det{det_thr}_floor{noise_floor}"
            if outer_inner_key in completed:
                continue

            # Temporal coincidence veto
            vetoed = temporal_coincidence_veto(
                candidates,
                window_ms=args.veto_window_ms,
                min_dm_span_pc=args.veto_min_dm_span,
            )

            # Match to injections
            if injections:
                match = match_candidates_to_injections(vetoed, injections)
                n_tp = match["n_tp"]
                n_fp = match["fp_count"]
                completeness = match["completeness"]
                fp_per_inj = match["fp_per_injection"]
                inj_details = _per_injection_details(match, injections)
            else:
                n_tp = 0
                n_fp = len(vetoed)
                completeness = 0.0
                fp_per_inj = 0.0
                inj_details = []

            # CSV row
            row = {
                "encoder_threshold": enc_thr,
                "leaf_threshold": leaf_thr,
                "internal_threshold": int_thr,
                "graded_cap": graded_cap,
                "detection_threshold": det_thr,
                "binary_noise_floor": noise_floor,
                "n_injections": len(injections),
                "n_tp": n_tp,
                "n_fp": n_fp,
                "completeness": f"{completeness:.4f}",
                "fp_per_injection": f"{fp_per_inj:.4f}",
                "total_encoder_neurons": rsrc["total_encoder_neurons"],
                "total_sdg_neurons": rsrc["total_sdg_neurons"],
                "total_sdg_synapses": rsrc["total_sdg_synapses"],
                "history_buffer_mb": f"{rsrc['total_history_buffer_bytes'] / (1<<20):.3f}",
                "total_memory_mb": f"{rsrc['total_memory_bytes'] / (1<<20):.3f}",
                "dynamic_total_mw": f"{stage_dyn:.5f}",
                "leakage_total_mw": f"{stage_leak:.5f}",
                "sram_total_mw": f"{stage_sram:.5f}",
                "history_total_mw": f"{hist_mw:.5f}",
                "grand_total_mw": f"{grand_total_mw:.5f}",
                "encoder_fire_rate": f"{enc_rate:.6f}",
                "sdg_l0_fire_rate_mean": f"{sdg_l0_rate:.6f}",
                "sdg_root_fire_rate": f"{sdg_root_rate:.8f}",
                "sdg_wall_time_s": f"{t_sdg_wall:.2f}",
                "total_wall_time_s": f"{t_total_wall:.2f}",
            }
            csv_writer.writerow(row)
            csv_fh.flush()

            # JSON entry (full detail)
            all_json_results[outer_inner_key] = {
                "params": {
                    "encoder_threshold": enc_thr,
                    "leaf_threshold": leaf_thr,
                    "internal_threshold": int_thr,
                    "graded_cap": graded_cap,
                    "detection_threshold": det_thr,
                    "binary_noise_floor": noise_floor,
                },
                "performance": {
                    "n_injections": len(injections),
                    "n_tp": n_tp,
                    "n_fp": n_fp,
                    "completeness": completeness,
                    "fp_per_injection": fp_per_inj,
                    "n_candidates_before_veto": len(candidates),
                    "n_candidates_after_veto": len(vetoed),
                },
                "injections": inj_details,
                "fire_rates": fire_rates,
                "power": {
                    "dynamic_mw": stage_dyn,
                    "leakage_mw": stage_leak,
                    "sram_mw": stage_sram,
                    "history_mw": hist_mw,
                    "history_fits_sram": fits_sram,
                    "grand_total_mw": grand_total_mw,
                },
                "resource": {
                    "total_encoder_neurons": rsrc["total_encoder_neurons"],
                    "total_sdg_neurons": rsrc["total_sdg_neurons"],
                    "total_sdg_synapses": rsrc["total_sdg_synapses"],
                    "history_buffer_bytes": rsrc["total_history_buffer_bytes"],
                    "total_memory_bytes": rsrc["total_memory_bytes"],
                    "n_bands": rsrc["n_bands"],
                    "bands": rsrc["bands"],
                },
                "timing": {
                    "n_chunks": chunk_idx,
                    "sdg_wall_time_s": t_sdg_wall,
                    "total_wall_time_s": t_total_wall,
                },
            }
            completed.add(outer_inner_key)

        _flush_json()
        outer_done += 1

        # Progress summary for this outer combo
        sample_floor = BINARY_NOISE_FLOORS[2] if (leaf_thr > 0 or int_thr > 0) else 0.0
        sample_inner = inner_candidates.get(
            (DETECTION_THRESHOLDS[2], sample_floor), []
        )
        n_cand_sample = len(sample_inner)
        print(f"    Done: {chunk_idx} chunks, "
              f"SDG={t_sdg_wall:.1f}s, "
              f"enc_rate={enc_rate:.3f}, root_rate={sdg_root_rate:.5f}, "
              f"~{n_cand_sample} cands @ det={DETECTION_THRESHOLDS[2]}/floor={sample_floor}")

    csv_fh.close()
    print(f"\nSweep complete. Results written to:")
    print(f"  {csv_path}")
    print(f"  {json_path}")


if __name__ == "__main__":
    main()
