#!/usr/bin/env python3
"""Batch SND pipeline runner: processes multiple filterbank files in parallel.

Input directory layout expected:
    <input_dir>/
    ├── CUT_A_110_inj_13_processed.fil
    ├── CUT_A_110_inj_params.csv
    ├── CUT_A_110_inj_13_processed_<datetime>/   ← Heimdall output dir
    │   └── <datetime>_all_candidates.csv
    └── ...

Output directory layout produced:
    <output_dir>/
    └── CUT_A_110_inj_13_processed/
        ├── CUT_A_110_inj_13_processed.fil  → symlink to input
        ├── CUT_A_110_inj_params.csv        → symlink to input
        ├── <datetime>_all_candidates.csv   → symlink to Heimdall output
        └── snd_candidates.cand             ← pipeline output

Usage:
    python scripts/batch_run_pipeline.py <input_dir> <output_dir> [options]
"""

import argparse
import json
import logging
import multiprocessing
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neurofrb import (
    Instrument,
    SigprocReader,
    StreamingPipelineConfig,
    process_filterbank_stream,
    write_candidates_cand_format,
    MultiRateOrchestrator,
    process_filterbank_stream_multirate,
    PowerTracker,
    PowerModel,
    GpuReference,
)
from neurofrb.instrument import heimdall_dm_grid
from neurofrb.multirate import temporal_coincidence_veto

PROGRESS_FILE = "progress.json"
# Matches e.g. CUT_A_110_inj_13_processed.fil → group 1 = CUT_A_110
_FIL_RE = re.compile(r"^(CUT_[A-Z]+_\d+)_inj_\d+_processed\.fil$")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(processName)-18s] %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )


def _derive_instrument(header) -> "Instrument":
    return Instrument(
        n_chan=header.nchans,
        bw_mhz=header.bw_mhz,
        f_centre_mhz=header.f_centre_mhz,
        dt_ms=header.tsamp * 1000.0,
        t_total_ms=header.n_samples * header.tsamp * 1000.0,
    )


def _find_inj_params_csv(fil_path: Path) -> Path | None:
    """Derive injection-params CSV path from filterbank filename."""
    m = _FIL_RE.match(fil_path.name)
    if not m:
        return None
    csv_path = fil_path.parent / f"{m.group(1)}_inj_params.csv"
    return csv_path if csv_path.exists() else None


def _find_heimdall_dir(fil_path: Path) -> Path | None:
    """Find the Heimdall output directory for this fil file.

    Looks for a directory in the same parent whose name starts with
    <fil_stem>_ (the Heimdall convention appends a datetime suffix).
    If multiple matches exist, returns the lexicographically last one.
    """
    stem = fil_path.stem
    matches = [
        d for d in fil_path.parent.iterdir()
        if d.is_dir() and d.name.startswith(f"{stem}_")
    ]
    return sorted(matches)[-1] if matches else None


def _find_heimdall_candidates(fil_path: Path) -> Path | None:
    """Return the all_candidates CSV inside the Heimdall output dir."""
    hdir = _find_heimdall_dir(fil_path)
    if hdir is None:
        return None
    files = list(hdir.glob("*all_candidates*"))
    return files[0] if files else None


def _safe_symlink(target: Path, link: Path) -> None:
    """Create symlink, ignoring if it already exists and is correct."""
    if link.is_symlink():
        if link.resolve() == target.resolve():
            return
        link.unlink()
    elif link.exists():
        return  # real file already there, leave it
    os.symlink(target.resolve(), link)


# ---------------------------------------------------------------------------
# Progress log (written atomically on every state change for crash safety)
# ---------------------------------------------------------------------------

def _load_progress(log_path: Path) -> dict:
    if log_path.exists():
        try:
            with open(log_path) as f:
                return json.load(f)
        except json.JSONDecodeError:
            pass
    return {}


def _update_progress(log_path: Path, lock, key: str, status: str, extra: dict | None = None) -> None:
    with lock:
        try:
            with open(log_path) as f:
                progress = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            progress = {}

        progress[key] = {
            "status": status,
            "updated": datetime.now().isoformat(timespec="seconds"),
            **(extra or {}),
        }

        tmp = log_path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(progress, f, indent=2)
        tmp.replace(log_path)


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def _process_one(work: tuple) -> tuple[str, bool, str | None]:
    """Worker: set up output directory and run the SND pipeline for one fil."""
    fil_str, out_dir_str, log_str, lock, cfg, task_idx = work

    fil_path = Path(fil_str)
    out_dir = Path(out_dir_str)
    log_path = Path(log_str)
    key = str(fil_path)

    log = logging.getLogger(multiprocessing.current_process().name)

    # Stagger startup to avoid simultaneous RAM spikes when many workers
    # initialise their orchestrators at once.  Tasks beyond the first pool
    # cycle don't need a delay (a slot opened up naturally), so cap at
    # (num_workers - 1) * stagger_seconds.
    stagger_s = cfg["stagger_seconds"]
    if stagger_s > 0:
        delay = min(task_idx, cfg["num_workers"] - 1) * stagger_s
        if delay > 0:
            log.info(f"Staggering {delay:.1f}s (task {task_idx}) — {fil_path.name}")
            time.sleep(delay)

    log.info(f"Starting  {fil_path.name}")

    out_sub = out_dir / fil_path.stem
    out_sub.mkdir(parents=True, exist_ok=True)

    try:
        # --- 1. Symlink the filterbank file ---
        _safe_symlink(fil_path, out_sub / fil_path.name)

        # --- 2. Symlink injection-params CSV ---
        inj_csv = _find_inj_params_csv(fil_path)
        if inj_csv:
            _safe_symlink(inj_csv, out_sub / inj_csv.name)
        else:
            log.warning(f"No injection-params CSV found for {fil_path.name}")

        # --- 3. Symlink Heimdall candidates ---
        heimdall_cand = _find_heimdall_candidates(fil_path)
        if heimdall_cand:
            _safe_symlink(heimdall_cand, out_sub / heimdall_cand.name)
        else:
            log.warning(f"No Heimdall candidates found for {fil_path.name}")

        # --- 4. Run SND pipeline ---
        output_cand = out_sub / "snd_candidates.cand"
        _update_progress(log_path, lock, key, "running", {"output_dir": str(out_sub)})

        reader = SigprocReader(str(fil_path))
        hdr = reader.header
        instr = _derive_instrument(hdr)
        log.info(
            f"  {fil_path.name}: nchans={hdr.nchans} tsamp={hdr.tsamp*1e3:.3f}ms "
            f"n_samples={hdr.n_samples}"
        )

        # Build DM grid
        dm_grid = heimdall_dm_grid(min_dm=cfg["min_dm"], 
                                   max_dm=cfg["max_dm"], 
                                   dm_tol=cfg["dm_tolerance"], 
                                   instrument=instr)

        log.info(
            f"  {fil_path.name}: DM grid {len(dm_grid)} trials "
            f"[{dm_grid[0]:.1f}, {dm_grid[-1]:.1f}] pc/cm³"
        )

        t0 = time.time()
        power_tracker = PowerTracker() if cfg["energy_per_spike"] > 0 else None

        if cfg["multi_rate"]:
            orchestrator = MultiRateOrchestrator(
                instrument=instr,
                dm_grid=dm_grid,
                scrunch_factors=cfg["scrunch_factors"],
                max_scrunch_factor=cfg["max_scrunch_factor"],
                cluster_size=cfg["cluster_size"],
                branching_factor=cfg["branching_factor"],
                encoder_threshold=cfg["encoder_thr"],
                encode_mode=cfg["encode_mode"],
                graded_cap=cfg["graded_cap"],
                leaf_threshold=cfg["leaf_threshold"],
                internal_threshold=cfg["internal_threshold"],
                detection_threshold=cfg["threshold"],
                boxcar_widths_base=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
                boxcar_smearing_factor=cfg["boxcar_smearing"],
                dm_cluster_radius=16,
                t_cluster_radius=64,
                minimum_members=cfg["minimum_members"],
                binary_noise_floor=cfg["binary_noise_floor"],
                max_spike_occupancy=cfg["max_spike_occupancy"],
                min_boxcar_smearing_factor=cfg["min_smearing_factor"],
                max_boxcar_smearing_factor=cfg["max_smearing_factor"],
                min_pulse_width_samples=cfg["min_pulse_width"],
            )
            candidates = process_filterbank_stream_multirate(
                reader, orchestrator,
                chunk_samples=cfg["chunk_samples"],
                progress=cfg["verbose"],
                channel_flag_sigma=cfg["channel_flag_sigma"],
                channel_flag_window=cfg["channel_flag_window"],
                veto_window_ms=cfg["veto_window_ms"],
                veto_min_dm_span_pc=cfg["veto_min_dm_span"],
                zero_dm_threshold_sigma=cfg["zero_dm_threshold"],
                power_tracker=power_tracker,
            )
        else:
            pipeline_cfg = StreamingPipelineConfig(
                instrument=instr,
                dm_grid=dm_grid,
                chunk_samples=cfg["chunk_samples"],
                encoder_threshold=cfg["encoder_thr"],
                encode_mode=cfg["encode_mode"],
                graded_cap=cfg["graded_cap"],
                leaf_threshold=cfg["leaf_threshold"],
                internal_threshold=cfg["internal_threshold"],
                detection_threshold=cfg["threshold"],
                boxcar_widths_base=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096),
                boxcar_smearing_factor=cfg["boxcar_smearing"],
                cluster_size=cfg["cluster_size"],
                branching_factor=cfg["branching_factor"],
                dm_cluster_radius=16,
                t_cluster_radius=64,
            )
            candidates = process_filterbank_stream(
                reader, pipeline_cfg, progress=cfg["verbose"],
                channel_flag_sigma=cfg["channel_flag_sigma"],
                channel_flag_window=cfg["channel_flag_window"],
                zero_dm_threshold_sigma=cfg["zero_dm_threshold"],
            )
            candidates = temporal_coincidence_veto(
                candidates,
                window_ms=cfg["veto_window_ms"],
                min_dm_span_pc=cfg["veto_min_dm_span"],
            )
        elapsed = time.time() - t0

        write_candidates_cand_format(candidates, str(output_cand))

        power_stats = {}
        if power_tracker is not None:
            model = PowerModel.spinnaker2()
            pdict = power_tracker.to_dict(energy_per_spike_pj=cfg["energy_per_spike"])
            power_stats = {
                "dynamic_mw": round(pdict.get("_total_power_mw", 0.0), 4),
            }
            log.info(f"  {fil_path.name}: " + power_tracker.report(cfg["energy_per_spike"]).strip().splitlines()[-1])

        log.info(
            f"  {fil_path.name}: {len(candidates)} candidates "
            f"in {elapsed:.1f}s → {output_cand.name}"
        )

        _update_progress(log_path, lock, key, "done", {
            "output_dir": str(out_sub),
            "n_candidates": len(candidates),
            "elapsed_s": round(elapsed, 1),
            **power_stats,
        })
        return key, True, None

    except Exception as exc:
        log.error(f"  {fil_path.name} FAILED: {exc}", exc_info=True)
        _update_progress(log_path, lock, key, "failed", {"error": str(exc)})
        return key, False, str(exc)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input_dir",
                        help="Directory containing .fil files and Heimdall run directories")
    parser.add_argument("output_dir",
                        help="Root output directory (one sub-folder per filterbank)")

    # Parallelism
    parser.add_argument("--num-workers", "-j", type=int, default=None,
                        help="Parallel worker processes (default: all CPUs)")
    parser.add_argument("--stagger-seconds", type=float, default=2.0,
                        help="Seconds to delay between successive worker startups "
                             "(task N sleeps N × stagger_seconds before starting). "
                             "Prevents simultaneous RAM spikes when many workers "
                             "build their orchestrators at once. 0 to disable. "
                             "(default: 2.0)")

    # Pipeline parameters (mirror run_pipeline_on_fil.py)
    # Defaults set to the recommended binary operating point from the NC parameter sweep
    # (enc=1.5σ, leaf=2, int=2, floor=0.2, det=7.0, mpw=4, zdm=5.0 → 10/13, 378 FP, 1.75 mW).
    # Pass --leaf-threshold 0 --internal-threshold 0 for float mode (12/13, 244 mW).
    parser.add_argument("--min-dm", type=float, default=10,
                        help="Minimum trial DM in pc/cm³ (default: %(default)s)")
    parser.add_argument("--max-dm", type=float, default=3000.0,
                        help="Maximum trial DM in pc/cm³ (default: %(default)s)")
    parser.add_argument("--dm-tolerance", type=float, default=1.05,
                        help="DM tolerance (as used by Heimdall) (default: %(default)s)")
    parser.add_argument("--threshold", type=float, default=7.0,
                        help="Detection threshold S/N (default: %(default)s)")
    parser.add_argument("--encoder-thr", type=float, default=1.5,
                        help="Encoder threshold sigma (default: %(default)s)")
    parser.add_argument("--chunk-samples", type=int, default=65536,
                        help="Chunk size in samples (default: %(default)s)")
    parser.add_argument("--cluster-size", type=int, default=4,
                        help="SND cluster size (default: %(default)s)")
    parser.add_argument("--branching-factor", type=int, default=8,
                        help="SND branching factor (default: %(default)s)")
    parser.add_argument("--boxcar-smearing", type=float, default=0.1,
                        help="Boxcar DM smearing factor (default: %(default)s)")
    parser.add_argument("--multi-rate", action="store_true",
                        help="Use multi-rate (time-scrunching) orchestrator")
    parser.add_argument("--encode-mode", default="delta",
                        choices=["delta", "iaf", "thermo", "float"],
                        help="Spike encoding strategy: "
                             "'delta' = 1-bit threshold (default, neuromorphic); "
                             "'iaf' = integrate-and-fire; "
                             "'thermo' = thermometer code at (0, 0.25, 0.5, 0.75, 1.0)σ; "
                             "'float' = full z-score (sensitivity ceiling)")
    parser.add_argument("--graded-cap", type=int, default=0, metavar="N",
                        help="Graded tree mode (mode B): each node emits min(sum, N); "
                             "0 = disabled (default). Use 15 for 4-bit graded mode.")
    parser.add_argument("--leaf-threshold", type=int, default=2, metavar="K",
                        help="Binary tree mode (mode A): leaf emits 1 if sum >= K, else 0. "
                             "0 = float/graded mode. Default 2 = recommended binary operating point.")
    parser.add_argument("--internal-threshold", type=int, default=2, metavar="K",
                        help="Binary tree mode (mode A): internal node emits 1 if sum >= K, else 0. "
                             "0 = float/graded mode. Default 2 = recommended binary operating point.")
    parser.add_argument("--scrunch-factors", type=int, nargs="+", default=None,
                        metavar="S",
                        help="Explicit scrunch factors; default: auto-derived")
    parser.add_argument("--max-scrunch-factor", type=int, default=None,
                        metavar="S",
                        help="Cap the auto-derived scrunch factor to this value. "
                             "Bands with S > max_scrunch_factor are merged into a single "
                             "S=max_scrunch_factor band. Use 4 to improve sensitivity for "
                             "narrow high-DM pulses at the cost of extra compute. "
                             "(default: no cap)")
    parser.add_argument("--minimum-members", type=int, default=10,
                        help="Minimum CCL island size (pixels) to report as a candidate. "
                             "Lower values admit narrow high-DM pulses that span only 1-3 "
                             "scrunched time bins; the SNR threshold remains the primary "
                             "false-positive guard. (default: 10)")
    # RFI mitigation
    parser.add_argument("--zero-dm-threshold", type=float, default=5.0,
                        metavar="SIGMA",
                        help="Thresholded zero-DM subtraction at SIGMA scaled-MAD units. "
                             "Only anomalously bright broadband samples are cleaned; wide "
                             "dispersed FRBs are left untouched. Required for detection of "
                             "high-DM wide pulses in binary mode (default: 5.0). Set 0 to disable.")
    parser.add_argument("--channel-flag-sigma", type=float, default=5.0,
                        help="Channel flagging MAD threshold (0 to disable, default 5.0)")
    parser.add_argument("--channel-flag-window", type=int, default=8192,
                        metavar="N",
                        help="Sub-window size in samples for windowed channel flagging "
                             "(default 8192 ≈ 1.1 s at NC).")
    parser.add_argument("--binary-noise-floor", type=float, default=0.2,
                        metavar="F",
                        help="Per-row sigma floor for binary mode matched filter "
                             "(leaf_threshold > 0 or internal_threshold > 0). "
                             "Prevents isolated noise fires from exceeding threshold. "
                             "Ignored in graded/float mode. (default: 0.2)")
    parser.add_argument("--max-spike-occupancy", type=float, default=0.0,
                        metavar="F",
                        help="Maximum allowed per-channel firing rate in [0, 1] before encoding. "
                             "Channels exceeding this fraction are zeroed (narrowband RFI that "
                             "variance flagging misses). 0 = disabled (default). "
                             "Recommended for binary mode: 0.20–0.25.")
    parser.add_argument("--min-smearing-factor", type=float, default=0.0,
                        metavar="F",
                        help="Minimum boxcar width floor as a fraction of intra-channel "
                             "smearing at each DM. 0 = disabled (default). "
                             "Recommended for binary mode: 0.5–1.0.")
    parser.add_argument("--max-smearing-factor", type=float, default=0.0,
                        metavar="F",
                        help="Upper cap on boxcar width as a fraction of total band sweep "
                             "at each DM. Suppresses wide-boxcar RFI artifacts. "
                             "0 = disabled (default).")
    parser.add_argument("--min-pulse-width", type=int, default=4,
                        metavar="N",
                        help="Drop candidates with best-fit boxcar width below N native samples. "
                             "Eliminates single-sample broadband spikes at low DM. "
                             "Default 4 = recommended binary operating point (fewer FPs). "
                             "Set 1 to recover faint low-DM events at the cost of more FPs.")
    parser.add_argument("--veto-window-ms", type=float, default=100.0,
                        help="Temporal coincidence veto window in ms (default 100.0)")
    parser.add_argument("--veto-min-dm-span", type=int, default=500,
                        help="Min DM index span in veto window to trigger (default 500)")

    # Power / resource reporting
    parser.add_argument("--energy-per-spike", type=float, default=10.0,
                        metavar="PJ",
                        help="Energy per spike event in pJ for dynamic power estimation "
                             "(default: 10.0 pJ — SpiNNaker 2 / Loihi 2 lower bound). "
                             "Set 0 to skip per-file fire-rate tracking.")
    parser.add_argument("--gpu-reference", default="heimdall_rtx6000ada",
                        choices=["heimdall_rtx6000ada", "none"],
                        help="GPU reference for power comparison in the resource report. "
                             "(default: heimdall_rtx6000ada)")

    # Run control
    parser.add_argument("--force", action="store_true",
                        help="Reprocess files already marked as done in the progress log")
    parser.add_argument("--retry-failed", action="store_true",
                        help="Retry files that previously failed (default: skip them too)")
    parser.add_argument("--fil-glob", default="*.fil",
                        help="Glob pattern to select filterbank files (default: %(default)s)")
    parser.add_argument("--log-file", default=None,
                        help="Progress JSON log path (default: <output_dir>/progress.json)")
    parser.add_argument("--verbose", action="store_true",
                        help="Per-chunk progress inside workers")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print what would be processed and exit")

    args = parser.parse_args()
    _setup_logging(args.verbose)
    log = logging.getLogger("main")

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    if not input_dir.is_dir():
        log.error(f"Input directory not found: {input_dir}")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    log_path = Path(args.log_file).resolve() if args.log_file else output_dir / PROGRESS_FILE

    # --- Discover fil files ---
    fil_files = sorted(input_dir.glob(args.fil_glob))
    if not fil_files:
        log.error(f"No files matching '{args.fil_glob}' in {input_dir}")
        sys.exit(1)
    log.info(f"Found {len(fil_files)} filterbank file(s) in {input_dir}")

    # --- Apply progress filter ---
    progress = _load_progress(log_path)
    to_process = []
    n_skipped_done = 0
    n_skipped_failed = 0

    for fil in fil_files:
        key = str(fil)
        status = progress.get(key, {}).get("status")
        if status == "done" and not args.force:
            n_skipped_done += 1
            continue
        if status == "failed" and not args.retry_failed and not args.force:
            n_skipped_failed += 1
            continue
        to_process.append(fil)

    if n_skipped_done:
        log.info(f"Skipping {n_skipped_done} completed file(s) (use --force to reprocess)")
    if n_skipped_failed:
        log.info(
            f"Skipping {n_skipped_failed} previously-failed file(s) "
            f"(use --retry-failed or --force to retry)"
        )

    if not to_process:
        log.info("Nothing to process — all files already done.")
        return

    num_workers = args.num_workers or multiprocessing.cpu_count()
    log.info(f"Will process {len(to_process)} file(s) with {num_workers} worker(s)")

    # --- Resource + power summary (once, before batch) ---
    # Build one orchestrator from the first file's instrument to print resource/power
    # numbers. This is constant across all files for the same instrument/config.
    if args.multi_rate and not args.dry_run:
        try:
            _rdr = SigprocReader(str(to_process[0]))
            _instr = _derive_instrument(_rdr.header)
            _dm_grid = heimdall_dm_grid(min_dm=args.min_dm, max_dm=args.max_dm,
                                        dm_tol=args.dm_tolerance, instrument=_instr)
            _orc = MultiRateOrchestrator(
                instrument=_instr, dm_grid=_dm_grid,
                scrunch_factors=args.scrunch_factors,
                max_scrunch_factor=args.max_scrunch_factor,
                cluster_size=args.cluster_size, branching_factor=args.branching_factor,
                encoder_threshold=args.encoder_thr, encode_mode=args.encode_mode,
                graded_cap=args.graded_cap,
                leaf_threshold=args.leaf_threshold, internal_threshold=args.internal_threshold,
                detection_threshold=args.threshold,
                boxcar_widths_base=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
                boxcar_smearing_factor=args.boxcar_smearing,
                dm_cluster_radius=16, t_cluster_radius=64,
                minimum_members=args.minimum_members,
                binary_noise_floor=args.binary_noise_floor,
                max_spike_occupancy=args.max_spike_occupancy,
                min_boxcar_smearing_factor=args.min_smearing_factor,
                max_boxcar_smearing_factor=args.max_smearing_factor,
                min_pulse_width_samples=args.min_pulse_width,
            )
            _orc.resource_summary(verbose=True)
            if args.energy_per_spike > 0:
                _model = PowerModel.spinnaker2()
                _gpu = (GpuReference.heimdall_rtx6000ada_130s()
                        if args.gpu_reference == "heimdall_rtx6000ada" else None)
                _tracker = PowerTracker()
                _orc.register_history_buffers(_tracker)
                # Register neuron stages with zero fire rate so P_stat (leakage + SRAM
                # state access) is included. P_dyn will show 0% here — actual fire
                # rates are measured per-file during processing. Use power_table.py
                # for the authoritative theoretical breakdown including cascade P_dyn.
                _summ = _orc.resource_summary()
                for _b in _summ["bands"]:
                    _S  = _b["scrunch_factor"]
                    _dt = _b["dt_scrunched_ms"]
                    _tracker.record_counts(
                        f"enc (S={_S})", 0, 1, _b["encoder_neurons"], _dt
                    )
                    _tracker.record_counts(
                        f"SND (S={_S})", 0, 1, _b["snd_neurons"], _dt
                    )
                print(_tracker.full_report(_model, gpu_ref=_gpu))
                print("  Note: Fire%=0 above — static (leakage+SRAM) power only;"
                      " run power_table.py for theoretical cascade P_dyn (~0.73 mW binary).")
            del _orc, _rdr
        except Exception as _e:
            log.warning(f"Resource summary failed (non-fatal): {_e}")

    if args.dry_run:
        for fil in to_process:
            inj = _find_inj_params_csv(fil)
            hcand = _find_heimdall_candidates(fil)
            log.info(
                f"  {fil.name}"
                f"  inj={'YES' if inj else 'MISSING'}"
                f"  heimdall={'YES' if hcand else 'MISSING'}"
            )
        return

    # --- Build worker args ---
    pipeline_cfg = {
        "max_dm": args.max_dm,
        "min_dm": args.min_dm,
        "dm_tolerance": args.dm_tolerance,
        "threshold": args.threshold,
        "encoder_thr": args.encoder_thr,
        "chunk_samples": args.chunk_samples,
        "cluster_size": args.cluster_size,
        "branching_factor": args.branching_factor,
        "boxcar_smearing": args.boxcar_smearing,
        "multi_rate": args.multi_rate,
        "encode_mode": args.encode_mode,
        "graded_cap": args.graded_cap,
        "leaf_threshold": args.leaf_threshold,
        "internal_threshold": args.internal_threshold,
        "scrunch_factors": args.scrunch_factors,
        "max_scrunch_factor": args.max_scrunch_factor,
        "minimum_members": args.minimum_members,
        "zero_dm_threshold": args.zero_dm_threshold if args.zero_dm_threshold else None,
        "channel_flag_sigma": args.channel_flag_sigma,
        "channel_flag_window": args.channel_flag_window,
        "binary_noise_floor": args.binary_noise_floor,
        "max_spike_occupancy": args.max_spike_occupancy,
        "min_smearing_factor": args.min_smearing_factor,
        "max_smearing_factor": args.max_smearing_factor,
        "min_pulse_width": args.min_pulse_width,
        "veto_window_ms": args.veto_window_ms,
        "veto_min_dm_span": args.veto_min_dm_span,
        "verbose": args.verbose,
        "stagger_seconds": args.stagger_seconds,
        "num_workers": num_workers,
        "energy_per_spike": args.energy_per_spike,
    }

    manager = multiprocessing.Manager()
    lock = manager.Lock()

    # Mark everything queued before handing off to workers
    for fil in to_process:
        _update_progress(log_path, lock, str(fil), "queued")

    work_items = [
        (str(fil), str(output_dir), str(log_path), lock, pipeline_cfg, i)
        for i, fil in enumerate(to_process)
    ]

    # --- Run ---
    t_batch = time.time()
    n_done = n_failed = 0

    with multiprocessing.Pool(processes=num_workers) as pool:
        for key, ok, err in pool.imap_unordered(_process_one, work_items):
            name = Path(key).name
            n_done += ok
            n_failed += not ok
            finished = n_done + n_failed
            tag = "OK  " if ok else "FAIL"
            log.info(f"[{finished:>{len(str(len(to_process)))}}/"
                     f"{len(to_process)}] {tag} {name}"
                     + (f" — {err}" if err else ""))

    elapsed = time.time() - t_batch
    log.info(
        f"Batch finished: {n_done} succeeded, {n_failed} failed "
        f"in {elapsed:.0f}s ({elapsed/60:.1f} min) — log: {log_path}"
    )

    if n_failed:
        log.info("Re-run with --retry-failed to retry failed files only.")
        sys.exit(1)


if __name__ == "__main__":
    multiprocessing.set_start_method("forkserver", force=True)
    main()
