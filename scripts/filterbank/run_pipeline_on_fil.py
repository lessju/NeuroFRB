"""Run the streaming SND pipeline on a SIGPROC filterbank file.

Usage:
    python scripts/run_pipeline_on_fil.py <input.fil> <output.cand> [options]

Options:
    --max-dm N            Maximum trial DM in pc/cm^3 (default 3000)
    --threshold X         Detection threshold in matched-filter S/N (default 6.0)
    --encoder-thr X       Encoder threshold in sigma (default 1.0)
    --chunk-samples N     Chunk size in samples (default 8 * max_sweep)
    --cluster-size N      SND cluster size (default 4)
    --boxcar-smearing X   DM-scaled MF smearing factor (default 0.1)
    --dm-grid-from-file   Use the DM grid from another .cand file (e.g. Heimdall)
    --print-dm-grid       Print the DM grid used and exit
    --verbose             Print per-chunk progress

The output .cand file follows Heimdall's column schema for direct comparison.

Memory note: chunk_samples must exceed max_sweep_samples (the dispersive sweep
across the band at max_dm). For Northern Cross at max_dm=3000, max_sweep is
roughly 20000 samples = 10 seconds, so chunk_samples must be at least ~25000.
The pipeline will refuse to run with chunks that are too small.
"""

import argparse
import os
import sys
import time
import numpy as np

from neurofrb import (
    Instrument,
    SigprocReader,
    StreamingPipelineConfig,
    process_filterbank_stream,
    write_candidates_cand_format,
    read_candidates_cand_format,
    integer_delta_dm_grid,
    channel_delays_samples,
    MultiRateOrchestrator,
    process_filterbank_stream_multirate,
    PowerTracker,
    PowerModel,
    GpuReference,
)
from neurofrb.instrument import heimdall_dm_grid
from neurofrb.multirate import auto_scrunch_bands, manual_scrunch_bands, temporal_coincidence_veto


def derive_instrument_from_header(header):
    """Build an Instrument from a SigprocHeader."""
    return Instrument(
        n_chan=header.nchans,
        bw_mhz=header.bw_mhz,
        f_centre_mhz=header.f_centre_mhz,
        dt_ms=header.tsamp * 1000.0,
        t_total_ms=header.n_samples * header.tsamp * 1000.0,
    )


def build_dm_grid(args, instr):
    """Determine which DM grid to use."""
    if args.dm_grid_from_file:
        cands = read_candidates_cand_format(args.dm_grid_from_file)
        if not cands:
            raise ValueError(
                f"No candidates in {args.dm_grid_from_file} to derive DM grid from"
            )
        # Extract unique DMs sorted
        dms = sorted({c.dm for c in cands})
        return np.array(dms)
    # return integer_delta_dm_grid(max_dm=args.max_dm, instrument=instr)
    return heimdall_dm_grid(min_dm=args.min_dm, max_dm=args.max_dm, dm_tol=1.05, instrument=instr)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_fil", default=r'C:\Users\aless\Desktop\nc_data\CUT_A_110_inj_13_processed.fil')
    parser.add_argument("--output_cand", default='results/filterbank_run/output_cand')
    parser.add_argument("--min-dm", type=float, default=10.0)
    parser.add_argument("--max-dm", type=float, default=2500.0)
    parser.add_argument("--threshold", type=float, default=10.0)
    parser.add_argument("--encoder-thr", type=float, default=1.0)
    parser.add_argument("--chunk-samples", type=int, default=65536)
    parser.add_argument("--cluster-size", type=int, default=4)
    parser.add_argument("--branching-factor", type=int, default=8)
    parser.add_argument("--boxcar-smearing", type=float, default=0.1)
    parser.add_argument("--dm-grid-from-file", default=None)
    parser.add_argument("--print-dm-grid", action="store_true")
    parser.add_argument("--verbose", default=True, type=bool)
    parser.add_argument("--multi-rate", action="store_true",
                        help="Use multi-rate (time-scrunching) orchestrator")
    parser.add_argument("--encode-mode", default="delta",
                        choices=["delta", "iaf", "thermo", "float"],
                        help="Spike encoding strategy: "
                             "'delta' = 1-bit threshold (default, neuromorphic); "
                             "'iaf' = integrate-and-fire, accumulates sub-threshold signal; "
                             "'thermo' = thermometer code, 5 binary streams at 0–1σ summed; "
                             "'float' = full z-score float (sensitivity ceiling, no power savings)")
    parser.add_argument("--graded-cap", type=int, default=0, metavar="N",
                        help="Graded tree mode (mode B): each SND node emits min(sum, N) as an "
                             "integer count; 0 (default) = disabled. Use 15 for 4-bit graded mode. "
                             "Mutually exclusive with --leaf-threshold/--internal-threshold.")
    parser.add_argument("--leaf-threshold", type=int, default=0, metavar="K",
                        help="Binary tree mode (mode A): each leaf cluster emits 1 "
                             "if the sum of its C channel inputs >= K, else 0. "
                             "0 (default) = disabled. For C=4: K=1 passes any single fired channel.")
    parser.add_argument("--internal-threshold", type=int, default=0, metavar="K",
                        help="Binary tree mode (mode A): each internal node emits 1 "
                             "if its accumulated input sum >= K, else 0. "
                             "0 (default) = disabled. "
                             "For B=8: K=5 strongly suppresses noise cascade while preserving signal.")
    parser.add_argument("--scrunch-factors", type=int, nargs="+", default=None,
                        metavar="S",
                        help="Explicit scrunch factors (powers of 2). "
                             "Default: auto-derived from intra-channel smearing. "
                             "Example: --scrunch-factors 1 4 16")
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
    parser.add_argument("--energy-per-spike", type=float, default=10.0,
                        metavar="PJ",
                        help="Energy per spike event in pJ for power estimation "
                             "(default: 10.0 pJ — SpiNNaker 2 / Loihi 2 lower bound). "
                             "Set to 0 to skip the power report.")
    parser.add_argument("--gpu-reference", default="heimdall_rtx6000ada",
                        choices=["heimdall_rtx6000ada", "none"],
                        help="GPU reference for power comparison in the report. "
                             "'heimdall_rtx6000ada' = measured RTX 6000 Ada / Heimdall on 130s file. "
                             "'none' = skip GPU comparison. (default: heimdall_rtx6000ada)")
    parser.add_argument("--binary-noise-floor", type=float, default=0.15,
                        metavar="F",
                        help="Per-row sigma floor for binary intermediate mode "
                             "(leaf_threshold > 0 or internal_threshold > 0). "
                             "Prevents isolated single-fire noise events from exceeding "
                             "the detection threshold: with F=0.15 a lone fire in a "
                             "W=64 window gives SNR≈0.8 while a real FRB cluster gives "
                             "SNR≈20. Ignored in graded/float mode. (default: 0.15)")
    parser.add_argument("--max-spike-occupancy", type=float, default=0.0,
                        metavar="F",
                        help="Maximum allowed per-channel firing rate in [0, 1] before encoding. "
                             "Channels exceeding this fraction are zeroed (narrowband RFI that "
                             "variance flagging misses). 0 = disabled (default). "
                             "Recommended for binary mode: 0.20–0.25.")
    parser.add_argument("--min-smearing-factor", type=float, default=0.0,
                        metavar="F",
                        help="Minimum boxcar width floor as a fraction of intra-channel "
                             "smearing at each DM. Eliminates implausibly narrow detections "
                             "at high DM (e.g. width=1 at DM=2000 is unphysical). "
                             "0 = disabled (default). Recommended for binary mode: 0.5–1.0.")
    parser.add_argument("--max-smearing-factor", type=float, default=0.0,
                        metavar="F",
                        help="Upper cap on boxcar width as a fraction of total band sweep at "
                             "each DM. Suppresses wide-boxcar RFI artifacts. Only effective "
                             "when smaller than --boxcar-smearing. 0 = disabled (default).")
    parser.add_argument("--min-pulse-width", type=int, default=0,
                        metavar="N",
                        help="Drop candidates whose best-fit boxcar width is below N samples "
                             "(in native time resolution). Eliminates single-sample broadband "
                             "spikes at low DM. 0 = disabled (default). Recommended: 2.")
    # RFI mitigation
    parser.add_argument("--zero-dm-threshold", type=float, default=None,
                        metavar="SIGMA",
                        help="Enable thresholded zero-DM subtraction at SIGMA scaled-MAD "
                             "units above the baseline. Only anomalously bright broadband "
                             "samples are cleaned; quiescent background and wide dispersed "
                             "FRBs are left untouched. Recommended: 5.0.")
    parser.add_argument("--channel-flag-sigma", type=float, default=5.0,
                        help="Channel flagging MAD threshold (0 to disable, default 5.0)")
    parser.add_argument("--channel-flag-window", type=int, default=8192,
                        metavar="N",
                        help="Sub-window size in samples for windowed channel flagging "
                             "(default 8192 ≈ 1.1 s at NC). Smaller values catch shorter "
                             "RFI bursts.")
    parser.add_argument("--veto-window-ms", type=float, default=100.0,
                        help="Temporal coincidence veto window in ms (default 100.0)")
    parser.add_argument("--veto-min-dm-span", type=int, default=500,
                        help="Min DM index span in veto window to trigger (default 500)")
    args = parser.parse_args()

    if not os.path.exists(args.input_fil):
        print(f"Input file not found: {args.input_fil}", file=sys.stderr)
        sys.exit(1)

    print(f"Opening {args.input_fil}...")
    reader = SigprocReader(args.input_fil)
    hdr = reader.header
    print(f"  nchans={hdr.nchans}, nbits={hdr.nbits}, tsamp={hdr.tsamp*1000:.3f}ms")
    print(f"  fch1={hdr.fch1}, foff={hdr.foff}, bw={hdr.bw_mhz}MHz")
    print(f"  f_top={hdr.f_top_mhz:.2f}, f_bot={hdr.f_bot_mhz:.2f} MHz")
    print(f"  n_samples={hdr.n_samples} ({hdr.n_samples * hdr.tsamp:.2f}s)")

    instr = derive_instrument_from_header(hdr)
    dm_grid = build_dm_grid(args, instr)
    print(f"  DM grid: {len(dm_grid)} trials, "
            f"DM range [{dm_grid[0]:.2f}, {dm_grid[-1]:.2f}]")

    if args.print_dm_grid:
        for d in dm_grid:
            print(f"{d:.6f}")
        sys.exit(0)

    delays = channel_delays_samples(float(dm_grid.max()), instr)
    max_sweep = int(delays.max() - delays.min())
    print(f"  Max dispersive sweep at max DM: {max_sweep} samples "
            f"({max_sweep * instr.dt_ms / 1000:.2f}s)")

    # Set chunk size if not specified. The chunk must be substantially larger
    # than the max sweep so each chunk contributes meaningful unique samples.
    # Default: 8x max sweep, with a safety floor of 8000.
    if args.chunk_samples is None:
        args.chunk_samples = max(8 * (max_sweep + 100), 8000)
    print(f"  Chunk size: {args.chunk_samples} samples "
            f"({args.chunk_samples * instr.dt_ms / 1000:.2f}s); "
            f"unique stride per chunk: "
            f"{args.chunk_samples - max_sweep - 100} samples")

    power_tracker = PowerTracker() if args.energy_per_spike > 0 else None

    t0 = time.time()
    if args.multi_rate:
        print(f"  Building multi-rate orchestrator "
              f"(scrunch_factors={args.scrunch_factors or 'auto'}, "
              f"cluster_size={args.cluster_size}, "
              f"branching_factor={args.branching_factor})...")
        orchestrator = MultiRateOrchestrator(
            instrument=instr,
            dm_grid=dm_grid,
            scrunch_factors=args.scrunch_factors,
            max_scrunch_factor=args.max_scrunch_factor,
            cluster_size=args.cluster_size,
            branching_factor=args.branching_factor,
            encoder_threshold=args.encoder_thr,
            encode_mode=args.encode_mode,
            leaf_threshold=args.leaf_threshold,
            internal_threshold=args.internal_threshold,
            graded_cap=args.graded_cap,
            detection_threshold=args.threshold,
            boxcar_widths_base=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
            boxcar_smearing_factor=args.boxcar_smearing,
            dm_cluster_radius=16,
            t_cluster_radius=64,
            minimum_members=args.minimum_members,
            binary_noise_floor=args.binary_noise_floor,
            max_spike_occupancy=args.max_spike_occupancy,
            min_boxcar_smearing_factor=args.min_smearing_factor,
            max_boxcar_smearing_factor=args.max_smearing_factor,
            min_pulse_width_samples=args.min_pulse_width,
        )
        orchestrator.resource_summary(verbose=True)
        print(f"  Built in {time.time()-t0:.1f}s")

        t0 = time.time()
        candidates = process_filterbank_stream_multirate(
            reader, orchestrator,
            chunk_samples=args.chunk_samples if args.chunk_samples else None,
            progress=args.verbose,
            channel_flag_sigma=args.channel_flag_sigma,
            channel_flag_window=args.channel_flag_window,
            veto_window_ms=args.veto_window_ms,
            veto_min_dm_span_pc=args.veto_min_dm_span,
            zero_dm_threshold_sigma=args.zero_dm_threshold,
            power_tracker=power_tracker,
        )
    else:
        print(f"  Building SND plan (cluster size {args.cluster_size}, "
              f"branching factor {args.branching_factor})...")
        config = StreamingPipelineConfig(
            instrument=instr,
            dm_grid=dm_grid,
            chunk_samples=args.chunk_samples,
            encoder_threshold=args.encoder_thr,
            encode_mode=args.encode_mode,
            leaf_threshold=args.leaf_threshold,
            internal_threshold=args.internal_threshold,
            graded_cap=args.graded_cap,
            detection_threshold=args.threshold,
            boxcar_widths_base=(1, 2, 4, 8),
            boxcar_smearing_factor=args.boxcar_smearing,
            cluster_size=args.cluster_size,
            branching_factor=args.branching_factor,
            dm_cluster_radius=16,
            t_cluster_radius=64,
        )
        print(f"  SND plan: {config.snd_plan.total_neurons()} neurons, "
              f"{config.snd_plan.total_synapses()} synapses "
              f"(built in {time.time()-t0:.1f}s)")

        t0 = time.time()
        candidates = process_filterbank_stream(
            reader, config, progress=args.verbose,
            channel_flag_sigma=args.channel_flag_sigma,
            channel_flag_window=args.channel_flag_window,
            zero_dm_threshold_sigma=args.zero_dm_threshold,
            power_tracker=power_tracker,
        )
        candidates = temporal_coincidence_veto(
            candidates,
            window_ms=args.veto_window_ms,
            min_dm_span_pc=args.veto_min_dm_span,
        )
    elapsed = time.time() - t0
    print(f"\nFound {len(candidates)} candidates in {elapsed:.1f}s")

    if power_tracker is not None:
        model = PowerModel(energy_spike_pj=args.energy_per_spike)
        gpu_ref = (GpuReference.heimdall_rtx6000ada_130s()
                   if args.gpu_reference == "heimdall_rtx6000ada" else None)
        print(power_tracker.full_report(model, gpu_ref=gpu_ref))

    write_candidates_cand_format(candidates, args.output_cand)
    print(f"Wrote candidates to {args.output_cand}")

    if candidates:
        snrs = sorted([c.snr for c in candidates], reverse=True)
        print(f"  Top S/N values: {[f'{s:.1f}' for s in snrs[:5]]}")
        print(f"  Median S/N: {np.median(snrs):.1f}")


if __name__ == "__main__":
    main()
