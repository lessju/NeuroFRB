"""Run the streaming SDG pipeline on a SIGPROC filterbank file.

Usage:
    python scripts/run_pipeline_on_fil.py <input.fil> <output.cand> [options]

Options:
    --max-dm N            Maximum trial DM in pc/cm^3 (default 3000)
    --threshold X         Detection threshold in matched-filter S/N (default 6.0)
    --encoder-thr X       Encoder threshold in sigma (default 1.0)
    --chunk-samples N     Chunk size in samples (default 8 * max_sweep)
    --cluster-size N      SDG cluster size (default 4)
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
    # RFI mitigation
    parser.add_argument("--zero-dm", action="store_true",
                        help="Enable full zero-DM subtraction (unconditionally removes "
                             "mean-across-channels at every sample; attenuates wide low-DM FRBs)")
    parser.add_argument("--zero-dm-threshold", type=float, default=None,
                        metavar="SIGMA",
                        help="Enable thresholded zero-DM subtraction at SIGMA scaled-MAD "
                             "units above the baseline. Only anomalously bright broadband "
                             "samples are cleaned; quiescent background and wide dispersed "
                             "FRBs are left untouched. Recommended: 3.0. "
                             "Mutually exclusive with --zero-dm.")
    parser.add_argument("--channel-flag-sigma", type=float, default=5.0,
                        help="Channel flagging MAD threshold (0 to disable, default 5.0)")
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
            detection_threshold=args.threshold,
            boxcar_widths_base=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
            boxcar_smearing_factor=args.boxcar_smearing,
            dm_cluster_radius=16,
            t_cluster_radius=64,
            minimum_members=args.minimum_members,
        )
        orchestrator.resource_summary(verbose=True)
        print(f"  Built in {time.time()-t0:.1f}s")

        t0 = time.time()
        zero_dm_active = args.zero_dm or (args.zero_dm_threshold is not None)
        candidates = process_filterbank_stream_multirate(
            reader, orchestrator,
            chunk_samples=args.chunk_samples if args.chunk_samples else None,
            progress=args.verbose,
            zero_dm=zero_dm_active,
            channel_flag_sigma=args.channel_flag_sigma,
            veto_window_ms=args.veto_window_ms,
            veto_min_dm_index_span=args.veto_min_dm_span,
            zero_dm_threshold_sigma=args.zero_dm_threshold,
        )
    else:
        print(f"  Building SDG plan (cluster size {args.cluster_size}, "
              f"branching factor {args.branching_factor})...")
        config = StreamingPipelineConfig(
            instrument=instr,
            dm_grid=dm_grid,
            chunk_samples=args.chunk_samples,
            encoder_threshold=args.encoder_thr,
            encode_mode=args.encode_mode,
            detection_threshold=args.threshold,
            boxcar_widths_base=(1, 2, 4, 8),
            boxcar_smearing_factor=args.boxcar_smearing,
            cluster_size=args.cluster_size,
            branching_factor=args.branching_factor,
            dm_cluster_radius=16,
            t_cluster_radius=64,
        )
        print(f"  SDG plan: {config.sdg_plan.total_neurons()} neurons, "
              f"{config.sdg_plan.total_synapses()} synapses "
              f"(built in {time.time()-t0:.1f}s)")

        t0 = time.time()
        zero_dm_active = args.zero_dm or (args.zero_dm_threshold is not None)
        candidates = process_filterbank_stream(
            reader, config, progress=args.verbose,
            zero_dm=zero_dm_active,
            channel_flag_sigma=args.channel_flag_sigma,
            zero_dm_threshold_sigma=args.zero_dm_threshold,
        )
        candidates = temporal_coincidence_veto(
            candidates,
            window_ms=args.veto_window_ms,
            min_dm_index_span=args.veto_min_dm_span,
        )
    elapsed = time.time() - t0
    print(f"\nFound {len(candidates)} candidates in {elapsed:.1f}s")

    write_candidates_cand_format(candidates, args.output_cand)
    print(f"Wrote candidates to {args.output_cand}")

    if candidates:
        snrs = sorted([c.snr for c in candidates], reverse=True)
        print(f"  Top S/N values: {[f'{s:.1f}' for s in snrs[:5]]}")
        print(f"  Median S/N: {np.median(snrs):.1f}")


if __name__ == "__main__":
    main()
