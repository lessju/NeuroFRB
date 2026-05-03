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

from neurofrb_sdg import (
    Instrument,
    SigprocReader,
    StreamingPipelineConfig,
    process_filterbank_stream,
    write_candidates_cand_format,
    read_candidates_cand_format,
    integer_delta_dm_grid,
    channel_delays_samples,
)
from neurofrb_sdg.instrument import heimdall_dm_grid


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
    return heimdall_dm_grid(max_dm=args.max_dm, dm_tol=1.1, instrument=instr)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_fil", default=r'C:\Users\aless\Desktop\CUT_A_110_inj_13_processed.fil')
    parser.add_argument("--output_cand_dm_1000", default='results/filterbank_run/output_cand_dm_1000')
    parser.add_argument("--max-dm", type=float, default=3000.0)
    parser.add_argument("--threshold", type=float, default=10.0)
    parser.add_argument("--encoder-thr", type=float, default=1.0)
    parser.add_argument("--chunk-samples", type=int, default=131072)
    parser.add_argument("--cluster-size", type=int, default=4)
    parser.add_argument("--branching-factor", type=int, default=8)
    parser.add_argument("--boxcar-smearing", type=float, default=0.1)
    parser.add_argument("--dm-grid-from-file", default=None)
    parser.add_argument("--print-dm-grid", action="store_true")
    parser.add_argument("--verbose", default=True, type=bool) #, action="store_true")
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

    print(f"  Building SDG plan (cluster size {args.cluster_size}, branching factor {args.branching_factor})...")
    t0 = time.time()
    config = StreamingPipelineConfig(
        instrument=instr,
        dm_grid=dm_grid,
        chunk_samples=args.chunk_samples,
        encoder_threshold=args.encoder_thr,
        detection_threshold=args.threshold,
        boxcar_widths_base=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
        boxcar_smearing_factor=args.boxcar_smearing,
        cluster_size=args.cluster_size,
        branching_factor=args.branching_factor,
        dm_cluster_radius=128,
        t_cluster_radius=2048
    )
    print(f"  SDG plan: {config.sdg_plan.total_neurons()} neurons, "
            f"{config.sdg_plan.total_synapses()} synapses "
            f"(built in {time.time()-t0:.1f}s)")

    t0 = time.time()
    candidates = process_filterbank_stream(reader, config, progress=args.verbose)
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
