"""Basic demo: build all four algorithms, run on injected FRB, compare outputs.

Prints architectural metrics and detection results, saves a comparison plot.

Run from the package root:
    python scripts/run_demo.py
"""

import time
import numpy as np
import matplotlib.pyplot as plt

from neurofrb_sdg import (
    Instrument,
    make_filterbank,
    delta_encode,
    integer_delta_dm_grid,
    direct_dedisperse_grid,
    detection_significance,
    TaylorPlan,
    run_taylor,
    FDMTPlan,
    run_fdmt,
    SDGPlan,
    run_sdg,
)


def main():
    instr = Instrument(n_chan=512, t_total_ms=600.0)
    dm_grid = integer_delta_dm_grid(max_dm=300.0, instrument=instr)

    DM_TRUE = 50.0
    SNR = 60.0
    T0_MS = 100.0

    print(f"Instrument: {instr.n_chan} chan, {instr.bw_mhz} MHz around {instr.f_centre_mhz} MHz")
    print(f"Time: {instr.n_samples} samples @ {instr.dt_ms} ms = {instr.t_total_ms} ms total")
    print(f"DM grid: {len(dm_grid)} trials, 0 to {dm_grid[-1]:.1f} pc/cm^3")
    print(f"Injection: DM={DM_TRUE}, S/N={SNR}, t0={T0_MS}ms\n")

    spec_signal = make_filterbank(
        instr, include_frb=True, dm_true=DM_TRUE, snr=SNR, t0_ms=T0_MS, seed=42
    )
    spec_noise = make_filterbank(instr, include_frb=False, seed=11)
    spikes_signal = delta_encode(spec_signal, threshold=1.0)
    spikes_noise = delta_encode(spec_noise, threshold=1.0)
    print(f"Signal spike rate: {spikes_signal.mean():.4f}")
    print(f"Noise  spike rate: {spikes_noise.mean():.4f}\n")

    # Build plans
    print("Building plans...")
    t0 = time.time()
    taylor = TaylorPlan(instr, dm_grid)
    print(f"  Taylor: {taylor.total_neurons():>7d} neurons, {taylor.total_synapses():>7d} synapses ({time.time()-t0:.1f}s)")
    t0 = time.time()
    fdmt = FDMTPlan(instr, max_dm=300.0)
    print(f"  FDMT:   {fdmt.total_neurons():>7d} neurons, {fdmt.total_synapses():>7d} synapses ({time.time()-t0:.1f}s)")
    t0 = time.time()
    sdg = SDGPlan(instr, dm_grid)
    print(f"  SDG:    {sdg.total_neurons():>7d} neurons, {sdg.total_synapses():>7d} synapses ({time.time()-t0:.1f}s)")
    print()

    # Run all and time
    print("Running...")
    t0 = time.time()
    taylor_signal = run_taylor(spikes_signal, taylor)
    taylor_noise = run_taylor(spikes_noise, taylor)
    print(f"  Taylor x 2: {time.time()-t0:.1f}s, output shape {taylor_signal.shape}")

    t0 = time.time()
    fdmt_cs_signal = run_fdmt(spikes_signal, fdmt, init_mode="cumsum")
    fdmt_cs_noise = run_fdmt(spikes_noise, fdmt, init_mode="cumsum")
    print(f"  FDMT cumsum x 2: {time.time()-t0:.1f}s")

    t0 = time.time()
    fdmt_ns_signal = run_fdmt(spikes_signal, fdmt, init_mode="no_smear")
    fdmt_ns_noise = run_fdmt(spikes_noise, fdmt, init_mode="no_smear")
    print(f"  FDMT no_smear x 2: {time.time()-t0:.1f}s")

    t0 = time.time()
    sdg_signal = run_sdg(spikes_signal, sdg)
    sdg_noise = run_sdg(spikes_noise, sdg)
    print(f"  SDG x 2: {time.time()-t0:.1f}s\n")

    # Detection significance with FAIR matched filter
    target_dm_idx = int(np.argmin(np.abs(dm_grid - DM_TRUE)))
    target_t_idx = int(T0_MS / instr.dt_ms)
    fdmt_dm_grid = fdmt.root_dm_grid()
    target_dm_idx_fdmt = int(np.argmin(np.abs(fdmt_dm_grid - DM_TRUE)))

    print("Detection results (fair matched filter, global noise sigma):")
    print(f"  {'method':<20} {'peak S/N':>10} {'noise floor':>13} {'sig.':>7}")
    for name, signal, noise, idx in [
        ("Taylor", taylor_signal, taylor_noise, target_dm_idx),
        ("FDMT cumsum", fdmt_cs_signal, fdmt_cs_noise, target_dm_idx_fdmt),
        ("FDMT no_smear", fdmt_ns_signal, fdmt_ns_noise, target_dm_idx_fdmt),
        ("SDG", sdg_signal, sdg_noise, target_dm_idx),
    ]:
        result = detection_significance(signal, noise, idx, target_t_idx)
        print(
            f"  {name:<20} {result['peak_at_target']:>10.2f} "
            f"{result['global_noise_max']:>13.2f} {result['significance']:>7.2f}x"
        )

    # Plot matched-filtered DM-time planes side by side. We plot the
    # matched-filter response (in S/N units) rather than the raw DM-time plane,
    # because the matched filter is what concentrates pulse energy into a
    # detectable peak. Plotting the raw plane shows mostly noise.
    print("\nPlotting...")
    from neurofrb_sdg.reference import boxcar_matched_filter, measure_noise_sigma

    def mf(plane, noise_plane):
        sigma = measure_noise_sigma(noise_plane)
        return boxcar_matched_filter(plane, widths=(1, 2, 4, 8), noise_sigma=sigma)

    taylor_mf = mf(taylor_signal, taylor_noise)
    fdmt_ns_mf = mf(fdmt_ns_signal, fdmt_ns_noise)
    sdg_mf = mf(sdg_signal, sdg_noise)
    fdmt_cs_mf = mf(fdmt_cs_signal, fdmt_cs_noise)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    extent_taylor = [0, taylor_signal.shape[1] * instr.dt_ms, dm_grid[0], dm_grid[-1]]
    extent_fdmt = [0, fdmt_cs_signal.shape[1] * instr.dt_ms, fdmt_dm_grid[0], fdmt_dm_grid[-1]]

    for ax, plane, name, extent in [
        (axes[0, 0], taylor_mf, "Taylor tree (matched filter)", extent_taylor),
        (axes[0, 1], fdmt_ns_mf, "FDMT no_smear (matched filter)", extent_fdmt),
        (axes[1, 0], sdg_mf, "SDG (matched filter)", extent_taylor),
        (axes[1, 1], fdmt_cs_mf, "FDMT cumsum (matched filter)", extent_fdmt),
    ]:
        finite = plane[np.isfinite(plane)]
        if len(finite) == 0:
            continue
        # Range is in S/N units; show -3 to peak for clear contrast
        vmax = float(np.percentile(finite, 99.99))
        vmin = -3.0
        ax.imshow(
            np.where(np.isfinite(plane), plane, np.nan),
            aspect="auto", origin="lower", extent=extent, cmap="inferno",
            vmin=vmin, vmax=vmax,
        )
        ax.axhline(DM_TRUE, color="cyan", linestyle="--", linewidth=0.5, alpha=0.7)
        ax.set_title(f"{name} (signal, injected DM={DM_TRUE}, S/N={SNR})")
        ax.set_ylabel("Trial DM (pc cm^-3)")
        ax.set_xlabel("Time (ms)")

    plt.tight_layout()
    plt.savefig("demo_dm_time_planes.png", dpi=110)
    print("Saved demo_dm_time_planes.png")


if __name__ == "__main__":
    main()
