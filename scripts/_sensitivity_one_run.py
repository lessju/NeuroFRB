"""Single-(method, S/N, realisation) runner used by run_sensitivity_sweep.py.

Args: method snr seed_signal seed_noise n_chan t_total_ms max_dm

Prints one line: peak_at_target noise_floor significance
"""

import sys
import numpy as np

from neurofrb_sdg import (
    Instrument,
    make_filterbank,
    delta_encode,
    integer_delta_dm_grid,
    detection_significance,
    TaylorPlan,
    run_taylor,
    FDMTPlan,
    run_fdmt,
    SDGPlan,
    run_sdg,
)

DM_INJECT = 50.0
T0_MS = 100.0
WIDTH_MS = 2.0


def run_one(method, snr, seed_s, seed_n, n_chan, t_total_ms, max_dm):
    instr = Instrument(n_chan=n_chan, t_total_ms=t_total_ms)
    spec_signal = make_filterbank(
        instr, include_frb=True, dm_true=DM_INJECT, snr=snr,
        t0_ms=T0_MS, width_ms=WIDTH_MS, seed=seed_s,
    )
    spec_noise = make_filterbank(instr, include_frb=False, seed=seed_n)
    spikes_signal = delta_encode(spec_signal, threshold=1.0)
    spikes_noise = delta_encode(spec_noise, threshold=1.0)

    target_t_idx = int(T0_MS / instr.dt_ms)

    if method == "taylor":
        dm_grid = integer_delta_dm_grid(max_dm=max_dm, instrument=instr)
        plan = TaylorPlan(instr, dm_grid)
        signal_plane = run_taylor(spikes_signal, plan)
        noise_plane = run_taylor(spikes_noise, plan)
        target_dm_idx = int(np.argmin(np.abs(dm_grid - DM_INJECT)))

    elif method.startswith("fdmt_"):
        plan = FDMTPlan(instr, max_dm=max_dm)
        init_mode = method.split("_", 1)[1]  # "cumsum" or "no_smear"
        signal_plane = run_fdmt(spikes_signal, plan, init_mode=init_mode)
        noise_plane = run_fdmt(spikes_noise, plan, init_mode=init_mode)
        dm_grid = plan.root_dm_grid()
        target_dm_idx = int(np.argmin(np.abs(dm_grid - DM_INJECT)))

    elif method == "sdg":
        dm_grid = integer_delta_dm_grid(max_dm=max_dm, instrument=instr)
        plan = SDGPlan(instr, dm_grid)
        signal_plane = run_sdg(spikes_signal, plan)
        noise_plane = run_sdg(spikes_noise, plan)
        target_dm_idx = int(np.argmin(np.abs(dm_grid - DM_INJECT)))

    else:
        raise ValueError(f"Unknown method: {method}")

    result = detection_significance(
        signal_plane, noise_plane, target_dm_idx, target_t_idx,
        dm_window=10, t_window=20,
    )
    return result["peak_at_target"], result["global_noise_max"], result["significance"]


if __name__ == "__main__":
    if len(sys.argv) != 8:
        print("Usage: _sensitivity_one_run.py method snr seed_s seed_n n_chan t_total_ms max_dm", file=sys.stderr)
        sys.exit(1)
    method = sys.argv[1]
    snr = float(sys.argv[2])
    seed_s = int(sys.argv[3])
    seed_n = int(sys.argv[4])
    n_chan = int(sys.argv[5])
    t_total_ms = float(sys.argv[6])
    max_dm = float(sys.argv[7])
    peak, noise, sig = run_one(method, snr, seed_s, seed_n, n_chan, t_total_ms, max_dm)
    print(f"{peak:.4f} {noise:.4f} {sig:.4f}")
