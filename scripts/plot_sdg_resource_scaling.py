"""Plot SDG resource scaling over channel and DM-grid sizes.

This is a count-only version of SDGPlan.total_neurons/total_synapses for the
balanced cluster_size=4 topology. It counts unique integer delay patterns per
tree node, matching the current SDG resource model without materialising the
runtime plan objects for every large configuration.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from neurofrb_sdg import Instrument, make_uniform_dm_grid


CHANNELS = [256, 512, 1024, 2048, 4096]
DMS = [1000, 2000, 4000, 8000, 16000]
DM_MAX = 2000.0
CLUSTER_SIZE = 4


def unique_rows_count(a: np.ndarray) -> int:
    """Count unique rows in a 2D int32 array."""
    a = np.ascontiguousarray(a, dtype=np.int32)
    row_view = a.view(np.dtype((np.void, a.dtype.itemsize * a.shape[1])))
    return int(np.unique(row_view).size)


def sdg_resource_counts(instr: Instrument, n_dms: int) -> tuple[int, int]:
    """Return (neurons, synapses) for the current SDG counting model."""
    if instr.n_chan % CLUSTER_SIZE != 0:
        raise ValueError("n_chan must be divisible by cluster size")

    dm_grid = make_uniform_dm_grid(DM_MAX, n_dms).astype(np.float64)
    freqs = instr.channel_centre_freqs().astype(np.float64)
    coeff = 4.148808e6 * (1.0 / freqs**2 - 1.0 / instr.f_top_mhz**2) / instr.dt_ms
    delays = np.rint(dm_grid[:, None] * coeff[None, :]).astype(np.int32)
    delays -= delays[:, 0:1]

    neurons = 0
    synapses = 0
    span = CLUSTER_SIZE
    first_level = True
    while span <= instr.n_chan:
        level_neurons = 0
        for start in range(0, instr.n_chan, span):
            end = start + span
            patterns = delays[:, start:end] - delays[:, start : start + 1]
            level_neurons += unique_rows_count(patterns)
        neurons += level_neurons
        synapses += (span if first_level else 2) * level_neurons
        first_level = False
        span *= 2

    return neurons, synapses


def main() -> None:
    out_dir = Path("results/sdg_scaling")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "sdg_resource_scaling.csv"
    png_path = out_dir / "sdg_resource_scaling.png"

    rows = []
    for n_chan in CHANNELS:
        instr = Instrument(
            f_centre_mhz=1382.0000005,
            bw_mhz=400.0,
            n_chan=n_chan,
            dt_ms=0.064,
        )
        for n_dms in DMS:
            neurons, synapses = sdg_resource_counts(instr, n_dms)
            rows.append(
                {
                    "n_chan": n_chan,
                    "n_dms": n_dms,
                    "dm_max": DM_MAX,
                    "cluster_size": CLUSTER_SIZE,
                    "neurons": neurons,
                    "synapses": synapses,
                }
            )
            print(f"{n_chan:5d} ch, {n_dms:5d} DMs -> {neurons:10d} neurons, {synapses:10d} synapses")

    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
    colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(DMS)))
    for n_dms, color in zip(DMS, colors):
        xs = np.array(CHANNELS)
        ys_neurons = np.array([r["neurons"] for r in rows if r["n_dms"] == n_dms])
        ys_synapses = np.array([r["synapses"] for r in rows if r["n_dms"] == n_dms])
        label = f"{n_dms:,} DMs"
        axes[0].plot(xs, ys_neurons, marker="o", linewidth=2, color=color, label=label)
        axes[1].plot(xs, ys_synapses, marker="o", linewidth=2, color=color, label=label)

    for ax, title, ylabel in [
        (axes[0], "SDG Neuron Count", "neurons"),
        (axes[1], "SDG Synapse Count", "synapses"),
    ]:
        ax.set_title(title)
        ax.set_xlabel("input channels")
        ax.set_ylabel(ylabel)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(CHANNELS)
        ax.set_xticklabels([f"{x:,}" for x in CHANNELS])
        ax.grid(True, which="both", alpha=0.25)

    axes[1].legend(title="DM trials", loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.suptitle(
        "SDG resource scaling, cluster_size=4, uniform DM grid 0..2000, "
        "fcentre=1382 MHz, BW=400 MHz, dt=64 us"
    )
    fig.tight_layout()
    fig.savefig(png_path, dpi=180)
    print(f"Wrote {png_path}")
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
