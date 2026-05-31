"""On-chip neuromorphic power consumption estimation.

Tracks spike fire rates per processing stage (encoder, SND leaf layer,
SND internal tree levels, matched filter) across a full filterbank run
and estimates power from a configurable multi-component energy model.

Dynamic (synaptic) power:
    P_dyn [W] = N × fire_rate × f_S × E_spike_pJ × 1e-12

Static and memory power (fire-rate-independent):
    P_leak [W]  = N × f_S × E_leak_pJ  × 1e-12   (transistor leakage)
    P_sram [W]  = N × f_S × E_sram_pJ  × 1e-12   (neuron-state SRAM r/w)
    P_hist [W]  = W_acc × f_S × E_mem_pJ × 1e-12  (history ring-buffer r/w)

where:
    N        = number of neurons in the stage
    f_S      = 1000 / dt_ms_scrunched   [Hz]
    W_acc    = aggregate ring-buffer accesses per timestep in 16-bit word equivalents
             = (N_syn + N_neu + N_enc) × max(1, B_hist/8) / 2
               N_syn = SND synapses  (one ring-buffer READ  per synapse per timestep)
               N_neu = SND neurons   (one ring-buffer WRITE per neuron  per timestep)
               N_enc = encoder channels (one WRITE per channel per timestep)
               B_hist ∈ {1, 8, 32}  bits per ring-buffer value
    E_*_pJ   = energy constant from PowerModel

Typical values:
    SpiNNaker 2 : spike=10–50 pJ, leak≈0.2 pJ/n/ts, SRAM≈0.5 pJ/n/ts
    Loihi 2     : spike=5–10 pJ,  leak≈0.05 pJ/n/ts, SRAM≈0.1 pJ/n/ts
    DRAM access : ~25 pJ per 16-bit word (LPDDR4)
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class GpuReference:
    """Measured GPU power consumption for comparison with neuromorphic estimates.

    Parameters
    ----------
    label : description of the GPU / software stack (e.g. "RTX 6000 Ada — Heimdall")
    file_duration_s : duration of the processed file in seconds
    runtime_s : wall-clock processing time in seconds (may be < file_duration_s)
    avg_power_w : average GPU draw during the processing run in watts
    peak_power_w : peak GPU draw during the run in watts
    total_wh : total energy consumed during the run in watt-hours
    """
    label: str
    file_duration_s: float
    runtime_s: float
    avg_power_w: float
    peak_power_w: float = 0.0
    total_wh: float = 0.0

    @property
    def speedup(self) -> float:
        """Processing speedup relative to real-time (file_duration / runtime)."""
        return self.file_duration_s / max(self.runtime_s, 1e-9)

    @property
    def realtime_power_w(self) -> float:
        """Effective average power for continuous real-time monitoring.

        GPU finishes faster than real-time; scale by duty cycle so the number
        is directly comparable to neuromorphic power (which runs at 1× real-time).
        """
        return self.avg_power_w / max(self.speedup, 1.0)

    @property
    def energy_per_second_of_data_j(self) -> float:
        """Joules consumed per second of astronomical data processed."""
        return self.total_wh * 3600.0 / max(self.file_duration_s, 1e-9)

    @classmethod
    def heimdall_rtx6000ada_130s(cls) -> "GpuReference":
        """RTX 6000 Ada running Heimdall on a 130 s filterbank file (measured).

        Measurement:  130 s file, 30.45 s runtime, 80.84 W average, 128.45 W peak.
        Total energy: 0.6838 Wh.
        """
        return cls(
            label="RTX 6000 Ada — Heimdall",
            file_duration_s=130.0,
            runtime_s=30.45,
            avg_power_w=80.84,
            peak_power_w=128.45,
            total_wh=0.6838,
        )


@dataclass
class PowerModel:
    """Energy constants for a full neuromorphic on-chip power estimate.

    All values are per-event or per-neuron-timestep in pJ.

    Parameters
    ----------
    energy_spike_pj : pJ per synaptic spike event (dynamic; fire-rate-dependent).
    leakage_pj_per_neuron_per_ts : pJ/neuron/timestep for static transistor leakage.
    state_sram_pj_per_neuron_per_ts : pJ/neuron/timestep for ring-buffer + accumulator
        SRAM read/write (fire-rate-independent; happens every timestep).
    history_dram_pj_per_word : pJ per 16-bit word read from off-chip DRAM (LPDDR4 ~25 pJ).
        Used when total history buffer exceeds on_chip_sram_bytes.
    history_sram_pj_per_word : pJ per 16-bit word read from on-chip SRAM (~0.25 pJ).
        Used when total history buffer fits within on_chip_sram_bytes.
    on_chip_sram_bytes : total on-chip SRAM capacity in bytes.
        If sum(history_buffer_bytes) <= this, use history_sram_pj_per_word instead of
        history_dram_pj_per_word.  SpiNNaker 2: 19 MB (152 cores × 128 KB).
        Loihi 2: 0.96 MB (120 neurocores × 8 KB) — history nearly always overflows.
    """
    energy_spike_pj: float = 10.0
    leakage_pj_per_neuron_per_ts: float = 0.1
    state_sram_pj_per_neuron_per_ts: float = 0.25
    history_dram_pj_per_word: float = 25.0
    history_sram_pj_per_word: float = 0.25
    on_chip_sram_bytes: int = 19 * 1024 * 1024  # SpiNNaker 2 default: 152 × 128 KB

    @classmethod
    def spinnaker2(cls) -> "PowerModel":
        """Conservative SpiNNaker 2 operating point (22 nm FD-SOI, 152 Arm M4F cores)."""
        return cls(
            energy_spike_pj=10.0,
            leakage_pj_per_neuron_per_ts=0.2,
            state_sram_pj_per_neuron_per_ts=0.5,
            history_dram_pj_per_word=25.0,
            history_sram_pj_per_word=0.25,
            on_chip_sram_bytes=19 * 1024 * 1024,
        )

    @classmethod
    def loihi2(cls) -> "PowerModel":
        """Conservative Intel Loihi 2 operating point (Intel 4 process)."""
        return cls(
            energy_spike_pj=5.0,
            leakage_pj_per_neuron_per_ts=0.05,
            state_sram_pj_per_neuron_per_ts=0.1,
            history_dram_pj_per_word=25.0,
            history_sram_pj_per_word=0.1,
            on_chip_sram_bytes=120 * 8 * 1024,  # 120 neurocores × 8 KB
        )

    def __str__(self) -> str:
        return (f"spike={self.energy_spike_pj}pJ  "
                f"leak={self.leakage_pj_per_neuron_per_ts}pJ/n/ts  "
                f"SRAM={self.state_sram_pj_per_neuron_per_ts}pJ/n/ts  "
                f"DRAM={self.history_dram_pj_per_word}pJ/word  "
                f"on-chip={self.on_chip_sram_bytes // (1024*1024)}MB")


@dataclass
class StageFireStats:
    """Accumulated spike statistics for one on-chip processing stage."""
    name: str
    n_neurons: int
    dt_ms: float              # scrunched sample period; determines Hz rate
    total_spikes: int = 0
    total_neuron_timesteps: int = 0

    def accumulate(self, data: np.ndarray) -> None:
        """Add one chunk's activity array (any shape; counts nonzero elements)."""
        self.total_spikes += int(np.count_nonzero(data))
        self.total_neuron_timesteps += int(data.size)

    def accumulate_counts(self, spike_count: int, neuron_timesteps: int) -> None:
        self.total_spikes += spike_count
        self.total_neuron_timesteps += neuron_timesteps

    @property
    def fire_rate(self) -> float:
        """Mean fraction of timesteps each neuron fires (dimensionless)."""
        if self.total_neuron_timesteps == 0:
            return 0.0
        return self.total_spikes / self.total_neuron_timesteps

    @property
    def sample_rate_hz(self) -> float:
        return 1000.0 / max(self.dt_ms, 1e-9)

    @property
    def spikes_per_second(self) -> float:
        return self.fire_rate * self.n_neurons * self.sample_rate_hz

    def power_mw(self, energy_per_spike_pj: float) -> float:
        """Dynamic power in mW: spikes/s × E_pJ × 1e-12 J/pJ × 1e3 mW/W."""
        return self.spikes_per_second * energy_per_spike_pj * 1e-9

    def leakage_mw(self, energy_leakage_pj: float) -> float:
        """Static leakage power in mW: all neurons leak every timestep."""
        return self.n_neurons * self.sample_rate_hz * energy_leakage_pj * 1e-9

    def state_access_mw(self, energy_state_pj: float) -> float:
        """SRAM state-access power in mW: neuron state r/w every timestep."""
        return self.n_neurons * self.sample_rate_hz * energy_state_pj * 1e-9


class PowerTracker:
    """Accumulate and report on-chip spike fire rates and power estimates.

    Usage::

        tracker = PowerTracker()
        candidates = process_filterbank_stream_multirate(
            reader, orchestrator, power_tracker=tracker
        )
        print(tracker.report(energy_per_spike_pj=10.0))
        # or for the full breakdown:
        print(tracker.full_report(PowerModel.spinnaker2()))
    """

    def __init__(self) -> None:
        self._stages: dict[str, StageFireStats] = {}
        # (name, buffer_bytes, rate_hz) — history ring-buffer entries
        self._dram_buffers: list[tuple[str, int, float]] = []

    # ------------------------------------------------------------------
    # Recording

    def _get_or_create(self, name: str, n_neurons: int, dt_ms: float) -> StageFireStats:
        if name not in self._stages:
            self._stages[name] = StageFireStats(
                name=name, n_neurons=n_neurons, dt_ms=dt_ms
            )
        return self._stages[name]

    def record(self, name: str, data: np.ndarray, n_neurons: int, dt_ms: float) -> None:
        """Record spike activity from a numpy array (any shape)."""
        self._get_or_create(name, n_neurons, dt_ms).accumulate(data)

    def record_counts(self, name: str, spike_count: int, neuron_timesteps: int,
                      n_neurons: int, dt_ms: float) -> None:
        """Record pre-computed spike and neuron-timestep counts."""
        self._get_or_create(name, n_neurons, dt_ms).accumulate_counts(
            spike_count, neuron_timesteps
        )

    def record_dram_buffer(
        self,
        name: str,
        buffer_bytes: int,
        dt_ms: float,
        n_synapses: int = 0,
        n_neurons: int = 0,
        n_channels: int = 0,
        output_bits: int = 16,
    ) -> None:
        """Register a history ring-buffer entry (call once per band, idempotent).

        Parameters
        ----------
        name : identifier string (used for deduplication and display)
        buffer_bytes : total ring-buffer size in bytes (used for SRAM/DRAM threshold)
        dt_ms : scrunched sample interval in ms; rate_hz = 1000 / dt_ms
        n_synapses : SND synapses in this band (ring-buffer reads per timestep)
        n_neurons : SND neurons in this band (ring-buffer writes per timestep)
        n_channels : encoder channels (ring-buffer writes per timestep)
        output_bits : bits per ring-buffer value (1=binary, 8=graded, 32=float)

        Whether SRAM or DRAM pricing applies is resolved in full_report() by checking
        sum(buffer_bytes) against PowerModel.on_chip_sram_bytes.
        """
        for existing_name, *_ in self._dram_buffers:
            if existing_name == name:
                return
        rate_hz = 1000.0 / max(dt_ms, 1e-9)
        self._dram_buffers.append(
            (name, buffer_bytes, rate_hz, n_synapses, n_neurons, n_channels, output_bits)
        )

    # ------------------------------------------------------------------
    # Reporting

    def report(self, energy_per_spike_pj: float = 10.0) -> str:
        """Return a formatted per-stage dynamic-power table (backward-compatible).

        energy_per_spike_pj : energy cost per spike event in pJ.
            10 pJ is a conservative lower bound for SpiNNaker 2 / Loihi 2.
        """
        if not self._stages:
            return "  (no power stats recorded)"

        lines = [
            f"\nOn-chip power estimate  (@ {energy_per_spike_pj:.0f} pJ / spike event)",
            f"  {'Stage':<30} {'Neurons':>8} {'Fire rate':>10} {'Rate (Hz)':>10} "
            f"{'Spikes/s':>11} {'Power':>10}",
            "  " + "-" * 85,
        ]
        total_mw = 0.0
        for stage in self._stages.values():
            mw = stage.power_mw(energy_per_spike_pj)
            total_mw += mw
            lines.append(
                f"  {stage.name:<30} {stage.n_neurons:>8,d} {stage.fire_rate:>10.4f} "
                f"{stage.sample_rate_hz:>10.1f} {stage.spikes_per_second:>11.0f} "
                f"{mw:>9.4f} mW"
            )
        lines += [
            "  " + "-" * 85,
            f"  {'TOTAL':<30} {'':>8} {'':>10} {'':>10} {'':>11} {total_mw:>9.4f} mW",
        ]
        return "\n".join(lines)

    def full_report(
        self,
        model: PowerModel,
        gpu_ref: "GpuReference | None" = None,
    ) -> str:
        """Full per-stage power breakdown: dynamic + leakage + SRAM + DRAM.

        model   : PowerModel — energy constants.  Use PowerModel.spinnaker2() or
                  PowerModel.loihi2() for hardware-specific estimates.
        gpu_ref : optional GpuReference for side-by-side GPU comparison.
                  Use GpuReference.heimdall_rtx6000ada_130s() for the measured
                  RTX 6000 Ada / Heimdall data point.
        """
        if not self._stages and not self._dram_buffers:
            return "  (no power stats recorded)"

        W = 36  # stage name column width
        lines = [
            f"\nNeuromorphic on-chip power breakdown",
            f"  Model: {model}",
            "",
            f"  {'Stage':<{W}} {'Neurons':>8} {'Fire%':>7} "
            f"{'Dynamic':>10} {'Leakage':>10} {'SRAM':>10} {'Stage tot':>10}",
            "  " + "-" * (W + 52),
        ]

        total_dyn = total_leak = total_sram = 0.0
        for stage in self._stages.values():
            dyn  = stage.power_mw(model.energy_spike_pj)
            leak = stage.leakage_mw(model.leakage_pj_per_neuron_per_ts)
            sram = stage.state_access_mw(model.state_sram_pj_per_neuron_per_ts)
            tot  = dyn + leak + sram
            total_dyn  += dyn
            total_leak += leak
            total_sram += sram
            lines.append(
                f"  {stage.name:<{W}} {stage.n_neurons:>8,d} {stage.fire_rate*100:>6.3f}% "
                f"{dyn:>9.3f}mW {leak:>9.3f}mW {sram:>9.3f}mW {tot:>9.3f}mW"
            )

        chip_sub = total_dyn + total_leak + total_sram
        lines += [
            "  " + "-" * (W + 52),
            f"  {'On-chip subtotal':<{W}} {'':>8} {'':>7} "
            f"{total_dyn:>9.3f}mW {total_leak:>9.3f}mW {total_sram:>9.3f}mW {chip_sub:>9.3f}mW",
        ]

        total_dram = 0.0
        total_bw_bytes_per_s = 0.0
        if self._dram_buffers:
            total_buf_bytes = sum(buf_bytes for _, buf_bytes, *_ in self._dram_buffers)
            fits_sram = total_buf_bytes <= model.on_chip_sram_bytes
            hist_pj_per_word = (model.history_sram_pj_per_word if fits_sram
                                else model.history_dram_pj_per_word)
            mem_type = "SRAM" if fits_sram else "DRAM"
            lines.append(
                f"\n  History ring-buffer ({mem_type})  "
                f"(@ {hist_pj_per_word:.2f} pJ / 16-bit word;  "
                f"total {total_buf_bytes / (1<<20):.2f} MB  "
                f"{'≤' if fits_sram else '>'} {model.on_chip_sram_bytes // (1<<20)} MB on-chip)"
            )
            for entry in self._dram_buffers:
                bname, buf_bytes, rate_hz = entry[0], entry[1], entry[2]
                n_syn   = entry[3] if len(entry) > 3 else 0
                n_neu   = entry[4] if len(entry) > 4 else 0
                n_chan  = entry[5] if len(entry) > 5 else 0
                out_bits = entry[6] if len(entry) > 6 else 16
                accesses = n_syn + n_neu + n_chan
                if accesses > 0:
                    # Correct access-count model: each synapse = 1 read, each neuron/channel = 1 write
                    access_bytes = max(1, out_bits // 8)
                    words_per_ts = accesses * access_bytes / 2.0   # 16-bit word equivalents
                    bw_bytes_s   = accesses * access_bytes * rate_hz
                    acc_desc     = f"{accesses:,d} acc × {access_bytes}B × {rate_hz:.1f} Hz"
                else:
                    # Fallback for callers that don't pass access counts (backward compat)
                    words_per_ts = buf_bytes // 2
                    bw_bytes_s   = buf_bytes * rate_hz
                    acc_desc     = f"{buf_bytes//2:,d} words × {rate_hz:.1f} Hz  [legacy]"
                hist_mw = words_per_ts * rate_hz * hist_pj_per_word * 1e-9
                total_dram += hist_mw
                total_bw_bytes_per_s += bw_bytes_s
                lines.append(
                    f"    {bname:<{W-2}} {acc_desc}  → {hist_mw:>9.3f} mW"
                )
            lines.append(f"    {mem_type + ' subtotal':<{W+14}} {total_dram:>9.3f} mW")
            if not fits_sram:
                bw_gbs = total_bw_bytes_per_s / 1e9
                bw_cap = 25.6  # SpiNNaker 2 LPDDR4 (4×16-bit @ 3200 MT/s)
                bw_flag = "✅ feasible" if bw_gbs <= bw_cap else f"⚠ EXCEEDS {bw_cap:.1f} GB/s limit"
                lines.append(
                    f"    Aggregate BW: {bw_gbs:.1f} GB/s  (SpiNNaker 2 limit {bw_cap:.1f} GB/s)  {bw_flag}"
                )

        lines += [
            "",
            f"  ARM co-processor (CCL, calibration)  ~100–500 mW  [fixed, not tracked]",
        ]

        grand = chip_sub + total_dram
        lines += [
            "",
            f"  {'GRAND TOTAL  (excl. ARM co-proc)':<{W+14}} {grand:>9.3f} mW  "
            f"({grand/1000:.4f} W)",
            f"  Note: dynamic power is a lower bound; fan-out correction ×B/2 applies "
            f"to SND internal-node spike routing (B = branching factor).",
        ]

        if gpu_ref is not None:
            grand_w = grand / 1000.0
            gpu_rt_w = gpu_ref.realtime_power_w
            ratio = gpu_rt_w / grand_w if grand_w > 0 else float("inf")
            e_neuro = grand_w          # W continuous = J/s per second of data
            e_gpu   = gpu_ref.energy_per_second_of_data_j
            e_ratio = e_gpu / e_neuro if e_neuro > 0 else float("inf")
            lines += [
                "",
                f"  ── GPU comparison: {gpu_ref.label} ──────────────────────────",
                f"    File: {gpu_ref.file_duration_s:.0f} s    "
                f"Runtime: {gpu_ref.runtime_s:.2f} s    "
                f"Speedup: {gpu_ref.speedup:.1f}×",
                f"    GPU draw: {gpu_ref.avg_power_w:.1f} W avg / {gpu_ref.peak_power_w:.1f} W peak    "
                f"Total: {gpu_ref.total_wh:.4f} Wh",
                f"    Effective real-time power (duty-cycle adjusted): {gpu_rt_w:.2f} W",
                f"    Energy per second of data — GPU: {e_gpu:.2f} J/s    "
                f"Neuromorphic: {e_neuro:.4f} J/s",
                f"    Power ratio  GPU / neuromorphic : {ratio:.1f}×  "
                f"(neuromorphic is ~{ratio:.0f}× lower power)",
                f"    Energy ratio GPU / neuromorphic : {e_ratio:.1f}×",
            ]

        return "\n".join(lines)

    def to_dict(self, energy_per_spike_pj: float = 10.0) -> dict:
        """Return per-stage stats and power estimates as a plain dict."""
        result: dict = {}
        total_mw = 0.0
        for name, stage in self._stages.items():
            mw = stage.power_mw(energy_per_spike_pj)
            total_mw += mw
            result[name] = {
                "n_neurons": stage.n_neurons,
                "fire_rate": stage.fire_rate,
                "sample_rate_hz": stage.sample_rate_hz,
                "spikes_per_second": stage.spikes_per_second,
                "power_mw": mw,
            }
        result["_total_power_mw"] = total_mw
        return result
