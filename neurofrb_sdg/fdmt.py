"""FDMT (Zackay & Ofek 2017) as a streaming spike-based computation.

Provides both the standard cumulative-sum initialisation (which we will show
is suboptimal for spike inputs) and a "no-smear" initialisation that does not
distribute single spikes across multiple delta rows.

Use init_mode='cumsum' for the textbook FDMT, or 'no_smear' for the
SNN-appropriate variant. Algorithm structure is identical from iteration 1
onwards in both cases.
"""

from dataclasses import dataclass, field
import numpy as np
from .instrument import Instrument, dispersive_delay_samples_subband, K_DM


@dataclass
class FDMTPlan:
    """Pre-computed combination rules for every iteration of FDMT.

    Attributes:
        instrument: hardware/instrument config
        max_dm: highest DM to be searched
        n_iter: number of iterations = log2(n_chan)
        iter_n_delta: list of lists; iter_n_delta[i][s] = number of delta values
                      for sub-band s at iteration i
        iter_plans: list of lists of dicts; iter_plans[i][s] is a dict
                    {output_delta -> (delta_L, delta_R, t_shift, sub_L, sub_R)}
                    encoding how to compute that output's slab from children
    """
    instrument: Instrument
    max_dm: float
    n_iter: int = field(init=False)
    iter_n_delta: list = field(init=False, default_factory=list)
    iter_plans: list = field(init=False, default_factory=list)
    iter_subband_chans: list = field(init=False, default_factory=list)

    def __post_init__(self):
        n_chan = self.instrument.n_chan
        assert n_chan & (n_chan - 1) == 0, "n_chan must be a power of 2"
        self.n_iter = int(np.log2(n_chan))
        self._build()

    def _build(self):
        instr = self.instrument
        n_chan = instr.n_chan

        # Iteration 0: each channel as a 1-channel sub-band. Delta range comes
        # from the maximum intra-channel dispersion at max_dm.
        plan_0 = []
        n_delta_0 = []
        subbands_0 = []
        for c in range(n_chan):
            f_top = instr.channel_freq_top(c)
            f_bot = instr.channel_freq_bot(c)
            delta_max = int(round(K_DM * self.max_dm * (1.0 / f_bot**2 - 1.0 / f_top**2) / instr.dt_ms))
            n_delta = delta_max + 1
            plan_0.append({d: None for d in range(n_delta)})
            n_delta_0.append(n_delta)
            subbands_0.append((c, c))
        self.iter_plans.append(plan_0)
        self.iter_n_delta.append(n_delta_0)
        self.iter_subband_chans.append(subbands_0)

        # Iterations 1..n_iter
        for i in range(1, self.n_iter + 1):
            n_subbands = n_chan // (2**i)
            width = 2**i
            plan_i = []
            n_delta_i = []
            subbands_i = []
            for s in range(n_subbands):
                c_top = s * width
                c_bot = c_top + width - 1
                delta_max = dispersive_delay_samples_subband(self.max_dm, c_top, c_bot, instr)
                n_delta = delta_max + 1
                subbands_i.append((c_top, c_bot))
                n_delta_i.append(n_delta)

                sub_L_idx = 2 * s
                sub_R_idx = 2 * s + 1
                f_top_L = instr.channel_freq_top(c_top)
                f_top_R = instr.channel_freq_top(c_top + width // 2)
                f_bot_R = instr.channel_freq_bot(c_bot)

                lhs = 1.0 / f_top_R**2 - 1.0 / f_top_L**2
                rhs = 1.0 / f_bot_R**2 - 1.0 / f_top_L**2
                split_factor = lhs / rhs

                merge_rules = {}
                for delta_out in range(n_delta):
                    delta_L = int(round(delta_out * split_factor))
                    delta_R = delta_out - delta_L
                    if delta_L < 0 or delta_R < 0:
                        continue
                    t_shift = delta_L
                    n_delta_L = self.iter_n_delta[i - 1][sub_L_idx]
                    n_delta_R = self.iter_n_delta[i - 1][sub_R_idx]
                    if delta_L >= n_delta_L or delta_R >= n_delta_R:
                        continue
                    merge_rules[delta_out] = (delta_L, delta_R, t_shift, sub_L_idx, sub_R_idx)
                plan_i.append(merge_rules)
            self.iter_plans.append(plan_i)
            self.iter_n_delta.append(n_delta_i)
            self.iter_subband_chans.append(subbands_i)

    def root_dm_grid(self) -> np.ndarray:
        """DM corresponding to each delta at the root iteration."""
        n_delta_root = self.iter_n_delta[self.n_iter][0]
        sweep_per_dm = K_DM * (1.0 / self.instrument.f_bot_mhz**2 - 1.0 / self.instrument.f_top_mhz**2)
        return np.arange(n_delta_root) * self.instrument.dt_ms / sweep_per_dm

    def total_neurons(self) -> int:
        return sum(sum(self.iter_n_delta[i]) for i in range(self.n_iter + 1))

    def total_synapses(self) -> int:
        # Each non-leaf neuron has 2 input synapses
        total = 0
        for i in range(1, self.n_iter + 1):
            for plan in self.iter_plans[i]:
                total += 2 * len(plan)
        return total


def _initialise(spike_input: np.ndarray, plan: FDMTPlan, init_mode: str) -> list:
    """Initialise iteration-0 state.

    init_mode='cumsum'   : standard FDMT — cumulative sum within each channel.
                           slab[c, delta, t] = sum_{k=0..delta} input[c, t+k].
                           This smears single spikes across multiple delta rows
                           and is suboptimal for binary spike inputs.
    init_mode='no_smear' : delta-independent — slab[c, delta, t] = input[c, t]
                           for all delta. Each spike contributes to exactly one
                           output cell after dedispersion. Recommended for
                           SNN deployment.
    """
    instr = plan.instrument
    n_t = spike_input.shape[1]
    state = []
    for c in range(instr.n_chan):
        n_delta = plan.iter_n_delta[0][c]
        slab = np.zeros((n_delta, n_t), dtype=np.float32)
        if init_mode == "cumsum":
            slab[0] = spike_input[c]
            for d in range(1, n_delta):
                slab[d, : n_t - d] = slab[d - 1, : n_t - d] + spike_input[c, d:]
        elif init_mode == "no_smear":
            for d in range(n_delta):
                slab[d] = spike_input[c]
        else:
            raise ValueError(f"Unknown init_mode: {init_mode}")
        state.append(slab)
    return state


def run_fdmt(
    spike_input: np.ndarray,
    plan: FDMTPlan,
    init_mode: str = "no_smear",
) -> np.ndarray:
    """Run FDMT in graded mode. Returns (n_delta_root, n_t) DM-time plane.

    Output is normalised by sqrt(n_chan) so that for unit-Gaussian input the
    noise per cell at delta=0 is ~unit-RMS.
    """
    instr = plan.instrument
    n_t = spike_input.shape[1]
    state = _initialise(spike_input, plan, init_mode)

    for i in range(1, plan.n_iter + 1):
        new_state = []
        for s, node_plan in enumerate(plan.iter_plans[i]):
            n_delta = plan.iter_n_delta[i][s]
            sub_out = np.zeros((n_delta, n_t), dtype=np.float32)
            for delta_out, (dL, dR, ts, sL, sR) in node_plan.items():
                left = state[sL][dL]
                right = state[sR][dR]
                if ts == 0:
                    sub_out[delta_out] = left + right
                else:
                    n_valid = n_t - ts
                    if n_valid <= 0:
                        continue
                    sub_out[delta_out, :n_valid] = left[:n_valid] + right[ts:]
            new_state.append(sub_out)
        state = new_state

    root = state[0]
    # Mark trailing zeros (where right-shift consumed valid samples) as NaN
    # so downstream matched filter knows to skip them
    out = np.where(root != 0, root, np.nan).astype(np.float32)
    # Where the entire row is zero (no rule for that delta), leave as zero
    # but flag any row with ALL zeros as a special case
    return out / np.sqrt(instr.n_chan)
