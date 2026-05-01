"""Taylor tree dedispersion as an SNN computation.

Standard binary tree with adjacent-channel pairing. Takes an arbitrary DM
grid as input so it can be matched to FDMT or other algorithms for fair
comparison. Graded-mode propagation throughout.
"""

from dataclasses import dataclass, field
import numpy as np
from .instrument import Instrument, channel_delays_samples


@dataclass
class TaylorPlan:
    """Pre-computed combine tables for Taylor tree dedispersion."""
    instrument: Instrument
    dm_grid: np.ndarray
    levels: list = field(init=False, default_factory=list)

    def __post_init__(self):
        n_chan = self.instrument.n_chan
        assert n_chan & (n_chan - 1) == 0, "n_chan must be a power of 2"
        self._build()

    def _build(self):
        n_chan = self.instrument.n_chan
        L = int(np.log2(n_chan))

        # Per-trial-DM, per-channel delay patterns (referenced to channel 0)
        trial_delays = np.array([
            channel_delays_samples(dm, self.instrument) for dm in self.dm_grid
        ])
        trial_delays = trial_delays - trial_delays[:, 0:1]

        # Level 0: leaves
        leaves = []
        for i in range(n_chan):
            leaves.append({
                "configs": [(0, np.array([0]))],
                "config_for_trial": {k: 0 for k in range(len(self.dm_grid))},
                "combine_table": None,
                "chan_start": i,
                "chan_end": i + 1,
            })
        self.levels.append(leaves)

        # Levels 1..L
        for l in range(1, L + 1):
            n_nodes = n_chan // (2**l)
            span = 2**l
            nodes = []
            for n in range(n_nodes):
                chan_start = n * span
                chan_end = chan_start + span
                patterns = trial_delays[:, chan_start:chan_end]
                patterns = patterns - patterns[:, 0:1]
                unique = {}
                config_for_trial = {}
                next_id = 0
                for k in range(len(self.dm_grid)):
                    key = tuple(patterns[k])
                    if key not in unique:
                        unique[key] = next_id
                        next_id += 1
                    config_for_trial[k] = unique[key]
                configs = [(cid, np.array(key)) for key, cid in unique.items()]
                nodes.append({
                    "configs": configs,
                    "config_for_trial": config_for_trial,
                    "combine_table": None,
                    "chan_start": chan_start,
                    "chan_end": chan_end,
                })
            self.levels.append(nodes)

        # Build combine tables
        for l in range(1, L + 1):
            span_prev = 2**(l - 1)
            for node in self.levels[l]:
                left_idx = node["chan_start"] // span_prev
                right_idx = left_idx + 1
                left_node = self.levels[l - 1][left_idx]
                right_node = self.levels[l - 1][right_idx]
                left_lookup = {tuple(p): cid for cid, p in left_node["configs"]}
                right_lookup = {tuple(p): cid for cid, p in right_node["configs"]}
                combine_table = {}
                for cid, pattern in node["configs"]:
                    left_pattern = pattern[:span_prev] - pattern[0]
                    right_pattern = pattern[span_prev:] - pattern[span_prev]
                    left_cid = left_lookup[tuple(left_pattern)]
                    right_cid = right_lookup[tuple(right_pattern)]
                    shift = int(pattern[span_prev])
                    combine_table[cid] = (left_cid, right_cid, shift, left_idx, right_idx)
                node["combine_table"] = combine_table

    def total_neurons(self) -> int:
        return sum(sum(len(n["configs"]) for n in level) for level in self.levels)

    def total_synapses(self) -> int:
        total = 0
        for level in self.levels[1:]:
            for n in level:
                total += 2 * len(n["combine_table"])
        return total


def run_taylor(spike_input: np.ndarray, plan: TaylorPlan) -> np.ndarray:
    """Run Taylor tree in graded mode.

    Returns (n_dm, n_samples) array, normalised by sqrt(n_chan).
    """
    instr = plan.instrument
    n_chan = instr.n_chan
    L = len(plan.levels) - 1
    n_t = spike_input.shape[1]

    prev = [{0: spike_input[c].astype(np.float32)} for c in range(n_chan)]
    for l in range(1, L + 1):
        curr = []
        for node in plan.levels[l]:
            node_out = {}
            for cid, (lcid, rcid, shift, lidx, ridx) in node["combine_table"].items():
                lts = prev[lidx][lcid]
                rts = prev[ridx][rcid]
                n_out = min(len(lts), len(rts) - shift)
                if n_out <= 0:
                    node_out[cid] = np.zeros(0, dtype=np.float32)
                    continue
                node_out[cid] = lts[:n_out] + rts[shift : shift + n_out]
            curr.append(node_out)
        prev = curr

    root = plan.levels[L][0]
    root_outputs = prev[0]
    max_len = max(len(ts) for ts in root_outputs.values())
    result = np.full((len(plan.dm_grid), max_len), np.nan, dtype=np.float32)
    for k in range(len(plan.dm_grid)):
        cid = root["config_for_trial"][k]
        ts = root_outputs[cid]
        if len(ts) > 0:
            result[k, : len(ts)] = ts
    return result / np.sqrt(n_chan)
