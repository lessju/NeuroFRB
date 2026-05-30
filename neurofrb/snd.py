"""Sparse Delay-line Graph (SND) dedispersion.

A spike-based dedispersion algorithm designed from the ground up for
neuromorphic hardware, drawing structural lessons from Taylor and FDMT but
making different choices where the hardware demands it.

Key design choices and why they're here:

  - No-smear initialisation: a single input spike contributes to exactly one
    output cell per trial DM, not to multiple delta rows. This is the fix for
    the FDMT cumulative-sum issue we measured.

  - Configurable cluster sizes: clusters are not constrained to 2 channels.
    SpiNNaker2 cores are organised in QPE groups of 4, so 4-channel clusters
    map naturally. We default to 4 with an option for 2, 8, or imbalanced.

  - Imbalanced clustering option: at the bottom of the band where 1/f^2 is
    steep, use smaller clusters (more sub-DMs per cluster); at the top of the
    band where 1/f^2 is shallow, use larger clusters. This equalises per-node
    neuron counts across the band.

  - Logarithmic DM grid: trial DMs are spaced so that dDM/DM is roughly
    constant rather than dDM constant. This matches operational FRB search
    practice and yields fewer total DM trials at high DM where they would
    otherwise blow up.

The algorithm is correct in graded mode by construction: it is a tree of
delay-and-add operations on the input, with no smearing or thresholding to
introduce bias. We verify numerical equivalence with direct dedispersion in
the tests.
"""

from dataclasses import dataclass, field
import numpy as np
from .instrument import Instrument, channel_delays_samples


def make_log_dm_grid(
    dm_min: float, dm_max: float, n_dms: int = 256
) -> np.ndarray:
    """Logarithmic-ish DM grid from dm_min to dm_max with n_dms points.

    Uses a sqrt-spaced grid in delta-space to keep the DM resolution roughly
    matched to single-sample dispersive shifts at each DM. dm_min must be > 0
    if you want a strictly logarithmic grid; dm_min=0 is permitted and adds a
    DM=0 trial separately.
    """
    if dm_min <= 0:
        sqrt_dms = np.linspace(0, np.sqrt(dm_max), n_dms)
        return sqrt_dms**2
    return np.geomspace(dm_min, dm_max, n_dms)


def make_uniform_dm_grid(dm_max: float, n_dms: int = 256) -> np.ndarray:
    """Uniform DM grid from 0 to dm_max."""
    return np.linspace(0, dm_max, n_dms)


def make_cluster_partition(
    n_chan: int, cluster_size: int = 4, balanced: bool = True, branching_factor: int = 2
) -> list[tuple[int, int]]:
    """Partition n_chan channels into clusters of roughly the requested size.

    If balanced=True, all clusters have exactly `cluster_size` channels (n_chan
    must be divisible by cluster_size). If balanced=False, an imbalanced
    partition is produced where lower-frequency clusters are smaller (channels
    near the bottom of the band have larger relative delays per pair, so
    smaller clusters keep their sub-DM count manageable).

    Returns list of (chan_start, chan_end) tuples (inclusive start, exclusive
    end), spanning all n_chan channels.
    """
    if balanced:
        if n_chan % cluster_size != 0:
            raise ValueError(f"n_chan={n_chan} not divisible by cluster_size={cluster_size}")
        return [(s, s + cluster_size) for s in range(0, n_chan, cluster_size)]

    # Imbalanced: roughly half-size clusters at the bottom of the band, full
    # size at the top. We split the channels into thirds: top third uses
    # cluster_size*2, middle uses cluster_size, bottom uses cluster_size//2
    # (clamped to >= 1). Result is constructed so total channel count matches.
    top_size = cluster_size * 2
    mid_size = cluster_size
    bot_size = max(1, cluster_size // 2)
    third = n_chan // 3
    parts = []
    c = 0
    # Top third (highest frequencies, lowest channel indices)
    while c < third:
        end = min(c + top_size, third)
        parts.append((c, end))
        c = end
    # Middle third
    while c < 2 * third:
        end = min(c + mid_size, 2 * third)
        parts.append((c, end))
        c = end
    # Bottom third
    while c < n_chan:
        end = min(c + bot_size, n_chan)
        parts.append((c, end))
        c = end
    return parts


@dataclass
class SNDPlan:
    """Pre-computed structure for Sparse Delay-line Graph dedispersion.

    Parameters
    ----------
    instrument : Instrument
        Hardware/instrument config.
    dm_grid : np.ndarray
        1-D array of trial DMs.
    cluster_partition : list of (chan_start, chan_end) tuples, optional
        Channel partition for the leaf layer. Default: 4-channel balanced clusters.
    branching_factor : int, optional
        Fan-in at intermediate tree levels (default 2 = binary tree, classical
        Taylor structure). Higher values trade more synapses per neuron for
        fewer total neurons. Useful for hardware (e.g. SpiNNaker 2) where
        synapse budget greatly exceeds neuron budget.

    Notes on branching_factor
    -------------------------
    Larger branching_factor reduces tree depth (fewer levels) and shifts
    compute from neuron count to synapse count. A binary tree with N leaves
    has log2(N) levels; a k-ary tree has log_k(N) levels. The graded-mode
    arithmetic is identical regardless of branching factor — at each tree
    node we sum the time-shifted contributions of its children — so
    detection sensitivity is unchanged.
    """
    instrument: Instrument
    dm_grid: np.ndarray
    cluster_partition: list = field(default_factory=list)
    branching_factor: int = 2
    # After build:
    cluster_configs: list = field(init=False, default_factory=list)
    cluster_config_for_trial: list = field(init=False, default_factory=list)
    n_levels: int = field(init=False, default=0)
    levels: list = field(init=False, default_factory=list)

    def __post_init__(self):
        if self.branching_factor < 2:
            raise ValueError(f"branching_factor must be >= 2, got {self.branching_factor}")
        if not self.cluster_partition:
            self.cluster_partition = make_cluster_partition(
                self.instrument.n_chan, cluster_size=4, balanced=True
            )
        self._build()

    def _build(self):
        n_dms = len(self.dm_grid)
        instr = self.instrument
        bf = self.branching_factor

        # Compute all per-channel delays for all trial DMs at once.
        c_arr = np.arange(instr.n_chan)
        freqs = instr.f_top_mhz - (c_arr + 0.5) * instr.delta_f  # (n_chan,)
        from .instrument import K_DM
        delays_ms = K_DM * self.dm_grid[:, None] * (1.0 / freqs**2 - 1.0 / instr.f_top_mhz**2)
        trial_delays = np.round(delays_ms / instr.dt_ms).astype(np.int64)  # (n_dms, n_chan)
        trial_delays = trial_delays - trial_delays[:, 0:1]

        # Level 0: clusters of channels.
        cluster_configs = []
        cluster_config_for_trial = []
        for c_start, c_end in self.cluster_partition:
            patterns = trial_delays[:, c_start:c_end]
            patterns = patterns - patterns[:, 0:1]
            unique = {}
            cft = {}
            next_id = 0
            for k in range(n_dms):
                key = tuple(patterns[k])
                if key not in unique:
                    unique[key] = next_id
                    next_id += 1
                cft[k] = unique[key]
            configs = [(cid, np.array(key), c_start, c_end) for key, cid in unique.items()]
            cluster_configs.append(configs)
            cluster_config_for_trial.append(cft)

        self.cluster_configs = cluster_configs
        self.cluster_config_for_trial = cluster_config_for_trial

        n_clusters = len(cluster_configs)

        # Build level-0 node dicts. Each node carries:
        #   patterns_arr         : (n_configs, W) int64 — relative shift per channel
        #   config_for_trial_arr : (n_dms,) intp — maps trial DM index to config id
        # These are used by the vectorised forward pass.
        level_0 = []
        for i in range(n_clusters):
            configs = cluster_configs[i]
            cft = cluster_config_for_trial[i]
            c_start, c_end = self.cluster_partition[i]
            W = c_end - c_start
            n_cfgs = len(configs)
            patterns_arr = np.zeros((n_cfgs, W), dtype=np.int64)
            for cid, pattern, _, _ in configs:
                patterns_arr[cid] = pattern
            config_for_trial_arr = np.array([cft[k] for k in range(n_dms)], dtype=np.intp)
            level_0.append({
                "configs": configs,
                "config_for_trial": cft,
                "config_for_trial_arr": config_for_trial_arr,
                "chan_start": c_start,
                "chan_end": c_end,
                "combine_table": None,
                "children_idx": None,
                "patterns_arr": patterns_arr,
            })

        levels = [level_0]

        while len(levels[-1]) > 1:
            prev = levels[-1]
            new_level = []
            for group_start in range(0, len(prev), bf):
                group_end = min(group_start + bf, len(prev))
                child_indices = list(range(group_start, group_end))
                if len(child_indices) == 1:
                    # Single leftover child: promote unchanged
                    new_level.append(prev[child_indices[0]])
                    continue
                children = [prev[i] for i in child_indices]
                merged = self._merge_node(children, child_indices, trial_delays)
                new_level.append(merged)
            levels.append(new_level)

        self.levels = levels
        self.n_levels = len(levels)

    def _merge_node(self, children, child_indices, trial_delays):
        """Build a merged node combining a variable number of children.

        children : list of node dicts, in spatial order (lowest to highest channel)
        child_indices : list of ints, the same children's positions in the prev level
        trial_delays : (n_dm, n_chan) array of per-channel delays for every trial DM.

        Returns a node dict with:
          combine_table      : maps output_cid -> (child_cids, child_shifts, child_indices)
          child_cids_arr     : (n_out_configs, n_children) — child config per output config
          child_shifts_arr   : (n_out_configs, n_children) — time shift per child per config
          child_indices_arr  : (n_children,) — position of each child in the previous level
          config_for_trial_arr: (n_dms,) — maps trial DM index to output config id
          patterns_arr       : (n_out_configs, chan_width) — merged delay patterns
        """
        n_dms = len(self.dm_grid)
        chan_start = children[0]["chan_start"]
        chan_end = children[-1]["chan_end"]

        # Trial-DM patterns across the merged span
        patterns = trial_delays[:, chan_start:chan_end]
        patterns = patterns - patterns[:, 0:1]
        unique = {}
        cft = {}
        next_id = 0
        for k in range(n_dms):
            key = tuple(patterns[k])
            if key not in unique:
                unique[key] = next_id
                next_id += 1
            cft[k] = unique[key]
        configs = [(cid, np.array(key), chan_start, chan_end) for key, cid in unique.items()]

        # For each child, build a lookup from intra-child pattern -> child cid
        child_lookups = []
        child_spans = []
        for child in children:
            lookup = {tuple(p): cid for cid, p, _, _ in child["configs"]}
            child_lookups.append(lookup)
            child_spans.append(child["chan_end"] - child["chan_start"])

        # Build combine table
        combine_table = {}
        for cid, pattern, _, _ in configs:
            child_cids = []
            child_shifts = []
            offset = 0
            ok = True
            for ci, span in enumerate(child_spans):
                child_pattern = pattern[offset:offset + span] - pattern[offset]
                child_cid = child_lookups[ci].get(tuple(child_pattern))
                if child_cid is None:
                    ok = False
                    break
                child_cids.append(child_cid)
                child_shifts.append(int(pattern[offset]))
                offset += span
            if ok:
                combine_table[cid] = (
                    tuple(child_cids),
                    tuple(child_shifts),
                    tuple(child_indices),
                )

        # Precompute flat arrays for the vectorised forward pass.
        # child_cids_arr[k, ci]  = which config of child ci feeds output config k
        # child_shifts_arr[k, ci] = time offset of child ci's window for output config k
        n_out_configs = len(configs)
        n_children = len(children)
        child_cids_arr = np.zeros((n_out_configs, n_children), dtype=np.intp)
        child_shifts_arr = np.zeros((n_out_configs, n_children), dtype=np.intp)
        for cid in range(n_out_configs):
            entry = combine_table.get(cid)
            if entry is not None:
                ccids, cshifts, _ = entry
                child_cids_arr[cid] = ccids
                child_shifts_arr[cid] = cshifts
            # If entry is None (ok=False gap), sentinel zeros keep shape valid;
            # the final DM readout won't select these via config_for_trial_arr
            # because no trial DM maps to a config that failed to build.

        child_indices_arr = np.array(child_indices, dtype=np.intp)
        config_for_trial_arr = np.array([cft[k] for k in range(n_dms)], dtype=np.intp)

        patterns_arr = np.zeros((n_out_configs, chan_end - chan_start), dtype=np.int64)
        for cid, pattern, _, _ in configs:
            patterns_arr[cid] = pattern

        return {
            "configs": configs,
            "config_for_trial": cft,
            "config_for_trial_arr": config_for_trial_arr,
            "chan_start": chan_start,
            "chan_end": chan_end,
            "combine_table": combine_table,
            "children_idx": tuple(child_indices),
            "child_cids_arr": child_cids_arr,
            "child_shifts_arr": child_shifts_arr,
            "child_indices_arr": child_indices_arr,
            "patterns_arr": patterns_arr,
        }

    def total_neurons(self) -> int:
        return sum(sum(len(n["configs"]) for n in level) for level in self.levels)

    def leaf_synapses(self) -> int:
        """Synapses at level 0 only (channel → first cluster layer).

        These scale with the number of encoder streams per channel: switching
        from delta (1 stream) to thermo (5 streams) multiplies this count by 5.
        """
        total = 0
        for n in self.levels[0]:
            cluster_width = n["chan_end"] - n["chan_start"]
            total += cluster_width * len(n["configs"])
        return total

    def internal_synapses(self) -> int:
        """Synapses at levels 1+ (tree-to-tree connections).

        Independent of the encoding mode — determined solely by the tree topology
        and DM grid.
        """
        total = 0
        for level in self.levels[1:]:
            for n in level:
                if n["combine_table"] is None:
                    continue
                any_entry = next(iter(n["combine_table"].values()), None)
                arity = len(any_entry[0]) if any_entry is not None else 0
                total += arity * len(n["combine_table"])
        return total

    def total_synapses(self) -> int:
        """Total synapse count (leaf + internal)."""
        return self.leaf_synapses() + self.internal_synapses()

    def max_delay_samples(self) -> int:
        """Maximum integer delay value stored anywhere in the plan.

        This is the largest ring-buffer offset that any synapse will ever read.
        It determines the minimum number of bits required to store a delay index,
        and therefore the tight lower bound on the synapse delay-field width.

        Returns the max across both leaf patterns_arr (level 0) and the per-DM
        child_shifts in all combine_table entries (levels 1+).
        """
        max_d = 0
        for L, level in enumerate(self.levels):
            for node in level:
                if L == 0:
                    arr = node["patterns_arr"]
                    if arr.size > 0:
                        max_d = max(max_d, int(arr.max()))
                else:
                    ct = node.get("combine_table")
                    if ct:
                        for _, (_, shifts, _) in ct.items():
                            if len(shifts) > 0:
                                max_d = max(max_d, int(max(shifts)))
        return max_d

    def report_plan(self, verbose: bool = False, bytes_per_neuron: float = 16,
                    bytes_per_synapse: float = 8) -> dict:
        """Return a dict with per-level statistics, fan-in/out, and memory estimate.

        If verbose=True, prints the report to stdout.

        Parameters
        ----------
        bytes_per_neuron : per-neuron state overhead in bytes.  Default 16 is the
            SpiNNaker 2 / Loihi 2 framework upper bound for a generic LIF neuron.
            For SND neurons (hard-reset, no leaky integration) use
            ``snd_neuron_state_bytes()`` from multirate.py to get the tight bound:
            binary → 1 B, graded → 2 B, float → 8 B.

        Returns dict with keys:
            'levels': list of per-level dicts with keys
                'level', 'n_nodes', 'n_neurons', 'n_synapses',
                'max_fanin', 'max_fanout' (where fanout is computed from
                downstream level if any).
            'total_neurons', 'total_synapses'
            'max_fanin_overall', 'max_fanout_overall'
            'memory_bytes_estimate': total neuron state + synapse routing bytes.
                Synapse cost = 8 B each (4 B routing key + 4 B delay).
        """
        # First pass: compute per-neuron fan-in for every node
        per_level_stats = []
        # Build a downstream usage map so we can compute fan-out per neuron
        # (how many parents each neuron feeds). Walk all higher levels and
        # count how many combine_table entries reference each child cid in
        # this level.
        downstream_fanout = [
            [{cid: 0 for cid, _, _, _ in node["configs"]}
              for node in level]
            for level in self.levels
        ]
        for L in range(1, self.n_levels):
            for parent_node in self.levels[L]:
                if parent_node["combine_table"] is None:
                    continue
                for parent_cid, (child_cids, _, child_indices) in parent_node["combine_table"].items():
                    for ci, cid in zip(child_indices, child_cids):
                        # The child is at level L-1, position ci, with cid `cid`
                        if 0 <= ci < len(downstream_fanout[L - 1]):
                            if cid in downstream_fanout[L - 1][ci]:
                                downstream_fanout[L - 1][ci][cid] += 1

        # Per-level stats
        for L, level in enumerate(self.levels):
            n_nodes = len(level)
            n_neurons = sum(len(n["configs"]) for n in level)
            n_synapses = 0
            max_fanin = 0
            max_fanout = 0
            for ni, node in enumerate(level):
                if L == 0:
                    fanin = node["chan_end"] - node["chan_start"]
                    n_synapses += fanin * len(node["configs"])
                    max_fanin = max(max_fanin, fanin)
                else:
                    if node["combine_table"] is not None:
                        any_entry = next(iter(node["combine_table"].values()), None)
                        if any_entry is not None:
                            fanin = len(any_entry[0])
                            n_synapses += fanin * len(node["combine_table"])
                            max_fanin = max(max_fanin, fanin)
                # Fan-out: max over neurons in this node
                if L < len(downstream_fanout):
                    counts = list(downstream_fanout[L][ni].values())
                    if counts:
                        max_fanout = max(max_fanout, max(counts))
            per_level_stats.append({
                "level": L,
                "n_nodes": n_nodes,
                "n_neurons": n_neurons,
                "n_synapses": n_synapses,
                "max_fanin": max_fanin,
                "max_fanout": max_fanout,
            })

        total_neurons = sum(s["n_neurons"] for s in per_level_stats)
        total_synapses = sum(s["n_synapses"] for s in per_level_stats)
        max_fanin_overall = max(s["max_fanin"] for s in per_level_stats)
        max_fanout_overall = max(s["max_fanout"] for s in per_level_stats)

        memory_bytes = total_neurons * bytes_per_neuron + total_synapses * bytes_per_synapse

        report = {
            "levels": per_level_stats,
            "total_neurons": total_neurons,
            "total_synapses": total_synapses,
            "max_fanin_overall": max_fanin_overall,
            "max_fanout_overall": max_fanout_overall,
            "memory_bytes_estimate": memory_bytes,
            "branching_factor": self.branching_factor,
            "n_dm_grid": len(self.dm_grid),
            "n_chan": self.instrument.n_chan,
        }

        if verbose:
            print(f"\nSND plan report")
            print(f"  Channels:     {self.instrument.n_chan}")
            print(f"  DM grid:      {len(self.dm_grid)} trials")
            print(f"  Cluster size: {self.cluster_partition[0][1] - self.cluster_partition[0][0]} (level 0)")
            print(f"  Branching:    {self.branching_factor} (intermediate levels)")
            print(f"  Tree depth:   {self.n_levels} levels")
            print()
            print(f"  {'Level':>5} {'Nodes':>7} {'Neurons':>9} {'Synapses':>10} "
                    f"{'MaxFanIn':>9} {'MaxFanOut':>10}")
            for s in per_level_stats:
                print(f"  {s['level']:>5d} {s['n_nodes']:>7d} {s['n_neurons']:>9d} "
                        f"{s['n_synapses']:>10d} {s['max_fanin']:>9d} {s['max_fanout']:>10d}")
            print()
            print(f"  Total neurons:    {total_neurons:>10d}")
            print(f"  Total synapses:   {total_synapses:>10d}")
            print(f"  Max fan-in:       {max_fanin_overall:>10d}")
            print(f"  Max fan-out:      {max_fanout_overall:>10d}")
            print(f"  Memory estimate:  {memory_bytes / 1024 / 1024:>10.2f} MB "
                    f"(at {bytes_per_neuron:.2g} B/neuron, {bytes_per_synapse:.2g} B/synapse)")
            print()
            print(f"  SpiNNaker 2 chip:  152k neurons, 152M synapses, ~19 MB SRAM per chip")
            chips_needed = max(
                total_neurons / 152_000,
                total_synapses / 152_000_000,
                memory_bytes / (19 * 1024 * 1024),
            )
            print(f"  Estimated chips:  {chips_needed:>10.2f} "
                    f"({'fits in 1 chip' if chips_needed <= 1.0 else f'needs ~{int(np.ceil(chips_needed))} chips'})")

        return report


# ---------------------------------------------------------------------------
# The runtime execution path (run_snd) lives in neurofrb/cython/snd.py and
# calls the Cython kernels in snd_kernels.pyx.  The Python reference
# implementation below is kept only for documentation purposes; use the Cython
# path for all production and test runs.
# ---------------------------------------------------------------------------

def _run_cluster_layer(spike_padded: np.ndarray, plan: SNDPlan, n_t: int) -> list:
    """Compute the cluster-layer outputs.

    spike_padded is spike_input zero-padded on the right by cluster_max_shift
    so that every config's gather stays within bounds when using n_t output
    samples. Returns a list of dicts {cid -> 1D float32 array of length n_t},
    one dict per cluster node. Positions beyond a config's natural output length
    are zero (drawn from the zero-padded region).

    The cluster layer typically has only 2–5 unique configs per node, so the
    3-D gather array (n_configs, W, n_t) is small (~10 MB peak per cluster).
    """
    t_base = np.arange(n_t, dtype=np.intp)
    cluster_outputs = []

    for node in plan.levels[0]:
        patterns_arr = node["patterns_arr"]   # (n_configs, W), int64
        n_configs, W = patterns_arr.shape
        c_start = node["chan_start"]

        if n_configs == 0 or W == 0:
            cluster_outputs.append({})
            continue

        # Fully vectorised gather + sum over channels:
        #   col_idx[k, ci, t] = patterns_arr[k, ci] + t
        #   out[k, t]         = sum_ci spike_padded[c_start+ci, col_idx[k,ci,t]]
        # spike_padded has n_t + cluster_max_shift columns so max(col_idx) is
        # always in bounds regardless of per-config shift values.
        p = patterns_arr.astype(np.intp)                       # (n_configs, W)
        col_idx = p[:, :, None] + t_base[None, None, :]         # (n_configs, W, n_t)
        rows = (np.arange(W, dtype=np.intp) + c_start)[None, :, None]  # (1, W, 1)
        out = spike_padded[rows, col_idx].sum(axis=1).astype(np.float32)  # (n_configs, n_t)
        # Return dict of 1-D views so higher-level code uses the same interface
        # as the original (and avoids storing large 2-D arrays up the tree).
        cluster_outputs.append({k: out[k] for k in range(n_configs)})

    return cluster_outputs


def run_snd(spike_input: np.ndarray, plan: SNDPlan) -> np.ndarray:
    """Run SND dedispersion in graded mode.

    Returns (n_dm, n_samples) DM-time plane, normalised by sqrt(n_chan).
    Works for arbitrary branching factor at intermediate levels.

    The cluster layer uses a vectorised 3-D numpy gather (safe because each
    cluster has only ~2–5 unique configs). Higher levels iterate per output
    config with O(n_t) peak temporary memory, avoiding the multi-GB
    (n_configs × n_t) allocations that would arise from batching all configs
    when n_dm is large (thousands of DM trials × 100k-sample chunks).
    """
    instr = plan.instrument
    n_t = spike_input.shape[1]
    n_dm = len(plan.dm_grid)

    # Pad spike_input so that the cluster-layer gather (offset by up to
    # cluster_max_shift) never reads past the end of the array.
    cluster_max_shift = int(max(
        (node["patterns_arr"].max() for node in plan.levels[0]
         if node["patterns_arr"].size > 0),
        default=0,
    ))
    if cluster_max_shift > 0:
        spike_padded = np.zeros(
            (spike_input.shape[0], n_t + cluster_max_shift), dtype=spike_input.dtype
        )
        spike_padded[:, :n_t] = spike_input
    else:
        spike_padded = spike_input

    # Cluster layer → list of dict[int, 1-D float32 array of length n_t]
    prev = _run_cluster_layer(spike_padded, plan, n_t)

    # Higher levels: per-output-config loop with O(n_t) peak temporary memory.
    # The state at each level is a list of dicts {cid -> 1-D array}. Output
    # lengths are per-config (n_t minus accumulated shift), matching the
    # natural length of the dedispersed time series for that trial DM.
    for l_idx in range(1, plan.n_levels):
        curr = []
        for node in plan.levels[l_idx]:
            if node["combine_table"] is None:
                # Promoted single-child node: find and pass through its state.
                matching = next(
                    (ps for pn, ps in zip(plan.levels[l_idx - 1], prev)
                     if pn["chan_start"] == node["chan_start"]
                     and pn["chan_end"] == node["chan_end"]),
                    {},
                )
                curr.append(matching)
                continue

            node_out = {}
            for parent_cid, (child_cids, child_shifts, child_indices) in \
                    node["combine_table"].items():
                child_series = []
                ok = True
                for ci, cid, shift in zip(child_indices, child_cids, child_shifts):
                    ts = prev[ci].get(cid)
                    if ts is None:
                        ok = False
                        break
                    child_series.append((ts, shift))
                if not ok or not child_series:
                    node_out[parent_cid] = np.zeros(0, dtype=np.float32)
                    continue

                n_out = min(len(ts) - shift for ts, shift in child_series)
                if n_out <= 0:
                    node_out[parent_cid] = np.zeros(0, dtype=np.float32)
                    continue

                acc = np.zeros(n_out, dtype=np.float32)
                for ts, shift in child_series:
                    acc += ts[shift:shift + n_out]
                node_out[parent_cid] = acc
            curr.append(node_out)
        prev = curr

    # Root readout: map each trial DM to its root config.
    root_state = prev[0]
    root_node = plan.levels[-1][0]
    if not root_state:
        return np.full((n_dm, n_t), np.nan, dtype=np.float32)
    max_len = max(len(ts) for ts in root_state.values())
    result = np.full((n_dm, max_len), np.nan, dtype=np.float32)
    cft = root_node["config_for_trial"]
    for k in range(n_dm):
        cid = cft[k]
        ts = root_state.get(cid)
        if ts is not None and len(ts) > 0:
            result[k, :len(ts)] = ts
    return result / np.sqrt(instr.n_chan)