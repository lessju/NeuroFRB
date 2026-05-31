# SND Power Model — Notes and Verification

Reference implementation: `neurofrb/power.py`, `scripts/paper/power_table.py`.

---

## Three power components

```
P_total = P_dyn + P_stat + P_hist
```

| Component | Formula | Fire-rate dependent? |
|---|---|---|
| P_dyn  | N × r × f_S × E_spike | Yes |
| P_stat | N × f_S × (E_leak + E_SRAM) | No |
| P_hist | A × f_S × E_mem | No (ring-buffer always accessed) |

- N = number of neurons in the stage
- r = mean firing rate (fraction of timesteps neuron fires)
- f_S = 1000 / dt_scrunched_ms  [Hz]
- A = ring-buffer accesses per timestep (see below)

---

## Ring-buffer memory power (P_hist) — corrected model

### What is accessed per timestep

Each SND neuron processes one timestep per clock. For that timestep:
- It **reads** one delayed value from each of its inputs' ring buffers (= one read per synapse)
- It **writes** its current output to its own ring buffer (= one write per neuron)

For the encoder spike ring buffer (read by leaf nodes):
- Encoder writes: one per channel per timestep (= n_chan writes)
- Leaf reads: one per leaf synapse per timestep (= n_leaf_synapses reads)

**Total accesses per timestep:**
```
A = n_snd_synapses + n_snd_neurons + n_chan
  = (n_leaf_synapses + n_internal_synapses) + n_snd_neurons + n_chan
```

This is proportional to the number of neurons (O(N)), NOT the ring-buffer depth.

### Why the old formula was wrong

The old code used:
```python
P_hist = (total_buffer_words) × f_S × E_mem
```

This assumes every word in the ring buffer is accessed once per timestep. For a ring buffer of depth D, each physical word is accessed only once every D timesteps — so the old formula overcounts by a factor of approximately:
```
overcount ≈ mean_depth × (output_bits / 16) / (1 + B)
```

| Mode | Overcount factor observed | Root cause |
|---|---|---|
| Binary (1-bit, SRAM) | ~3.6× | small depth (4.6 MB / 138k neurons = ~2.8 words mean depth) |
| Graded (8-bit, DRAM) | ~28× | deeper ring buffers relative to neuron count |
| Float (32-bit, DRAM) | ~28× | same depth structure as graded, 4× wider word |

### Corrected P_hist formula (implemented in power_table.py)

```python
access_bytes    = max(1, hist_bits // 8)          # physical bytes per value
accesses_per_ts = n_syn + n_snd + n_enc           # reads + writes
words_per_ts    = accesses_per_ts × access_bytes / 2   # convert to 16-bit words
P_hist_mw       = words_per_ts × f_S × hist_pj × 1e-9
```

---

## Bandwidth feasibility check

The aggregate ring-buffer bandwidth is:
```
BW (bytes/s) = A × access_bytes × f_S
```

This must not exceed the hardware memory bus capacity.

**SpiNNaker 2 LPDDR4 bandwidth**: 4 × 16-bit channels × 3200 MT/s = **25.6 GB/s**
(Hoppner et al., 2021, "The SpiNNaker 2 Processing Element")

### NC pipeline bandwidth requirements (corrected model)

| Mode | Buffer | BW required | Feasible? |
|---|---|---|---|
| Binary (1-bit) | 4.6 MB | on-chip SRAM | ✅ not a constraint |
| Graded (8-bit) | 36.3 MB | 4.9 GB/s | ✅ within 25.6 GB/s |
| Float (32-bit) | 145 MB | 19.5 GB/s | ✅ within 25.6 GB/s |

All three modes are bandwidth-feasible on SpiNNaker 2. The old model's apparent
bandwidth crises (137 GB/s graded, 549 GB/s float) were artefacts of the ~28× overcount.

**Important**: if the algorithm is scaled to higher DM range, more bands, or higher
sample rate, re-run the bandwidth check. Float mode is already at 76% of the LPDDR4 limit.

---

## Energy constant values and literature references

### SpiNNaker 2 (22 nm FD-SOI, ARM Cortex-M4F cores)

| Constant | Value used | Literature range | Source |
|---|---|---|---|
| E_spike | 10 pJ/event | 10–50 pJ | Hoppner et al. 2021; conservative lower bound |
| E_leak | 0.2 pJ/n/ts | 0.1–0.5 pJ | typical 22 nm FD-SOI leakage |
| E_SRAM (state) | 0.5 pJ/n/ts | 0.5–2 pJ/access | ARM DTCM at 22 nm; 0.5 pJ is low end |
| E_mem (SRAM) | 0.25 pJ/16-bit word | 0.5–2 pJ/access | as above; may be 2–4× too low |
| E_mem (DRAM) | 25 pJ/16-bit word | random: 10–30 pJ; sequential: 1–5 pJ | LPDDR4 full access |

**Note on DRAM energy:** 25 pJ/word is a conservative figure appropriate for
random-access patterns. The ring-buffer access pattern is sequential and highly
predictable, enabling efficient hardware prefetching. The true energy for
sequential burst mode is closer to **2–5 pJ/word** (JEDEC LPDDR4 data transfer
energy ~3.7 pJ/bit at rated speed, but including DRAM activation overhead brings
this to ~10–15 pJ for non-streaming accesses). Using 25 pJ overestimates DRAM
power by ~5–10×. If this matters for the paper, cite Ghose et al. (2018)
"What Your DRAM Power Models Are Not Telling You" for corrections.

**Note on SRAM energy:** 0.25 pJ/word is below the typical 22 nm value of
0.5–2 pJ/access for embedded SRAM. Binary mode SRAM power (~0.6 mW) could be
1.5–4 mW with more accurate figures — though still negligible vs dynamic power.

### Loihi 2 (Intel 4, 7 nm-class FinFET)

| Constant | Value used | Notes |
|---|---|---|
| E_spike | 5 pJ/event | Intel 4 lower E than 22 nm |
| E_leak | 0.05 pJ/n/ts | |
| E_SRAM | 0.1 pJ/n/ts | 8 KB per neurocore |
| E_mem (SRAM) | 0.1 pJ/word | |
| E_mem (DRAM) | 25 pJ/word | same LPDDR4 assumption |
| On-chip SRAM | 0.96 MB | 120 neurocores × 8 KB — buffer almost always overflows |

---

## NC pipeline summary (corrected model, SpiNNaker 2)

| Mode | P_dyn | P_stat | P_hist | P_total | BW required | GPU ratio |
|---|---|---|---|---|---|---|
| Binary | 0.73 mW | 0.42 mW | 0.61 mW | 1.75 mW | SRAM | ~10800× |
| Graded | 0.04 mW | 0.42 mW | 60.8 mW | 61.3 mW | 4.9 GB/s | ~310× |
| Float  | 0.40 mW | 0.42 mW | 243 mW | 244 mW | 19.5 GB/s | ~78× |

GPU baseline (duty-cycle adjusted): 18.94 W (RTX 6000 Ada running Heimdall, 130 s file).

Binary mode dominates in power efficiency because:
1. 1-bit ring buffer fits entirely in on-chip SRAM → SRAM pricing (0.25 vs 25 pJ/word)
2. Lower firing rate after thresholding reduces dynamic power
3. Compact buffer reduces static SRAM state cost

---

---

## GPU comparison methodology — open issues

### What 18.94 W actually measures

The paper quotes 18.94 W as the GPU reference power (RTX 6000 Ada, Heimdall, duty-cycle adjusted). This is computed as:

```
P = P_active × duty_cycle = 80.8 W × (30.45 s / 130 s) = 18.94 W
```

This only counts the power during the active processing window and implicitly treats the rest of the time as zero-power. The GPU does not power off — it idles at **~22 W** (RTX 6000 Ada measured idle). The real continuous power draw for one beam is:

```
P_GPU_continuous = P_idle + (P_active - P_idle) × duty_cycle
                 = 22 + (80.8 - 22) × 0.234
                 = 22 + 13.76 = 35.8 W  (per beam)
```

### Corrected single-beam ratios

Using 35.8 W as the GPU reference (1 beam, continuous operation):

| Mode | SND (mW) | GPU (mW) | Ratio |
|------|------|------|------|
| Binary | 1.75 | 35,800 | ~20,500× |
| Graded | 61.3 | 35,800 | ~584× |
| Float | 244 | 35,800 | ~147× |

vs the paper's current figures (18.94 W basis): 10,800× / 309× / 78×.

The ~2× difference comes entirely from including idle power. Both approaches are defensible:
- **18.94 W basis**: "algorithm-active power" comparison — measures what the algorithm itself costs when it runs. Appropriate if comparing dedispersion algorithms in isolation.
- **35.8 W basis**: "real deployment power" comparison — measures what you actually pay in continuous operation. Appropriate for system-level comparisons.

The paper should state clearly which it is using and why. The current framing ("duty-cycle-adjusted real-time power") is ambiguous — it sounds like a continuous figure but is actually algorithm-active only.

### Multi-beam system comparison (graded mode, 22 W GPU idle)

GPU total power for N beams on one card (capacity: 4 beams):
```
P_GPU(N) = 22 + 13.76 × N   [W, single card, N ≤ 4]
```

| Beams | GPU total (W) | SpiNNaker total (W) | Winner |
|------|------|------|------|
| 1 | 35.8 | 100.1 | GPU (2.8×) |
| 2 | 49.5 | 100.1 | GPU (2.0×) |
| 4 | 77.0 | 100.2 | GPU (1.3×) |
| 5 (2 GPUs) | 113 | 100.3 | SpiNNaker (1.1×) |
| 12 (3 GPUs) | 231 | 100.7 | SpiNNaker (2.3×) |
| 48 (12 GPUs) | 924 | 103 | SpiNNaker (9.0×) |

Crossover is at the GPU capacity boundary: the moment you need a 5th beam, you buy a second GPU (113 W) while the SpiNNaker board handles it with one more chip (~100 W total unchanged). The advantage compounds at each GPU boundary.

### TODO before paper finalisation

- [ ] **Decide on GPU reference basis**: algorithm-active (18.94 W) or continuous (35.8 W). Update paper framing accordingly.
- [ ] **Verify RTX 6000 Ada idle power**: 22 W is from user knowledge; confirm from NVIDIA datasheet or measurement.
- [ ] **State comparison scope explicitly**: are we comparing algorithms or systems? The paper currently mixes both framings.
- [ ] **Consider adding the system-level crossover analysis** to Discussion as a deployment note.

---

## Multi-beam board deployment analysis (preliminary)

**Question**: for graded/float modes, should a SpiNNaker 2 board use N chips per beam (all in SRAM) or 1 chip per beam + DRAM for the history buffer?

### Memory per beam by mode

Neuron state sizes: binary 1 B/neuron, graded 2 B/neuron, float 8 B/neuron.
Synapse memory: 1,007,880 synapses × 6 B/synapse = 5.77 MB ≈ 6.05 MB.

| Mode | History (MB) | Synapse (MB) | State (MB) | Total (MB) |
|------|------|------|------|------|
| Binary | 4.60 | 6.05 | 0.14 | 10.79 |
| Graded | 36.33 | 6.05 | 0.28 | 42.66 |
| Float | 145.3 | 6.05 | 1.13 | 152.5 |

### Minimum chips for all-SRAM deployment (19 MB/chip)

Binary fits in 1 chip (10.79 MB < 19 MB). Graded and float require splitting.

**Natural per-band memory (graded)** — each band independent, cleanest split:

| Band | Hist (MB) | Syn (MB) | State (MB) | Band total (MB) |
|------|------|------|------|------|
| S=1  | 11.51 | 2.52 | 0.12 | 14.15 |
| S=2  | 7.46  | 0.95 | 0.05 | 8.46  |
| S=4  | 7.54  | 0.96 | 0.05 | 8.55  |
| S=8  | 7.58  | 0.97 | 0.05 | 8.60  |
| S=16 | 2.24  | 0.37 | 0.02 | 2.63  |

All bands fit individually within 19 MB, but packing multiple bands per chip:
- S=1 alone: 14.15 MB — must be isolated (S=1 + S=2 = 22.6 MB > 19 MB)
- S=2 + S=4: 17.01 MB ✓
- S=8 + S=16: 11.23 MB ✓

**Minimum chips: 3 chips per beam** (graded, SRAM-only).

For float, band S=1 alone = 48.79 MB (needs 3 chips for the single band); total across all bands = 152.5 MB → **minimum 10 chips per beam** (3 for S=1, 2 each for S=2/S=4/S=8, 1 for S=16).

### Beams per 48-chip board

| Mode | DRAM (1 chip/beam) | SRAM-only (N chips/beam) |
|------|------|------|
| Binary | 48 | 48 (N=1) |
| Graded | 48 | 16 (N=3) |
| Float | 48 | 4 (N=10) |

### Power per beam (board overhead + SND)

Board overhead: ~100 W per 48-chip board (from published SpiNNaker 2 board characterisation). This is divided over the number of beams hosted.

SND power in SRAM-only mode: DRAM term replaced by SRAM term.
SRAM P_hist = BW × E_SRAM_per_byte (BW unchanged, E_mem: 0.25 pJ/16-bit word = 0.125 pJ/byte):
- Graded: 4.9 GB/s × 0.125 pJ/B = 0.61 mW
- Float: 19.5 GB/s × 0.125 pJ/B = 2.44 mW

| Configuration | SND (mW) | Board overhead (W/beam) | Total (W/beam) |
|------|------|------|------|
| Binary SRAM (1 chip, 48 beams) | 1.75 | 2.08 | **2.08** |
| Graded DRAM (1 chip, 48 beams) | 61.3 | 2.08 | **2.14** |
| Graded SRAM (3 chips, 16 beams) | 1.07 | 6.25 | **6.25** |
| Float DRAM (1 chip, 48 beams) | 244 | 2.08 | **2.32** |
| Float SRAM (10 chips, 4 beams) | 3.26 | 25.0 | **25.0** |

**Key finding**: the DRAM approach wins on power per beam for graded (×2.9 better) and float (×10.8 better) because the 100 W board overhead amortises over far more beams. The SND algorithm's DRAM power (~61 mW/244 mW per beam) is negligible against the ~2 W board overhead per beam in the DRAM configuration.

### Multi-board scaling (e.g., 64-beam telescope)

| Config | Boards needed | Board power (W) | SND power (W) | Total (W) |
|------|------|------|------|------|
| Graded DRAM | 2 (48+16 beams) | 200 | 3.9 | **204** |
| Graded SRAM | 4 (16×4 beams) | 400 | 0.07 | **400** |
| Float DRAM | 2 | 200 | 15.6 | **216** |
| Float SRAM | 16 | 1600 | 0.05 | **1600** |

DRAM approach requires 2 boards; SRAM approach requires 4–16 boards for the same 64 beams.

### Caveats and open questions

1. **Board idle power**: the 100 W figure is for a populated, active board. The actual idle draw when chips are only partially loaded (SRAM-only approach with fewer beams) may be lower. If chips power-gate unused cores, the overhead scales more linearly — this would narrow the gap. Verify with SpiNNaker 2 power management specs.

2. **Inter-chip spike routing overhead** (if splitting a beam across chips): every synapse connection crossing a chip boundary becomes an inter-chip packet. Not currently modelled. For the 5-band split (3-chip graded), only inter-band connections cross boundaries; bands are independent so this overhead is zero. For within-band splits (float S=1 across 3 chips), internal tree edges crossing chips add routing packet overhead. This argues for the per-band split as the natural multi-chip partition unit.

3. **DRAM energy uncertainty**: the 25 pJ/word LPDDR4 figure is conservative (random-access). Sequential ring-buffer access with hardware prefetch is closer to 5–10 pJ/word. At 5 pJ/word, graded DRAM P_hist = 60.8 × (5/25) = 12.2 mW/beam — makes the DRAM approach even more favourable.

4. **Bandwidth check per chip**: float mode at 19.5 GB/s is at 76% of the 25.6 GB/s LPDDR4 limit per chip. 48 beams each on their own chip → each chip stays within budget. Feasible.

5. **Northern Cross beam count**: if the NC produces only a handful of beams, a single board suffices in all configurations. The multi-beam scaling comparison is most relevant for dense aperture arrays (CHORD, SKA-Low) where the SpiNNaker 2 deployment model matters.

### Preliminary recommendation

For graded and float deployment: **1 chip per beam + DRAM**. For binary: **1 chip per beam (SRAM)** as currently modelled. The SRAM-first assumption is wrong at board scale. Revisit if (a) board idle power scales significantly with active chip count, or (b) DRAM latency proves to be a real-time constraint (unlikely given 138 μs timestep vs ~30 ns LPDDR4 latency).

---

## Known model limitations and TODO

- [ ] **E_SRAM underestimate**: 0.25 pJ/word for DTCM is below published 22 nm values (0.5–2 pJ).
      Consider raising to 0.5 pJ and citing Hoppner et al. for the 0.25 pJ figure explicitly.
- [ ] **DRAM sequential correction**: For graded/float, replace 25 pJ with 5–10 pJ for sequential
      burst access and cite the adjusted figure. This changes graded from 61 mW to ~12–25 mW.
- [ ] **Fan-out correction for P_dyn**: ×B/2 = ×4 should be applied to SND internal nodes
      (each spike is broadcast to B/2 parent fan-in slots). Currently noted as lower bound.
- [ ] **Matched filter not included**: The CCL/matched-filter stage runs on ARM cores and is
      not tracked. Estimated 100–500 mW fixed cost noted but not added to table.
- [ ] **Verify SpiNNaker 2 DTCM access energy**: Contact Dresden group or cite
      "A 1/f Noise Reduction Scheme for Compact…" (Hoppner 2021) for measured values.
