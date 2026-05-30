# NeuroFRB: Neuromorphic FRB Detection Pipeline — Architecture and Methods

## 1. Overview

NeuroFRB is a real-time Fast Radio Burst (FRB) detection pipeline designed for deployment on neuromorphic hardware. The core compute-intensive stages — spike encoding, incoherent dedispersion, and matched filtering — map directly onto the spiking neural network (SNN) execution model of chips such as Intel Loihi 2 and SpiNNaker 2. Post-detection candidate management runs on conventional CPU cores co-located with the neuromorphic device.

The pipeline ingests a raw filterbank stream (power spectrogram, shape `[n_chan × n_t]`) and produces a list of FRB candidates characterised by dispersion measure (DM), arrival time, signal-to-noise ratio (SNR), pulse width, and cluster size.

---

## 2. Pipeline Algorithm

The cold-plasma dispersion law relates the arrival time of a radio pulse at frequency $f$ to its DM via:

$$\Delta t(f) = K_\mathrm{DM} \cdot \mathrm{DM} \left( \frac{1}{f^2} - \frac{1}{f_\mathrm{top}^2} \right) \quad \mathrm{[ms]}$$

where $f$ and $f_\mathrm{top}$ are in MHz, $K_\mathrm{DM} = 4.149 \times 10^6 \ \mathrm{MHz^2 \, pc^{-1} \, cm^3 \, ms}$, and $f_\mathrm{top}$ is the top-of-band reference frequency. The total band sweep from bottom to top of band is:

$$\Delta t_\mathrm{sweep}(\mathrm{DM}) = K_\mathrm{DM} \cdot \mathrm{DM} \left( \frac{1}{f_\mathrm{bot}^2} - \frac{1}{f_\mathrm{top}^2} \right) \quad \mathrm{[ms]}$$

This quantity governs the minimum overlap required between consecutive processing chunks and grows steeply at low centre frequencies.

### 2.1 DM Trial Grid

Trial DMs follow the Heimdall/dedisp quasi-geometric spacing. Adjacent trials are separated by the DM step at which the total dispersive broadening across the band remains within a tolerance factor $\tau$ of the intrinsic pulse width $t_i$. The recurrence is:

$$\mathrm{DM}_{i+1} = \frac{b^2 \, \mathrm{DM}_i + \sqrt{-a^2 b^2 \mathrm{DM}_i^2 + (a^2 + b^2)C}}{a^2 + b^2}$$

where $a = 8.3 \, \Delta f / f_c^3$, $b^2 = a^2 N_\mathrm{chan}^2 / 16$, $C = (\delta t^2 + t_i^2)(\tau^2 - 1)$, with $\Delta f$ the channel width in MHz, $f_c$ the band centre in GHz, and $\delta t$ the sampling interval. The DM step grows roughly linearly with DM. Instrument-specific trial counts and spacings are given in Section 4.

### 2.2 Pre-Processing (CPU)

Pre-processing runs on the host CPU before data reaches the neuromorphic chip. It is optional and operates on the raw `[n_chan × n_t]` power array.

**Global channel flagging.** Channels whose time-averaged variance is a statistical outlier are identified and replaced by the per-time mean of surviving channels. Robustness against a small number of very bright channels is achieved with the median absolute deviation (MAD):

$$\hat{\sigma}_\mathrm{MAD} = 1.4826 \cdot \mathrm{median}\bigl( | \sigma_c^2 - \tilde{\sigma}^2 | \bigr)$$

where $\sigma_c^2$ is the time-averaged variance of channel $c$ and $\tilde{\sigma}^2$ is the median variance. A channel is flagged if $\sigma_c^2 > \tilde{\sigma}^2 + \kappa \hat{\sigma}_\mathrm{MAD}$, with $\kappa$ a configurable sensitivity threshold. This test is effective only for *persistently* noisy channels: a channel that is contaminated for a small fraction of the chunk produces near-normal time-averaged variance and will not be flagged.

**Windowed channel flagging.** To catch short-duration interference and ADC saturation events, the chunk is divided into non-overlapping sub-windows of $W_\mathrm{win}$ samples. The MAD-based variance test is applied independently within each sub-window, producing a two-dimensional bad mask $m(c, t) \in \{0, 1\}$ over (channel, sample) pairs rather than a one-dimensional per-channel mask. Two failure modes are detected:

- *High-variance sub-window*: impulsive RFI confined to a fraction of the chunk raises the within-window variance above the cross-channel median by more than $\kappa \hat{\sigma}_\mathrm{MAD}$.
- *Low-variance sub-window*: ADC saturation or dropout causes the channel output to become near-constant within the window, producing anomalously *low* variance — flagged by the symmetric lower tail of the same MAD test.

Flagged (channel, sub-window) cells are replaced by the per-time-sample mean of unflagged channels within the same sub-window. The sub-window length $W_\mathrm{win}$ trades detection sensitivity against statistical robustness of the within-window variance estimate; values of 1,000–8,000 samples (0.1–1 s at native rate) are typical. Events shorter than ~10% of $W_\mathrm{win}$ produce insufficient variance change to be reliably flagged and are better handled by the zero-DM filter.

**Zero-DM subtraction.** Broadband impulsive RFI appears simultaneously in all channels (DM = 0) and is removed by subtracting the instantaneous cross-channel mean:

$$s_c(t) \leftarrow s_c(t) - \frac{1}{N_\mathrm{chan}} \sum_{c'=1}^{N_\mathrm{chan}} s_{c'}(t)$$

This filter attenuates genuine FRBs at any DM when their brief simultaneous broadband arrival contributes measurably to the cross-channel mean, so it is applied selectively.

**Thresholded zero-DM subtraction.** A gentler variant preserves signal by estimating a rolling baseline via median and MAD statistics and subtracting only the excess above $\mathrm{baseline}(t) + N_\sigma \hat{\sigma}_\mathrm{baseline}$. Normal dispersed-pulse contributions to the broadband mean are too small to exceed this threshold; only anomalously bright broadband events — strong RFI bursts — trigger subtraction. The threshold multiplier $N_\sigma$ controls the trade-off between RFI suppression and dispersed-signal preservation.

### 2.3 Spike Encoding (On-Chip)

The encoding layer converts the continuous-valued power spectrogram into a spike representation compatible with SNN processing. Each channel is independently z-score normalised using a robust two-pass sigma-clipping procedure:

$$\mu_0, \sigma_0 = \mathrm{mean}(s_c),\; \mathrm{std}(s_c)$$
$$s_c^\mathrm{clip}(t) = \mathrm{clip}\!\left(s_c(t),\; \mu_0 - 5\sigma_0,\; \mu_0 + 5\sigma_0\right)$$
$$\mu_c, \sigma_c = \mathrm{mean}(s_c^\mathrm{clip}),\; \mathrm{std}(s_c^\mathrm{clip})$$
$$z_c(t) = \frac{s_c(t) - \mu_c}{\sigma_c}$$

Raw filterbank intensity follows a chi-squared distribution (sum of squared Gaussian receiver noise samples), not Gaussian. A single-pass mean/std estimate is inflated by the heavy right tail, which misaligns the effective threshold $\theta$ and allows outlier samples to generate spurious spikes. The clipping pass excludes the tail from the variance estimate while the original series is z-scored, recovering the intended Gaussian threshold significance at the cost of ~2× the compute of a single mean/std pass (see `_robust_z_score` in `encoders.py`).

Four encoding modes are supported with different sensitivity–hardware trade-offs.

**Delta encoding (default).** A spike is emitted when the normalised signal exceeds threshold $\theta$:

$$x_c(t) = \begin{cases} 1 & z_c(t) > \theta \\ 0 & \text{otherwise} \end{cases}$$

The spike rate decreases monotonically with $\theta$: for Gaussian noise (approximately recovered by the robust normalisation), the fraction of samples exceeding $\theta$ is $\tfrac{1}{2}\mathrm{erfc}(\theta/\sqrt{2})$. At $\theta = 1.0\sigma$, approximately 16% of samples produce spikes.

**Fundamental sensitivity limit of delta encoding.** The per-channel, per-sample contribution of an FRB to the z-score is approximately $\mathrm{SNR}_\mathrm{total} / \sqrt{N_\mathrm{chan}}$. For a total detection SNR of 8 and $N_\mathrm{chan} = 1024$, this is 0.25$\sigma$ — well below any practical $\theta$. Delta encoding produces no spikes from the pulse; the SND tree has nothing to accumulate, and the detection fails. This is the primary sensitivity bottleneck for faint, high-DM FRBs where the per-channel signal amplitude is sub-threshold.

**Float encoding (sensitivity ceiling).** Rather than thresholding, the full z-score value is passed as a floating-point number to the SND tree. The tree then acts as a plain delay-and-add matched filter on continuous values, recovering the full sensitivity of direct matched filtering. Float encoding is unsuitable for neuromorphic hardware (requires 32-bit data paths at every synapse) but provides the reference ceiling against which all spike encoders are benchmarked.

**Thermometer encoding (recommended).** A bank of $K$ binary spike streams is generated at uniformly spaced thresholds $(\theta_0, \theta_1, \ldots, \theta_{K-1})$, and the streams are summed to produce integer-valued outputs in $[0, K]$. Using thresholds $(0, 0.25, 0.5, 0.75, 1.0)\sigma$ with $K = 5$, even a 0.25$\sigma$ per-channel excursion fires the lowest-threshold stream. The sum is a coarsely quantised approximation to the z-score amplitude that captures sub-threshold signal information discarded by delta encoding. The hardware cost relative to delta encoding is $K$ encoding neurons and $K \times 1$-bit leaf synapses per channel, while all internal tree synapses are unchanged.

**Integrate-and-fire (IaF) encoding.** Each channel maintains an accumulator $v_c$ that integrates only the positive (rectified) z-score, incrementing by $\max(z_c(t), 0)$ at each timestep. When $v_c \geq \theta_\mathrm{IAF}$, one spike fires and $v_c$ resets to zero. For wide, faint pulses where each sample contributes a small positive z-score sustained over many consecutive timesteps, the IaF encoder fires when the accumulated within-channel signal reaches $\theta_\mathrm{IAF}$, even if no single sample exceeds a useful threshold. The typical noise firing rate is $\phi(0) / \theta_\mathrm{IAF} \approx 0.40 / \theta_\mathrm{IAF}$ fires per sample (where $\phi(0) = 1/\sqrt{2\pi}$). **IaF is not effective for narrow high-DM pulses** with within-channel width $\lesssim 2$ scrunched bins: the total accumulated charge per firing opportunity is $\approx 0.25\sigma \times W_\mathrm{bins} \ll \theta_\mathrm{IAF}$, and the channel cannot fire before the pulse passes. Signal must instead be aggregated across channels by the SND tree itself.

> **Threshold scale difference.** $\theta_\mathrm{IAF}$ is not comparable to the delta threshold $\theta$. At $\theta = 1.0$ (delta), $p_\mathrm{chan} \approx 16\%$. At $\theta_\mathrm{IAF} = 1.0$, $p_\mathrm{IAF} \approx 0.40/1.0 = 40\%$ — more than double, and sufficient to saturate the binary intermediate cascade. To match a given delta fire rate, use $\theta_\mathrm{IAF} \approx 0.40 / p_\mathrm{target}$; equivalently, $\theta_\mathrm{IAF} \approx 2.5$ matches delta at $\theta = 1.0\sigma$.

| Mode | Output range | Leaf synapses/channel | Sensitivity | Notes |
|---|---|---|---|---|
| delta | 0 or 1 | $1 \times 1$-bit | ~0.66 × float | Default; lowest cost; used in current pipeline |
| thermo | 0 to 5 | $5 \times 1$-bit | ~0.92 × float | $5\times$ leaf synapses; not used in current pipeline |
| iaf | 0 or 1 | $1 \times 1$-bit | ~0.85 × float (wide pulses) | Per-channel accumulator state |
| float | $\mathbb{R}$ | $1 \times 32$-bit | 1.0 × | Sensitivity ceiling; not deployable |

On neuromorphic hardware, encoding maps to a neuron per channel. In the multi-rate architecture, each scrunch band maintains its own encoder population operating at its scrunched time resolution; the encoders accumulate $S$ consecutive native samples before evaluating the threshold.

### 2.4 SND Dedispersion (On-Chip)

#### 2.4.1 Problem Statement

Incoherent dedispersion for DM trial $d$ computes the channel-coherent sum:

$$y_d(t) = \sum_{c=0}^{N_\mathrm{chan}-1} x_c\!\left(t - \delta_c(d)\right)$$

where $\delta_c(d) = \lfloor \Delta t(f_c, d) / \delta t \rceil \geq 0$ is the integer-rounded dispersive delay (in samples) of channel $c$ at DM $d$ relative to the top channel, and $x_c(t)$ is the spike raster. Lower-frequency channels arrive later, so $\delta_c$ is positive and the sum looks *backward* in time — each channel contributes the sample it received $\delta_c$ steps ago, which is available in the ring buffer. Computing this directly for all $N_\mathrm{DM}$ trial DMs costs $O(N_\mathrm{chan} \times N_\mathrm{DM})$ additions per time step. For a realistic pipeline ($N_\mathrm{chan} \sim 10^3$, $N_\mathrm{DM} \sim 10^3$–$10^4$), this is too expensive for real-time operation on chip.

#### 2.4.2 Existing Algorithms and Their Limitations for Neuromorphic Hardware

Two tree-based algorithms achieve $O(N_\mathrm{chan} \log N_\mathrm{chan})$ additions per time step by factoring the sum hierarchically.

**Taylor tree (de-dispersion tree).** Each node at level $\ell$ accumulates the outputs of two children shifted by $2^\ell$ samples. This achieves exact, smearing-free dedispersion. However, the inter-node delay at level $\ell$ must equal exactly $2^\ell$ native samples, so the DM step size at each level is fixed by the channel geometry and the tree level; only DM trials whose integer delays form a strict base-2 ladder are natively supported. In practice, an arbitrary DM grid requires interpolation or re-gridding, introducing either approximation or overhead. The tree is always binary (depth $\log_2 N_\mathrm{chan}$), producing deep pipelines with many inter-level spike transmissions and higher latency.

**FDMT (Fast Dispersion Measure Transform).** FDMT supports arbitrary DM grids but computes inter-band delays that are not generally integer multiples of $\delta t$. It resolves fractional delays by distributing each input spike across two adjacent output time slots using linear interpolation — each spike contributes to *two* output cells per DM trial. On neuromorphic hardware, this doubles the effective spike rate at every tree level, compounding through the pipeline and eroding the sparse-spike advantage that makes SNN dedispersion energy-efficient. FDMT is well-suited to CPU/GPU implementations that work with dense arrays; it is poorly matched to the event-driven model of neuromorphic hardware.

#### 2.4.3 The SND Algorithm

The Sparse Delay-line Graph (SND) achieves $O(N_\mathrm{chan} \log N_\mathrm{chan})$ additions per time step, supports an *arbitrary* DM trial grid (including the quasi-geometric Heimdall grid of Section 2.1), and preserves the **no-smearing property**: each input spike contributes to exactly one output cell per DM trial, at every level of the tree.

**The no-smearing property.** The delays $\delta_c(d)$ are integer by definition (equation above). Within a level-$\ell$ subtree that spans a sub-band $[f_a, f_b]$, the required inter-node delay for DM trial $d$ is:

$$\tau(d) = \lfloor K_\mathrm{DM} \cdot d \cdot (f_a^{-2} - f_b^{-2}) / \delta t \rceil \in \mathbb{Z}^+$$

Because every delay is an exact integer, each spike is shifted by a deterministic whole number of time steps. There is no fractional component to distribute across adjacent time slots; the spike lands in exactly one output cell. This is the precise sense in which SND is smearing-free: it computes the same integer-delay sum as a direct implementation of the dedispersion equation, but in $O(\log N_\mathrm{chan})$ tree levels rather than $O(N_\mathrm{chan})$ direct terms.

**Cluster partitioning (leaf level).** Channels are grouped into contiguous clusters of $C$ channels. Within each cluster, the range of dispersive delays is small enough that only a handful of distinct integer delays arise. The leaf cluster neuron for sub-DM trial $d$ reads channel $c$ at delay $\delta_c(d) - \delta_{c_0}(d)$ relative to the cluster reference channel $c_0$ and sums the $C$ shifted inputs. This is the only level that requires direct channel access; all subsequent levels operate on cluster-level aggregates.

**Tree propagation (internal levels).** Cluster outputs are fed into a multi-level aggregation tree with branching factor $B$. At each level, a node combines the outputs of $B$ children that span adjacent sub-bands:

$$y_{n,d}(t) = \sum_{i=0}^{B-1} y_{k_i, d_i}\!\left(t + \tau_i(n, d)\right)$$

where $\tau_i(n, d)$ is the integer inter-band delay for trial $d$ at child $k_i$. The number of tree levels above the leaf is:

$$L = \left\lceil \log_B N_\mathrm{clusters} \right\rceil, \quad N_\mathrm{clusters} = N_\mathrm{chan} / C$$

The root-level outputs are the fully dedispersed time series $y_d(t)$, one per DM trial.

**Complexity.** Each internal node performs $B$ additions per DM trial per time step, and there are $N_\mathrm{DM} \times L$ internal nodes in total (summed across all tree levels). The total arithmetic cost is:

$$O\!\left(N_\mathrm{DM} \times B \times \left\lceil \log_B \frac{N_\mathrm{chan}}{C} \right\rceil\right) \text{ additions per time step}$$

plus $O(N_\mathrm{chan} \times C)$ for the leaf level. For $N_\mathrm{chan} = 1024$, $C = 4$, $B = 8$, this is approximately $3 N_\mathrm{DM}$ tree levels, each costing $8 N_\mathrm{DM}$ additions — $24 N_\mathrm{DM}$ additions total for the tree, versus $1024 N_\mathrm{DM}$ for direct computation.

The branching factor $B$ controls the depth-vs-fanin tradeoff. Large $B$ gives a shallower tree (fewer inter-level spike transmissions, lower latency) at the cost of more synapses per node. Small $B$ gives deeper trees (more levels, more transmissions) with simpler node structure. On neuromorphic chips where synapse tables are substantially cheaper than inter-core communication, larger $B$ is preferred.

#### 2.4.4 SNN Mapping

The SND maps onto standard SNN primitives with no approximation:

- **Ring buffer = neuron state.** Each SND node stores its output history in a ring buffer of depth equal to the maximum delay any parent will request. On neuromorphic hardware, this is the neuron's internal state memory.
- **Integer delay = synaptic delay.** Each synapse from child to parent carries a configurable integer delay $\tau_i$. Both SpiNNaker 2 and Loihi 2 support configurable per-synapse delays as a native hardware feature. The parent neuron reads the child's history entry from $\tau_i$ timesteps ago by using a delayed synaptic connection — no additional mechanism required. **SND synapses carry no learned weight** (the tree always accumulates by 1, or passes the graded value directly); the only data field per synapse is the delay index. For the Northern Cross configuration the maximum delay is ~3000 scrunched samples (12 bits), so the delay field requires 2 bytes. Combined with a 4-byte routing key (SpiNNaker 2 hardware floor), the tight per-synapse cost is **6 bytes**, versus 8 bytes for a general SNN synapse with a weight field.
- **Accumulation = hard-reset integration.** Summing the $B$ delayed inputs is an accumulate-and-threshold step with a **hard reset** — the accumulator clears to zero after every timestep. There is no leaky membrane potential that persists between timesteps; the only persistent per-neuron state is the threshold constant. This reduces the minimum neuron state storage to: binary mode **1 byte/neuron** (4-bit accumulator + 4-bit threshold), graded mode **2 bytes/neuron** (8-bit accumulator + 4-bit threshold), float mode **8 bytes/neuron** (float32 accumulator + float32 threshold). Bit widths are rounded to hardware-natural sizes {1, 2, 4, 8} bits. Both SpiNNaker 2 (software-defined Cortex-M4F neuron model) and Loihi 2 (configurable compartment precision, 8-bit minimum) can achieve these bounds. See `snd_neuron_state_bytes()` and `snd_synapse_bytes()` in `multirate.py`.

**Fan-in / fan-out per neuron:**

| Layer | Fan-in | Fan-out |
|---|---|---|
| Encoding (IAF) | 1 (raw channel sample) | 1 (leaf cluster) |
| Leaf cluster | $C$ (channels) | $B$ (history buffer reads by level-1 parents) |
| Internal node | $B$ (child nodes) | $B$ (history buffer reads by parent nodes) |
| Root node | $B$ (child nodes) | $|\mathcal{W}|$ (the dedispersed series is read at $W$ successive times for each boxcar width $W$) |

The history buffer depth $d_n$ at node $n$ is the maximum inter-level delay applied by any of its $B$ parents:

$$d_n = \max_{p : n \in \text{children}(p)} \tau_{n \to p}(d_\mathrm{max})$$

This depth, summed over all nodes, dominates on-chip memory (Section 4).

### 2.5 Multi-Rate Architecture

#### 2.5.1 Motivation

Intra-channel dispersion smearing broadens each pulse within a single frequency channel by:

$$\tau_\mathrm{smear}(\mathrm{DM}) = K_\mathrm{DM} \cdot \mathrm{DM} \cdot \frac{\Delta f}{f_c^3} \quad \mathrm{[ms]}$$

where $\Delta f$ is the channel width and $f_c$ the channel centre frequency, both in MHz. When $\tau_\mathrm{smear}$ exceeds the native sample time $\delta t$, the pulse is unresolvable at native resolution. A matched filter of width $\tau_\mathrm{smear}/\delta t$ must be applied to recover the pulse, but this accumulates $\tau_\mathrm{smear}/\delta t$ noise samples for every signal sample. Because SNR scales as $W^{-1/2}$ for a boxcar of width $W > W_\mathrm{pulse}$, the sensitivity degrades as $(\tau_\mathrm{smear}/\delta t)^{1/2}$.

The smearing scale grows as $\tau_\mathrm{smear} \propto \mathrm{DM} / f_c^3$: it is severe at low centre frequencies and high DM, and mild at high frequencies and low DM. A single time resolution is therefore suboptimal across the full DM search range.

#### 2.5.2 Time-Scrunching

The solution is to match the time resolution to the smearing scale at each DM. For a DM range where $\tau_\mathrm{smear} \approx S \cdot \delta t$, averaging $S$ consecutive native samples before encoding reduces the smeared pulse to approximately 1 scrunched sample, making it resolvable by the matched filter. The SNR gain over native-resolution processing of the same DM range is $\sqrt{S}$.

**Scrunch band criterion.** The SND applies integer delays in units of the scrunched time resolution $\delta t_S = S \cdot \delta t$. For a channel whose true dispersive delay is not an exact multiple of $\delta t_S$, the quantisation error is at most $\pm\,\delta t_S / 2$. If this error exceeds the effective pulse width, the pulse contribution from many channels is displaced into an adjacent scrunched bin, splitting the coherent channel sum and degrading sensitivity. The condition for reliable alignment is:

$$S \cdot \delta t \;\leq\; \tau_\mathrm{eff}(\mathrm{DM}) = \sqrt{\tau_\mathrm{smear}(\mathrm{DM})^2 + W_\mathrm{min}^2}$$

where $\tau_\mathrm{eff}$ is the effective pulse width (intrinsic width $W_\mathrm{min}$ and intra-channel smearing added in quadrature) and $S$ is the largest power of 2 satisfying the inequality. The band boundaries are the DMs at which $\tau_\mathrm{eff}$ reaches successive powers of 2 in sample units:

$$\tau_\mathrm{eff}(\mathrm{DM}_k) = 2^k \cdot \delta t \quad \Longrightarrow \quad \tau_\mathrm{smear}(\mathrm{DM}_k) = \sqrt{(2^k \delta t)^2 - W_\mathrm{min}^2}$$

Band $k$ uses scrunch factor $S_k = 2^k$ and covers $[\mathrm{DM}_{k-1}, \mathrm{DM}_k)$. For $W_\mathrm{min} = 0$ this simplifies to $\tau_\mathrm{smear}(\mathrm{DM}_k) = 2^k \delta t$, which assigns the smallest $S$ consistent with the quantisation constraint and limits the quantisation error to $\pm 25\%$ of the smearing at every band boundary. An earlier formulation used $\tau_\mathrm{smear} = S \cdot \delta t$ as the boundary, which over-scrunched by a factor of 2 and allowed quantisation errors up to $\pm 50\%$ — sufficient to displace a substantial fraction of channel contributions into the wrong scrunched bin for narrow pulses.

The number of bands and their DM boundaries are instrument-dependent (Section 4).

**Sensitivity constraint on maximum scrunch factor.** As $S$ increases the effective time resolution decreases. For a narrow pulse spanning $W$ native samples, the number of scrunched bins is $W_S = W / S$. When $W_S < 2$, the matched filter has only 1–2 bins to accumulate over, limiting peak SNR. A configurable maximum scrunch factor $S_\mathrm{max}$ caps the auto-derived band assignments: no band uses $S > S_\mathrm{max}$ regardless of the smearing criterion. At DM = 891.5 pc cm⁻³ for the Northern Cross, the unconstrained auto-derived value is $S = 8$, which maps a 1.57 ms pulse to 1.4 scrunched bins. Capping at $S_\mathrm{max} = 4$ yields 2.83 scrunched bins, allowing a $W = 2$ boxcar to improve SNR by $\sqrt{2} \approx 1.41\times$. The cost is approximately $2\times$ higher compute in the affected high-DM bands.

#### 2.5.3 Hardware Realisation

Each scrunch band runs an independent SND tree at its own scrunched rate $\delta t_S = S \cdot \delta t$. The trees operate in parallel: the raw data stream is broadcast to all encoder populations simultaneously. On neuromorphic hardware, parallelism is natural — each band maps to an independent neural population with its own time-constant parameter. Candidate times at the scrunched rate are converted back to native samples before cross-band merging (Section 2.8).

### 2.6 Matched Filtering (On-Chip)

Following dedispersion, each dedispersed time series $y_d(t)$ is passed through a bank of boxcar matched filters of varying widths $W$. The SNR for width $W$ at time $t$ is:

$$\mathrm{SNR}_d(t, W) = \frac{\displaystyle\sum_{t'=t}^{t+W-1} y_d(t') - \mu_d W}{\sigma_d \sqrt{W}}$$

where $\mu_d$ and $\sigma_d$ are the per-row mean and standard deviation of $y_d$. Both are computed in a single O(N) pass with online variance accumulation. The output SNR plane retains the maximum over all tested widths:

$$\mathrm{SNR}_d(t) = \max_{W \in \mathcal{W}} \, \mathrm{SNR}_d(t, W)$$

**DM-scaled width set.** Because the SND accumulates rounding errors at each tree level (up to $\delta t / 2$ per level), the effective pulse width at the root slightly exceeds the physical pulse width. The set $\mathcal{W}$ is therefore extended at high DM to include widths proportional to the dispersive sweep, ensuring coverage of artificially broadened pulses. The base width set and the DM-scaling coefficient are configurable parameters (Section 4).

**Hardware mapping.** Each boxcar is computed as a running sum using a binary partial-sum tree with $\log_2 W$ stages. Fan-in at each summation node = 2; fan-out = 2. The depth of the matched-filter layer scales logarithmically with the maximum tested width.

#### 2.6.1 Binary Intermediate Mode: Statistics Mismatch

When binary intermediate activations are enabled (non-zero `leaf_threshold` or `internal_threshold`), the SND output is sparse and approximately binary: most entries are 0, with a small fraction of 1s at rate $p \ll 1$. The standard SNR formula then has a critical failure mode.

For a row with per-sample fire rate $p$, the natural per-row standard deviation is:

$$\sigma_d = \sqrt{p(1-p)} \approx \sqrt{p} \quad (p \ll 1)$$

For the operating point $\theta_\mathrm{enc} = 1.5\sigma$, $K_\mathrm{leaf} = 2$, $K_\mathrm{int} = 2$ with the tree structure of the Northern Cross ($N_\mathrm{chan} = 1024$, $C = 4$, $B = 8$), the cascade analysis gives $p \approx 0.015\%$, so $\sigma_d \approx 0.012$. For an isolated single-fire noise event in a boxcar of width $W = 64$:

$$\mathrm{SNR}_\mathrm{noise} = \frac{1 - p \cdot 64}{0.012 \times \sqrt{64}} \approx \frac{1}{0.012 \times 8} \approx 10.4$$

This equals or exceeds the typical detection threshold. The expected number of noise fires in a chunk is $p \times N_\mathrm{DM} \times N_t \approx 0.00015 \times 1000 \times 65{,}536 \approx 10{,}000$, each producing a ~10$\sigma$ detection: the resulting false positive count matches the 12,000+ candidates observed empirically. Note that the SNR formula is mathematically correct — a single fire in a W=64 window with background rate $p = 0.015\%$ is genuinely a ~10$\sigma$ fluctuation from the Binomial distribution — but the threshold of 10 calibrated for float mode does not correspond to the same false alarm rate under binary statistics.

#### 2.6.2 Per-Row Sigma Floor

The fix is to floor the per-row sigma at a minimum value $\sigma_\mathrm{floor}$ before computing the SNR:

$$\hat{\sigma}_d = \max\!\left(\sigma_d,\; \sigma_\mathrm{floor}\right)$$

With $\sigma_\mathrm{floor} = 0.15$ (active only when binary intermediate mode is detected, i.e. when the natural per-row $\sigma_d < 0.15$):

| Event type | count (W=64) | $\hat{\sigma}_d$ | SNR |
|---|---|---|---|
| Isolated noise fire | 1 | 0.15 | 0.8 |
| 3-fire noise coincidence | 3 | 0.15 | 2.5 |
| Real FRB at 40% fire rate | ≈26 | 0.15 | 21 |
| Real FRB at 40% fire rate | ≈26 | (no floor, $\sigma=0.012$) | 270 |

The floor suppresses isolated noise fires below the detection threshold while preserving real FRBs, which produce clusters of many fires and are easily detectable. The float-mode rows (natural $\sigma \approx 0.8$–1.0) are unaffected since the floor never activates.

The floor corresponds to requiring roughly $\sigma_\mathrm{floor} \times \Theta \times \sqrt{W}$ fires in a width-$W$ boxcar to register a detection. For $\sigma_\mathrm{floor} = 0.15$, $\Theta = 10$, $W = 64$: the detection requires $\approx 12$ fires out of 64 samples (19% fire rate), corresponding to a minimum per-channel signal amplitude of $\approx 1.5\sigma$ above the encoder threshold, roughly equivalent to a float-mode SNR of $\sim$15.

In practice the floor introduces a modest sensitivity reduction for binary mode relative to float mode: pulses detectable at float SNR $\approx 10$ require binary SNR $\approx 15$–20 (depending on boxcar width). This is the inherent cost of binarising intermediate activations and is independent of the floor value; the floor merely calibrates the detection threshold to the correct false alarm rate.

**Hardware-native equivalent.** The sigma floor is the correct model for the CPU simulation, which works in SNR space. On actual neuromorphic hardware, the dedispersed output in binary mode is a stream of spike events; the matched filter naturally works in *count* space rather than SNR space. The hardware-native equivalent of the sigma floor is a per-DM, per-width minimum spike-count threshold $K_d(W)$ configured once during chip setup:

$$K_d(W) = \left\lceil \sigma_\mathrm{floor} \cdot \Theta \cdot \sqrt{W} + p_d \cdot W \right\rceil$$

For $\sigma_\mathrm{floor} = 0.15$, $\Theta = 8$, $W = 64$, $p_d \approx 0$: $K_d = \lceil 9.6 \rceil = 10$ fires. A detection fires when the boxcar count meets or exceeds this integer threshold — a single comparator operation per timestep, with no division or square root. This is strictly simpler than the float-mode SNR normalisation and maps directly onto the native threshold-neuron primitive of SNN hardware (see Section 2.9, Stage 9).

### 2.7 Candidate Detection

A detection is declared at position $(d, t)$ in the SNR plane when $\mathrm{SNR}_d(t) > \Theta$ for a configurable detection threshold $\Theta$. The above-threshold binary mask is morphologically closed to bridge small gaps caused by integer-delay quantisation across adjacent DM trials, then connected-component labelling (CCL) identifies contiguous islands in the 2D DM–time plane.

Each island is characterised by its peak SNR and location $(d^\star, t^\star)$, the DM grid value $\mathrm{DM}_{d^\star}$, the corresponding arrival time, the boxcar width $W^\star$ achieving peak SNR, and the island area in pixels (a proxy for detection confidence). Islands with fewer than a configurable minimum area (`MINIMUM_MEMBERS` pixels) are discarded. A value of 5–10 pixels is appropriate for sensitivity to faint events while rejecting isolated single-pixel noise excursions; larger values (50+) improve purity at the cost of missing small islands from real FRBs near the detection threshold.

**Boxcar width in the multi-rate pipeline.** Candidate boxcar widths are estimated at the scrunched time resolution of each band. Before reporting, they are converted to native samples by multiplying by $S$: a scrunched width of $W_S$ bins at scrunch factor $S$ corresponds to $W = S \cdot W_S$ native samples, and the reported `boxcar_log2` is recomputed as $\lfloor \log_2 W \rceil$. For example, a band with $S = 4$ and a scrunched width of 2 bins has native width 8 samples and `boxcar_log2 = 3`, not the scrunched value of 1.

**Hardware mapping.** Thresholding is a per-neuron comparison, trivial on any neuromorphic device. Full CCL requires global connectivity across the 2D plane, which does not map efficiently onto local neuromorphic routing fabrics. On-chip, it is approximated by lateral inhibition (non-maximum suppression): output neurons suppress neighbours within a radius matching the expected island size, propagating only local maxima. This is sufficient for well-separated detections; the full software CCL is applied on the CPU for quality (Section 2.8). The inhibitory fan-out per neuron scales with the suppression radius.

### 2.8 Post-Processing (CPU)

**CCL (full quality).** Candidate islands from the on-chip approximation are re-analysed in software using full connected-component labelling on the CPU, allowing accurate characterisation of overlapping or complex islands.

**Cross-band candidate merging.** A bright FRB triggers sidelobe detections in bands adjacent to its true DM band, because the SND's integer-delay rounding causes leakage across the DM grid. Sidelobe candidates are merged using a greedy SNR-sorted algorithm: candidates are processed in descending SNR order; each un-seeded candidate absorbs all other candidates within configurable DM and time tolerances. The highest-SNR candidate is retained as the group representative.

**Temporal coincidence veto.** Broadband RFI produces simultaneous detections across the full DM axis, while a genuine FRB is concentrated within a narrow DM range determined by its true DM and the SND sidelobe extent. Candidates within a sliding time window are examined; if the span of DM values (in pc cm⁻³) in the window exceeds `VETO_MIN_DM_SPAN_PC`, all candidates in that window are vetoed. The threshold is chosen so that the wide DM spread of full-band RFI is vetoed while the narrow DM spread of FRB sidelobes is not.

The veto uses physical DM values (pc cm⁻³) rather than per-band DM trial indices. After multi-band merging, each candidate's `dm_idx` field is a local index within its originating band (e.g. 0–558 for the S=4 band covering 628–1255 pc cm⁻³), making index-based span comparisons across bands meaningless. Broadband RFI spanning all bands produces a DM value spread of $\sim$2990 pc cm⁻³ ($\approx$ the full search range); real FRB sidelobes cluster within $\lesssim$50 pc cm⁻³. A threshold of 500 pc cm⁻³ catches all events spanning more than ~17% of the search range while preserving FRBs.

The threshold must be set with care when the detection threshold is lowered to improve sensitivity. At lower thresholds, marginal noise candidates near the true DM of an FRB can appear within the same veto window. A 500 pc cm⁻³ span is conservative and safe for thresholds down to $\sim$5.5$\sigma$; a narrower value (e.g. 200 pc cm⁻³) increases veto aggressiveness at the risk of collateral removal of bright FRBs with many sidelobes.

**Candidate matching (evaluation only).** For offline evaluation against known injections, candidates are matched to injections using one-to-one greedy assignment sorted by candidate SNR. Each injection and each candidate is claimed at most once, ensuring the number of true positives cannot exceed the number of injections.

### 2.9 Processing Stage Hardware Map

The table below covers every stage from raw filterbank input to final candidate list. The **Device** column uses three values:

- **Host CPU** — conventional x86/Arm processor running the pipeline software; operates on buffered chunks, not sample-by-sample.
- **On-chip SNN** — the neuromorphic neurocore fabric; executes one timestep per scrunched sample in event-driven fashion; supports spike routing, configurable per-synapse integer delays, ring-buffer neuron state, and threshold comparisons.
- **On-chip ARM** — the embedded Arm co-processor cores co-located with the neurocore fabric (Arm M4F on SpiNNaker 2, Lakemont x86 on Loihi 2); runs C code, supports fixed- and floating-point arithmetic, reads/writes neurocore state.

The **Mode variation** column describes how the stage differs between graded/float mode and binary intermediate mode (`leaf_threshold` > 0 or `internal_threshold` > 0).

---

| # | Stage | Device | Operation | Data in → out | Key hardware primitive | Mode variation |
|---|---|---|---|---|---|---|
| 1 | **Channel flagging** | Host CPU | MAD variance test per channel; flag and replace outlier (channel, sub-window) cells with cross-channel mean | float32 [C × T] raw chunk → float32 [C × T] cleaned + bad_mask [C × W_sub] | General-purpose array arithmetic | Identical in both modes |
| 2 | **Zero-DM subtraction** | Host CPU | Subtract instantaneous cross-channel mean (full) or thresholded excess above rolling baseline (thresholded) | float32 [C × T] cleaned → float32 [C × T] | Running mean / MAD baseline | Identical; optional stage |
| 3 | **Encoder calibration** | Host CPU | 2-pass sigma-clip on recent history → per-channel (μ_c, σ_c); write parameters to on-chip neuron configuration registers | float32 history buffer → (μ_c, σ_c) register values | CPU memory write to chip config bus; done once per chunk (~seconds cadence), not per-sample | Identical; calibration period is independent of encoding mode |
| 4 | **Spike encoding** | On-chip SNN | z-score threshold comparison (delta) or integrate-and-fire accumulation (IAF) | float32 z-score per (channel, timestep) → binary spike {0, 1} per (channel, timestep) | IaF neuron with configurable threshold θ; optional membrane accumulator and hard reset (IAF) | Float mode: full 32-bit z-score forwarded without thresholding; all subsequent tree synapses are 32-bit |
| 5 | **SND leaf cluster** | On-chip SNN | Sum C = 4 channel spikes at DM-specific integer delays δ_c(d) relative to cluster reference; one output per (cluster, DM-config, timestep) | Binary spikes from C channels, read from ring buffers at delays {δ_c(d)} → integer count ∈ [0, C] | Ring-buffer neuron state; **configurable per-synapse integer delay** (the key SND primitive); hard-reset accumulation at end of each timestep | Float mode: accumulate floats |
| 6 | **Leaf binarisation** | On-chip SNN | Fire if cluster sum ≥ K_leaf; else quiescent | Integer [0, C] → binary spike {0, 1} | Threshold neuron (step activation at K_leaf) | **Graded mode: stage omitted** — integer count propagates directly to level 1. Binary mode only. |
| 7 | **SND internal tree** (×L levels) | On-chip SNN | At each of L levels: sum B child outputs at DM-specific integer delays; propagate accumulated sum upward | Integer or binary from level below, read from ring buffers at delays {τ_i(n, d)} → integer sum ∈ [0, B^L'] or binary | Ring-buffer neuron state per level per node; per-synapse integer delay; accumulation | Float mode: floating-point accumulation through all L levels. Binary mode: integer accumulation between each binarisation stage |
| 8 | **Internal binarisation** (after each tree level) | On-chip SNN | Fire if accumulated level-L sum ≥ K_int | Integer sum → binary spike {0, 1} | Threshold neuron | **Graded mode: omitted** — integer or float propagates. Binary mode only; applied independently at every tree level |
| 9 | **Boxcar accumulation** (matched filter stage 1) | On-chip SNN | Sliding window spike count (or float sum) over dedispersed time series; evaluated for multiple widths W simultaneously | Binary spikes (or floats) per (DM, timestep) → integer counts (or float sums) per (DM, W, timestep) | Binary mode: shift-register spike counter or ring-buffer accumulator — pure integer, O(1) per timestep per width. Float mode: running cumulative sum, requires FP | Binary mode is simpler and cheaper: counting spikes requires no arithmetic beyond an increment and decrement |
| 10 | **Detection threshold** (matched filter stage 2) | On-chip SNN (binary) / On-chip ARM (float) | Binary mode: compare spike count to pre-configured integer threshold K_d(W) per DM row. Float mode: compute SNR = (sum − μW) / (σ√W) and compare to Θ | Integer counts or float sums → binary above-threshold mask per (DM, W, timestep) | **Binary mode: integer comparator** — K_d(W) pre-configured per (DM, W) at setup time; no division or square root at runtime. Float mode: ARM core with FP division + comparator; μ, σ estimated per chunk | Binary mode is entirely on-chip and requires only integer logic. Float mode requires the co-processor. See Section 2.6.2 for K_d formula |
| 11 | **Non-maximum suppression** (on-chip approximation) | On-chip SNN | Lateral inhibition: a detected neuron at (DM, t) sends inhibitory spikes to neighbours within a configured (ΔDM, Δt) radius; only un-suppressed detections propagate off-chip | Sparse detection events per (DM, timestep) → sparser set of local-maxima events | Inhibitory synaptic connections between DM-adjacent neurons; configurable inhibition radius and weight | Identical structure; inhibition radius tuned to expected island size in DM–time plane |
| 12 | **Full CCL** | Host CPU | Connected-component labelling on 2D above-threshold SNR plane; characterise each island by peak SNR, centroid, extent, member count | 2D binary mask + SNR plane [N_DM × N_t] → list of Candidate structs | `scipy.ndimage.label` / software CCL; O(N_DM × N_t) | Identical. On-chip NMS (Stage 11) provides a coarse approximation; this stage provides accurate island characterisation |
| 13 | **Scrunched → native time** | Host CPU | Multiply sample_number, first_sample, last_sample, pulse_width_samples by scrunch factor S for each band's candidates | Per-band candidates (scrunched sample units) → candidates (native sample units) | Integer multiply | Identical |
| 14 | **Cross-band merging** | Host CPU | Sort candidates by descending SNR; greedy group: each un-seeded candidate absorbs all within (ΔDM_tol, Δt_tol); retain highest-SNR representative | All-band candidate list → deduplicated list | Sort + O(N²) proximity scan | Identical |
| 15 | **Temporal coincidence veto** | Host CPU | Sliding time window; compute physical DM span (max − min, pc/cm³) of all candidates in window; veto all if span ≥ 500 pc/cm³ | Candidate list with (time_s, dm) → vetoed candidate list | Time-sort + range query; uses physical DM values, not per-band indices | Identical. DM span threshold is independent of encoding mode or number of bands |

---

**Key observations**

*Stages 1–3 are off-chip setup*, not real-time computation. The neuromorphic chip receives pre-calibrated encoding parameters (μ, σ per channel) written once per chunk; the on-chip encoding neurons simply apply them.

*Stages 4–8 are purely SNN*, operating on integer spike counts through configurable per-synapse delays and threshold neurons — the core neuromorphic primitives. No floating-point is required anywhere in the SND tree in binary or graded mode. In binary mode (Stages 6 and 8 active), every node output is {0, 1}; in graded mode (`graded_cap > 0`), nodes accumulate integer counts capped at `graded_cap` — the cap must exceed the expected noise-level accumulation at the root to avoid saturation (see Section 2.10 for the cap-to-bit-width mapping). Float mode (Stages 6 and 8 omitted) propagates full float32 and requires the co-processor for threshold normalisation.

*Stage 10 is the key bifurcation between modes.* In binary mode, the detection threshold is a pre-configured integer comparison executable on-chip with no co-processor involvement. In float mode, the co-processor computes the per-row variance estimate and SNR normalisation. The binary mode pipeline from encoding through detection (Stages 4–11) is therefore implementable entirely within the SNN neurocore fabric, with the host CPU only needed for calibration (Stage 3) and post-processing (Stages 12–15).

*Stages 12–15 are CPU post-processing* over a sparse list of O(tens to thousands) candidates per chunk. Their latency is negligible compared to the dedispersion chunk duration (8–14 s for the Northern Cross).

### 2.10 On-Chip Power Estimation

The neuromorphic power advantage of the SND pipeline arises from event-driven execution: a neuron that does not fire consumes negligible dynamic power. However, a complete power budget must include all energy components that occur regardless of firing activity.

#### 2.10.1 Multi-Component Energy Model

The `PowerModel` dataclass (`neurofrb/power.py`) defines five energy constants:

| Component | Formula | Dominant when? |
|---|---|---|
| **Dynamic (synaptic)** | $N \times r \times f_S \times E_\mathrm{spike}$ | High fire rate (graded mode) |
| **Static leakage** | $N \times f_S \times E_\mathrm{leak}$ | Always; negligible on modern SNN chips |
| **Neuron-state SRAM** | $N \times f_S \times E_\mathrm{SRAM}$ | Low fire rates (binary mode); ring-buffer + accumulator r/w every timestep |
| **History SRAM** | $W_\mathrm{buf} \times f_S \times E_\mathrm{SRAM,hist}$ | Binary mode at Northern Cross if buffer fits on-chip |
| **History DRAM** | $W_\mathrm{buf} \times f_S \times E_\mathrm{DRAM}$ | Graded mode, or when buffer exceeds on-chip SRAM capacity |

where $N$ is the neuron count for the stage, $r$ is the mean fire rate, $f_S = 1000 / \delta t_S$ is the sample rate in Hz, and $W_\mathrm{buf}$ is the history ring-buffer size in addressable words (word width depends on tree mode — see below).

All power values are in watts: multiply energy in pJ by $f_S$ by count and by $10^{-12}$.

**Hardware reference points:**

| Platform | $E_\mathrm{spike}$ (pJ) | $E_\mathrm{leak}$ (pJ/n/ts) | $E_\mathrm{SRAM}$ (pJ/n/ts) | On-chip SRAM |
|---|---|---|---|---|
| SpiNNaker 2 | 10–50 | ~0.2 | ~0.5 | 19 MB (152 × 128 KB) |
| Loihi 2 | 5–10 | ~0.05 | ~0.1 | ~0.96 MB (120 × 8 KB) |
| SRAM history | — | — | ~0.25 pJ/word | Word = 1/4/32 bits for binary/graded/float |
| DRAM (LPDDR4) | — | — | ~25 pJ/word | Same word-size dependence |

Use `PowerModel.spinnaker2()` or `PowerModel.loihi2()` for hardware-specific estimates.

**SRAM vs DRAM boundary.** The model checks whether the total history buffer fits within `PowerModel.on_chip_sram_bytes`. If it fits, it uses `history_sram_pj_per_word` (≈ 0.25 pJ/word, 100× cheaper than DRAM); otherwise it uses `history_dram_pj_per_word` (≈ 25 pJ/word). This distinction is critical: the key question for both binary and graded mode is whether the reduced-size buffer fits on-chip.

**History buffer bit-width (three tree modes).** The SND tree operates in one of three modes selected by the `graded_cap`, `leaf_threshold`, and `internal_threshold` parameters:

| Mode | Parameter | Node output | Bits/sample | ~Buffer size (NC, 5-band) | Fits in SpiNNaker 2 SRAM? |
|---|---|---|---|---|---|
| **A — Binary** | `leaf_threshold > 0` or `internal_threshold > 0` | {0, 1} | 1-bit packed | ~4.6 MB | Yes (< 19 MB) |
| **B — Graded (cap ≤ 15)** | `graded_cap ≤ 15`, thresholds = 0 | 0 … cap (4-bit) | 4-bit packed | ~18.2 MB | Marginal (~19 MB) |
| **B — Graded (cap = 128)** | `graded_cap = 128`, thresholds = 0 | 0 … 128 (8-bit) | 8-bit | ~36.3 MB | No (DRAM) |
| **C — Float** | all zero | float32 | 32-bit | ~145 MB | No (DRAM) |

**How the buffer size is computed.** Each SND node maintains one ring buffer per DM config (one per DM trial assigned to that node). The depth of each ring buffer is the maximum inter-level shift any parent node will ever read from it, derived exactly from the tree structure via `compute_neuron_history_depths()`. The total bytes for a node across all its $M$ configs is:

$$\text{bytes}_\text{node} = \sum_{m=1}^{M} \left\lceil \frac{d_m \times b_\text{out}}{8} \right\rceil$$

where $d_m$ is the ring buffer depth (in scrunched samples) for DM config $m$ and $b_\text{out}$ is the bits-per-sample for the tree mode. The $\lceil \cdot / 8 \rceil$ rounds each ring buffer to the nearest byte independently — ring buffers for different DM configs cannot share the same byte because they are accessed via independent pointers. The input-spike ring buffer (one bit per channel per sample, mode-independent) is computed separately as $\lceil N_\text{chan} \times d_\text{cluster} / 8 \rceil$ bytes.

**Bit-packing feasibility.** Packing binary (1-bit) or graded (4-bit) outputs sub-byte requires bit-masking at read/write. This is feasible on both target platforms: Loihi 2 natively supports 1-bit compartment state; SpiNNaker 2 ARM cores handle it in software with shift-and-mask instructions. The hardware word size is still the minimum addressable unit (1 byte), so each ring buffer is byte-aligned at its start — only within a single ring buffer are bits packed.

**Graded cap selection.** The cap must exceed the expected noise-level accumulation at the root to avoid constant saturation (zero output variance → undefined SNR). For branching factor $B = 8$, cluster size $C = 4$, and encoder fire rate $p$, the expected root accumulation is approximately $B^{L-1} \times C \times p$ where $L$ is the number of tree levels. At $p = 0.15$ (encoder threshold $1\sigma$) and $L = 3$: expected $\approx 64 \times 4 \times 0.15 \approx 38$. Cap $= 15$ (4-bit) saturates at level 2 and above; cap $= 128$ (8-bit) provides sufficient headroom. The bit-width of the history buffer is determined automatically as $b_\text{out} = \lceil \log_2(\text{cap} + 1) \rceil$ rounded up to the nearest hardware-natural width $\{1, 2, 4, 8\}$ bits (computed by `_round_to_hw_bits()` in `multirate.py`).

**SRAM distribution across chips.** On SpiNNaker 2, the 19 MB is a single flat on-chip SRAM pool shared across all 152 ARM PEs via the on-chip interconnect. The entire history buffer is accessible to all PEs without going off-chip, provided the total fits within 19 MB. Binary mode (4.6 MB) comfortably fits; graded mode with cap = 128 (36.3 MB) does not and requires DRAM access. On Loihi 2, SRAM is distributed per neurocore (128 cores, each with ~8 KB local SRAM). Each neuron's ring buffer lives in its core's private SRAM; the 960 KB aggregate (120 × 8 KB) is not a shared pool. Even binary mode (4.6 MB) far exceeds the Loihi 2 aggregate on-chip SRAM and requires on-package DRAM. The SRAM boundary check in `PowerModel` is therefore primarily meaningful for SpiNNaker 2.

Binary mode is the only configuration that achieves both correct detection (no saturation) and on-chip SRAM storage on SpiNNaker 2, enabling the 100× power reduction from SRAM vs DRAM access.

**Relation to fan-out.** The dynamic term counts one energy unit per spike per neuron (fan-out = 1). The precise cost is proportional to the actual fan-out: each spike traverses one synapse per post-synaptic target. For SND internal nodes with branching factor $B$, the actual cost is higher by a factor of $B/2$ on average. Treat the reported dynamic power as a lower bound and multiply by $B/2$ (typically ×4 for $B = 8$) for an upper bound.

**DRAM dominance (float mode).** The history ring-buffer (Section 2.9) is read every scrunched timestep regardless of firing activity. For Northern Cross float mode (~145 MB, 32-bit words at 7.25 kHz):

$$P_\mathrm{DRAM} \approx 36.3 \times 10^6 \;\mathrm{words} \times 7246 \;\mathrm{Hz} \times 25 \;\mathrm{pJ} \times 10^{-12} \approx 6.6 \;\mathrm{W}$$

This dwarfs all dynamic and leakage terms at binary operating points ($p_\mathrm{root} \approx 0.015\%$), where the dynamic power is $\lesssim 1$ mW. Moving the history buffer to on-chip SRAM (binary mode, ~4.6 MB) is therefore the highest-leverage architectural optimisation — the only NC mode that fits on SpiNNaker 2's 19 MB on-chip SRAM without DRAM access.

#### 2.10.2 Hardware Accuracy Notes

The model gives order-of-magnitude estimates. The following known sources of error should be understood when interpreting the output:

**What the model gets right:**
- Dynamic power is a true lower bound (fan-out underestimate aside).
- History buffer memory (bytes) is exact, computed from the actual SND tree structure via `compute_neuron_history_depths()`.
- The SRAM/DRAM boundary check is correct at the system level.
- The GPU reference comparison (duty-cycle-adjusted power) is methodologically sound.

**Known underestimates:**
- *Fan-out × B/2*: internal node dynamic power should be multiplied by $B/2$ (≈ ×4 for $B = 8$). The model explicitly notes this and labels the dynamic total as a lower bound.
- *Bus width padding*: the model assumes 1-byte addressable access for sub-byte packed storage. Physical memory controllers typically access 32-bit or 64-bit words; a 1-byte ring-buffer read still pays for a full cache-line or bus transaction. The sub-byte sizes are therefore optimistic lower bounds on effective access energy.
- *Matched filter power*: the MF is tracked as a stage but its hardware implementation (partial-sum tree) has higher fan-in than modelled; the MF dynamic power is also a lower bound.

**Known missing terms:**
| Term | Typical magnitude | Notes |
|---|---|---|
| Network-on-chip (NoC) | 5–20% of dynamic | Spike routing across the mesh fabric |
| Clock distribution | 50–200 mW/chip | Fixed overhead; dominates at low fire rates |
| I/O (off-chip data bus) | 10–50 mW | Filterbank ingestion and candidate output |
| ARM co-processor | 100–500 mW | CCL, calibration, control code |
| Memory controller | 10–50 mW | DRAM/SRAM interface overhead |

**Leakage model caveat (SpiNNaker 2).** The `leakage_pj_per_neuron_per_ts` constant models per-neuron transistor sub-threshold leakage. On SpiNNaker 2, the dominant quiescent power source is actually ARM M4F core idle power (~4 mW/core × 152 cores ≈ 600 mW chip-level), not per-neuron leakage. The per-neuron leakage term in the model therefore underestimates system idle power by roughly two orders of magnitude. However, idle ARM power is a fixed system overhead independent of the pipeline configuration; it is best tracked separately as part of the ARM co-processor budget rather than per-neuron.

#### 2.10.3 Tracked Stages

`PowerTracker` (`neurofrb/power.py`) accumulates per-stage statistics across all chunks. Each stage is identified by a string label:

| Stage label | Neurons counted | Fires counted |
|---|---|---|
| `Encoder (S=k)` | $N_\mathrm{chan}$ | Nonzero elements in encoder output |
| `SND (S=k) L0` | Configs at leaf level | Nonzero in leaf-cluster output arrays |
| `SND (S=k) L1` … `Lm` | Configs at level $m$ | Nonzero in level-$m$ output arrays |
| `MF (S=k)` | $N_\mathrm{DM} \times N_\mathrm{boxcar}$ | Nonzero root-plane cells × $N_\mathrm{boxcar}$ |

History ring-buffers are registered separately via `record_dram_buffer()` and appear as DRAM entries in `full_report()`. They are registered automatically when `power_tracker` is passed to `process_filterbank_stream_multirate()`.

#### 2.10.4 Sensitivity to Encoding Mode and Tree Mode

| Tree mode | Encoder mode / $\theta$ | Encoder $r$ | SND L0 $r$ | Root $r$ | Dominant cost |
|---|---|---|---|---|---|
| C — Float | delta, $\theta = 1.0\sigma$ | ~16% | ~50% | ~50% | DRAM (float, ~77 MB off-chip) |
| C — Float | delta, $\theta = 1.5\sigma$ | ~7% | ~23% | ~23% | DRAM |
| C — Float | thermo (5 streams) | ~80% | ~99% | ~99% | Dynamic + DRAM (not used in current pipeline) |
| B — Graded (cap=128) | delta, $\theta = 1.5\sigma$ | ~7% | ~23% | count ≤ 128 | DRAM (8-bit, ~36.3 MB, off-chip) |
| A — Binary | delta, $\theta = 1.5\sigma$, $K=2$ | ~7% | ~2.3% | ~0.015% | SRAM (1-bit packed, ~4.6 MB, on-chip ✓) |

Binary mode (mode A) is the only configuration that achieves both correct detection (no saturation) and on-chip SRAM storage on SpiNNaker 2. Graded mode with a cap large enough to avoid saturation ($\geq 128$ for $B=8$, $C=4$, $L=3$) requires 8-bit history buffers (~36.3 MB) that exceed SpiNNaker 2's 19 MB on-chip SRAM, negating its power advantage over float mode. A smaller cap (e.g.\ cap=15) would fit on-chip but saturates the tree at level 2+ when the expected noise accumulation exceeds the cap.

#### 2.10.5 Usage

```python
from neurofrb import PowerTracker, PowerModel

tracker = PowerTracker()
candidates = process_filterbank_stream_multirate(
    reader, orchestrator, power_tracker=tracker
)
# Full breakdown: dynamic + leakage + SRAM + DRAM history buffer
print(tracker.full_report(PowerModel.spinnaker2()))

# Programmatic access (dynamic only, backward-compatible)
stats = tracker.to_dict(energy_per_spike_pj=10.0)
print(f"Dynamic power lower bound: {stats['_total_power_mw']:.4f} mW per beam")
```

The `--energy-per-spike` CLI flag controls the dynamic energy constant; the remaining `PowerModel` constants use their defaults. Set `--energy-per-spike 0` to skip the power report entirely. The tracker can also be passed to `process_filterbank_stream()` (single-rate) and directly to `run_snd()`. `power_tracker=None` (the default) has zero overhead.

---

## 3. Design Decisions

**Why SND rather than FDMT or Taylor tree?**
FDMT distributes each spike across two output time slots to handle fractional delays. On neuromorphic hardware, this doubles the effective spike rate per tree level, compounding through the pipeline and negating the energy advantage of sparse spiking. The Taylor tree is smearing-free but is restricted to a binary tree and a power-of-2-spaced DM grid, limiting both the achievable depth-vs-latency tradeoff and the DM grid flexibility. The SND achieves smearing-free dedispersion with an arbitrary DM grid and configurable branching factor, enabling shallow trees and Heimdall-compatible quasi-geometric DM grids simultaneously.

**Why incoherent rather than coherent dedispersion?**
Coherent dedispersion requires phase-preserving voltage data and per-DM-trial complex heterodyne operations. Neither the data format (intensity filterbank) nor the SNN execution model is suited to this. Incoherent dedispersion on power data is natively compatible with the spike encoding framework and is the standard approach in real-time FRB search pipelines.

**Why multi-rate rather than single-rate?**
Intra-channel smearing scales as $\mathrm{DM} / f_c^3$, which is severe at low centre frequencies. A single time resolution can recover the optimal SNR only for pulses whose intrinsic width equals the smearing scale; all other DMs lose sensitivity. Multi-rate scrunching adapts the time resolution to the smearing at each DM, recovering $\sqrt{S}$ in SNR at scrunch factor $S$ relative to single-rate processing. The gain compounds with DM and is most important at low centre frequencies where smearing is largest.

**Why is CCL on the CPU rather than on-chip?**
Full CCL requires global connectivity across the 2D DM–time plane, which does not map onto the local routing fabrics of current neuromorphic chips. The on-chip lateral inhibition approximation fails when two events overlap in the DM–time plane (e.g. simultaneous RFI and FRB). The CPU CCL step costs negligible latency relative to the multi-second chunk duration imposed by the dispersive sweep.

**Branching factor tradeoff.**
The branching factor $B$ controls the depth-vs-fanin tradeoff: larger $B$ yields shallower trees (fewer inter-level transmissions, lower latency, less cumulative integer-delay rounding error) but higher per-node fan-in (more synapses per neuron). On chips where synapse tables are cheaper than inter-core communication — which is the case for both SpiNNaker 2 and Loihi 2 — large $B$ is preferred. The exact optimum depends on the ratio of synapse cost to communication cost for a given chip, and should be tuned at deployment time.

**Scrunch band criterion: quantisation over smearing.**
An earlier design derived scrunch factor $S$ from the condition $\tau_\mathrm{smear} = S \cdot \delta t$ (smearing fills one scrunched bin). This was motivated by the observation that scrunching beyond the smearing scale provides no additional temporal resolution. However, it ignored the effect of the integer-delay quantisation intrinsic to the SND: the per-channel alignment error is ±$S\delta t/2$, which under the old rule equalled ±$\tau_\mathrm{smear}/2$ — up to 50% of the pulse width at each band boundary, and 76–82% for the final (highest-DM) band.

The corrected criterion (Section 2.5.2) instead selects the largest $S$ such that $S \cdot \delta t \leq \tau_\mathrm{eff}$, limiting the quantisation error to ±25% of the effective pulse width at every standard boundary. This halves all scrunch factor assignments (e.g. DM = 1276 pc cm⁻³ moves from $S = 16$ to $S = 8$) and eliminates the $S = 32$ band for the Northern Cross DM range, reducing the number of bands from 6 to 5. The computational cost rises by approximately 2× in the high-DM bands; the corresponding sensitivity gain is particularly important for narrow pulses ($W \lesssim \delta t_S$) whose alignment across channels was most severely degraded by the old criterion.

---

## 4. Instrument Configurations

### 4.1 Northern Cross (Medicina, Italy — P-band, ~408 MHz)

#### 4.1.1 Parameters

| Parameter | Value |
|---|---|
| Centre frequency | ~408 MHz |
| Bandwidth | 16 MHz |
| Number of channels | 1024 |
| Channel width | ~15.6 kHz |
| Native time resolution | 0.138 ms |
| DM search range | 10 – 3000 pc cm⁻³ |

#### 4.1.2 Search Parameters

| Parameter | Value | Notes |
|---|---|---|
| SND cluster size $C$ | 4 | Matches SpiNNaker 2 QPE tile |
| SND branching factor $B$ | 8 | 3-level tree for 256 clusters |
| Encode mode | delta | Single threshold stream |
| Encoding threshold $\theta$ | 1.0$\sigma$ | |
| Max scrunch factor $S_\mathrm{max}$ | 4 | Prevents over-scrunching of narrow pulses |
| Detection threshold $\Theta$ | 5.5$\sigma$ | Lower to 8.0 when using binary intermediate mode (see below) |
| CCL closing element | 9 × 9 | Bridges inter-trial gaps |
| Minimum island members | 5 | |
| Boxcar base widths $\mathcal{W}_\mathrm{base}$ | {1,2,4,…,512} samples | |
| DM-scale smearing factor $\alpha$ | 0.1 | Sets $W_\mathrm{max}$ growth with DM |
| MF sigma floor $\sigma_\mathrm{floor}$ | 0.15 | Applied in binary mode only; see Section 2.6.2 |
| Merge DM tolerance | 20 pc cm⁻³ | Cross-band sidelobe merging |
| Merge time tolerance | 200 ms | |
| Veto time window | 100 ms | |
| Veto DM-span threshold | 500 pc cm⁻³ | ~17% of full 10–3000 range; uses physical DM values |
| Channel flagging $\kappa$ | 5 | |

**Binary intermediate mode parameters.** When binarising SND intermediate nodes (`leaf_threshold`, `internal_threshold` > 0), the SNR calibration differs from graded/float mode because the DM-time plane is sparse binary rather than near-Gaussian. The verified operating point for the Northern Cross is:

| Parameter | Value | Effect |
|---|---|---|
| Encoding threshold $\theta$ | 1.5$\sigma$ | ~6.7% per-channel fire rate |
| Leaf threshold $K_\mathrm{leaf}$ | 2 | Cluster fires if ≥2 of 4 channels active |
| Internal threshold $K_\mathrm{int}$ | 2 | Node fires if ≥2 of 8 children active |
| MF sigma floor $\sigma_\mathrm{floor}$ | 0.15 | Suppresses isolated-fire false positives |
| Detection threshold $\Theta$ | 8.0$\sigma$ | Calibrated for binary mode statistics |
| Minimum island members | 5 | |

Root fire rate under this setting: $p_\mathrm{root} \approx 0.015\%$ (theoretical Gaussian cascade). Real data with chi-squared filterbank noise gives a somewhat higher rate; the robust two-pass sigma-clipping at the encoder (Section 2.3) keeps the effective $\theta$ aligned with the intended Gaussian significance despite the non-Gaussian input distribution.

#### 4.1.3 DM Trial Grid

Using the Heimdall/dedisp recurrence with smearing tolerance $\tau = 1.05$ and nominal pulse width $t_i = 40 \, \mu\mathrm{s}$, the grid contains **3435 trials** over 10–3000 pc cm⁻³. The spacing grows from ~0.09 pc cm⁻³ at DM = 10 to ~3.7 pc cm⁻³ at DM = 2500. The fine spacing at low DM reflects the 408 MHz centre frequency: the smearing per unit DM is $K_\mathrm{DM} \cdot \Delta f / f_c^3 \propto f_c^{-3}$, which is $(1420/408)^3 \approx 42$ times larger per pc cm⁻³ at 408 MHz than at 1.4 GHz. More smearing per DM unit means smaller DM steps are required to keep the inter-trial broadening within the tolerance $\tau$, hence more trials over the same DM range.

The temporal coherence length (band sweep at maximum DM) is:

$$\Delta t_\mathrm{sweep}(3000) \approx 5870 \ \mathrm{ms} \approx 42{,}500 \ \mathrm{native\ samples}$$

This is the minimum overlap between successive processing chunks. At 1.4 GHz with the same 16 MHz bandwidth the equivalent value is ~140 ms. The large sweep dominates the memory and latency budget of the Northern Cross pipeline.

#### 4.1.4 Scrunch Bands

Applying the quantisation criterion of Section 2.5.2 with $W_\mathrm{min} = 0$ gives five bands:

| Band | $S$ | $\delta t_S$ (ms) | DM range (pc cm⁻³) | Quant. error at boundary |
|---|---|---|---|---|
| 0 | 1 | 0.138 | 10 – 290 | ±25% of smearing |
| 1 | 2 | 0.277 | 290 – 580 | ±25% |
| 2 | 4 | 0.554 | 580 – 1160 | ±25% |
| 3 | 8 | 1.107 | 1160 – 2320 | ±25% |
| 4 | 16 | 2.214 | 2320 – 3000 | ±39% |

The final band (Band 4) covers a reduced DM range where the smearing does not quite reach $16 \cdot \delta t$; its boundary quantisation error rises to ±39%.

**Effect of minimum pulse width.** If the search targets FRBs with intrinsic widths no smaller than $W_\mathrm{min}$, the boundaries shift to where $\tau_\mathrm{eff} = S \cdot \delta t$. For $W_\mathrm{min} = 0.57$ ms (a representative narrow pulse at 408 MHz):

| Band | $S$ | DM range (pc cm⁻³) | Quant. error / $\tau_\mathrm{eff}$ at boundary |
|---|---|---|---|
| 0 | 4 | 10 – 994 | ±25% |
| 1 | 8 | 994 – 2242 | ±25% |
| 2 | 16 | 2242 – 3000 | ±38% |

Bands with $S < W_\mathrm{min}/\delta t$ are omitted because the pulse width alone already satisfies the quantisation constraint regardless of DM; using larger $S$ improves computational efficiency without degrading alignment. **This is the root cause of sensitivity loss for narrow-pulse, high-DM events**: placing a 0.57 ms pulse in the old $S = 16$ band (from the former smearing-only criterion) produced a quantisation error of ±82% of the effective pulse width, causing roughly half of all channels to contribute their spike to the wrong scrunched bin.

At DM = 1276 pc cm⁻³ (Band 3, $S = 8$ under the new criterion), intra-channel smearing is $\tau_\mathrm{smear} \approx 1.22$ ms; the effective width for a 0.57 ms pulse is $\tau_\mathrm{eff} \approx 1.34$ ms. The scrunched bin $\delta t_S = 1.11$ ms is narrower than $\tau_\mathrm{eff}$, so the pulse spans $\approx 1.2$ scrunched bins and the quantisation error (±0.55 ms) is ±41% of $\tau_\mathrm{eff}$ — a substantial but recoverable alignment loss, compared to ±82% in the old assignment.

#### 4.1.5 Real-Time Clock Constraint

For real-time operation, the neuromorphic chip must complete one timestep of the Band-$k$ pipeline within $\delta t_k = S_k \times 0.138$ ms. The most demanding band is Band 0 ($S = 1$, $\delta t = 138$ µs).

**Compute check.** Band 0 contains 37,987 SND neurons. Distributed across 152 SpiNNaker 2 cores, each core handles ~250 neurons. At 300 MHz, 250 neuron updates require ~10 µs — well within 138 µs. The bottleneck is not arithmetic but synchronization.

**SpiNNaker 2 synchronization constraint.** SpiNNaker 2 uses a global barrier at the end of every timestep to guarantee spike delivery before the next step begins. The minimum achievable timestep with global synchronization is approximately 200–500 µs (router propagation latency across the chip mesh), **exceeding the 138 µs requirement of Band 0**. Mitigation options:

- *Raise minimum scrunch factor to $S = 2$*: $\delta t = 276$ µs, within the synchronization window. Sacrifices sensitivity for DMs 10–145 pc cm⁻³.
- *Quasi-asynchronous local operation*: Process Band 0 within a single QPE tile using local message-passing, bypassing the global barrier. Non-standard but has been demonstrated on SpiNNaker (original).
- *FPGA front-end for Band 0*: An FPGA handles native-rate dedispersion up to DM ≈ 145 pc cm⁻³; SpiNNaker 2 handles Bands 1–5.

Bands 1–5 ($\delta t \geq 276$ µs) are within reach of standard SpiNNaker 2 synchronization.

**Loihi 2.** Loihi 2's neurocore fabric uses configurable per-timestep scheduling without a global barrier. Timesteps as short as a few microseconds are achievable. The 138 µs requirement of Band 0 is comfortably within Loihi 2's capability; all six bands can run in real time.

#### 4.1.6 Resource Utilisation

The full 5-band pipeline (encoding + SND trees, excluding matched filter and detection) requires:

| Resource | Value |
|---|---|
| Total encoding neurons | 5 120 |
| Total SND neurons | 138 880 |
| Total SND synapses (delta) | 1 007 880 |
| History buffer — binary (1-bit packed/entry)¹ | ~4.6 MB |
| History buffer — graded cap=15 (4-bit/entry)¹ | ~18.2 MB |
| History buffer — graded cap=128 (8-bit/entry)¹ | ~36.3 MB |
| History buffer — float (32-bit/entry)¹ | ~145 MB |
| Spike input buffer (1-bit/sample, all modes) | ~8 KB |
| SND neuron/synapse memory² | ~5.9 MB |
| **Total — binary mode** | **~10.5 MB** |
| **Total — graded cap=15** | **~24.1 MB** |
| **Total — float mode** | **~151 MB** |

¹ Each DM config's ring buffer is byte-rounded independently: $\sum_m \lceil d_m \times b_\text{out} / 8 \rceil$ bytes per node, summed across all nodes and bands. See Section 2.10 for the formula.
² Tight bounds: 1 B/neuron (binary), 2 B/neuron (graded), 8 B/neuron (float); 6 B/synapse across all modes (4 B routing key + 2 B delay, no weight field). Computed by `snd_neuron_state_bytes()` and `snd_synapse_bytes()` in `multirate.py`.

Per-band breakdown (history buffer shown for binary 1-bit / graded 4-bit / float 32-bit):

| Band ($S$) | DM range | SND neurons | SND synapses | Hist: bin | Hist: grad(15) | Hist: float |
|---|---|---|---|---|---|---|
| 1 | 10–289 | 57 532 | 432 120 | 1.46 MB | 5.77 MB | 46.0 MB |
| 2 | 290–578 | 21 183 | 159 052 | 0.94 MB | 3.74 MB | 29.8 MB |
| 4 | 579–1156 | 21 427 | 160 916 | 0.95 MB | 3.77 MB | 30.1 MB |
| 8 | 1157–2311 | 21 514 | 161 620 | 0.96 MB | 3.79 MB | 30.3 MB |
| 16 | 2312–3002 | 5 904 | 55 052 | 0.29 MB | 1.12 MB | 9.0 MB |

The matched filter and detection layers add approximately 9 000 neurons and 20 000 synapses.

**Encoding-mode synapse scaling.** SND synapses are partitioned into *leaf synapses* (level-0 connections from encoder neurons to the first cluster layer) and *internal synapses* (levels 1+ tree-to-tree connections). Only leaf synapses scale with the encoding mode; internal synapses are determined entirely by the tree topology and DM grid and are independent of the encoder.

| Encoding mode | Leaf synapse multiplier | Internal synapses |
|---|---|---|
| delta | 1× | unchanged |
| thermo (5 streams) | 5× | unchanged |
| iaf | 1× | unchanged |
| float | 1× (32-bit width) | unchanged |

Switching from delta to thermo encoding increases total synapses by a factor of approximately $1 + 4 \times f_\mathrm{leaf}$, where $f_\mathrm{leaf}$ is the fraction of synapses that are leaf-level. For the Northern Cross pipeline this fraction is small (leaf clusters are narrow in DM space), so the total synapse count increase is modest despite the 5× leaf multiplier. The `resource_summary()` function reports the leaf/internal split and the encoding-adjusted total for any configured encode mode.

**Current limitations.**

*History buffer memory.* The float-mode history buffer (~145 MB) is the dominant cost. Each tree node stores up to $d_n$ samples (Section 2.4.4), and $d_n \propto K_\mathrm{DM} \cdot \mathrm{DM} / f_c^2$. At 408 MHz the delays per unit DM are $(1420/408)^2 \approx 12\times$ larger than at 1.4 GHz, so the buffer is 12× larger than a comparable high-frequency pipeline for the same DM search range. In binary mode (1-bit packed, ~4.6 MB total), the buffer fits within SpiNNaker 2's 19 MB on-chip SRAM; Band 0 alone requires 1.46 MB.

*Processing chunk size.* The 42,500-sample minimum overlap (5.87 s) forces chunk sizes of 60,000–100,000 samples (8–14 s) in practice, setting the minimum detection latency. Limiting the DM search to 1000 pc cm⁻³ would reduce the sweep to ~14,200 samples (1.96 s) and cut the chunk size by 3×.

*Integer-delay quantisation.* Each tree level accumulates a rounding error of up to $\delta t_S / 2$. Across 4 levels, the matched filter peak can be shifted by up to $2\delta t_S$. The DM-scaled width set (parameter $\alpha$) partially compensates. More fundamentally, the per-channel alignment error of ±$\delta t_S / 2$ is large relative to the effective pulse width for narrow pulses (see Section 4.1.4); the corrected scrunch band criterion (Section 2.5.2) bounds this error to ±25% of the effective pulse width across most of the DM range.

*Off-chip CCL.* CCL is implemented in software. On-chip lateral inhibition may suppress or merge candidates when multiple events overlap.

**Potential improvements.**

*~~Reduce history buffer bitwidth~~* (**implemented**). The history buffer uses mode-appropriate precision: 1-bit packed (binary), $\lceil\log_2(\text{cap}+1)\rceil$ bits rounded to a hardware-natural width (graded, cap-dependent), or 32-bit (float). Neuron state and synapse delay fields similarly use tight bit widths; see the resource table footnote and `multirate.py:snd_neuron_state_bytes()`, `snd_synapse_bytes()`.

*DM grid coarsening.* Spacings as fine as 0.09 pc cm⁻³ near DM = 10 are finer than needed for extragalactic FRBs. A coarser grid at low DM would reduce Band 0 neuron count proportionally.

*Event-driven sparse history.* At $\theta = 1.0\sigma$, ~16% of samples spike. Storing only non-zero history entries would reduce the effective history buffer by ~6×, at the cost of more complex on-chip indexing.

#### 4.1.7 SpiNNaker 2 Mapping

SpiNNaker 2 is manufactured by IMEC in 22 nm FD-SOI. Each chip contains 152 Arm M4F cores grouped in QPE tiles of 4 cores. Each core supports ~1000 neurons and ~16,000 synapses in a typical SNN workload.

The $C = 4$ cluster partitioning aligns naturally with the QPE tile: one QPE tile processes one leaf cluster. With 138,880 SND neurons at ~1000 neurons/core, the SND trees require approximately **139 cores** (~1 SpiNNaker 2 chip). Including matched filtering and detection, the full pipeline is estimated at **~1–2 SpiNNaker 2 chips** by neuron count. In binary mode the total memory footprint is ~10.5 MB (4.6 MB history + 5.9 MB neuron/synapse), fitting comfortably within a single chip's 19 MB shared on-chip SRAM pool. Graded mode with cap=128 (36.3 MB history) exceeds the on-chip limit and requires DRAM access.

Band 0 ($\delta t = 138$ µs) has the deepest ring buffers (1.46 MB in binary). The SpiNNaker 2 global synchronization constraint (Section 4.1.5) may require Band 0 to use quasi-asynchronous local operation or an FPGA front-end.

#### 4.1.8 Intel Loihi 2 Mapping

Intel Loihi 2 (Intel 4 process, 31 mm²) contains 1 million programmable neuron compartments and 120 neurocore tiles, each with 8 KB local SRAM, plus on-package LPDDR4 DRAM accessible via Lakemont management cores. The chip supports configurable per-synapse delays, directly matching the SND delay-line requirement.

With ~144,000 total neurons (SND + encoding + detection), the pipeline fits within a **single Loihi 2 chip** by neuron count. Loihi 2's SRAM is distributed per core (128 cores × 8 KB each = 960 KB aggregate), and each neuron's ring buffer lives in its core's private SRAM — the 4.6 MB binary history buffer far exceeds the entire aggregate and must be offloaded to on-package DRAM regardless of mode. Under this arrangement the pipeline fits on **1 Loihi 2 chip**. All five bands can run in real time (Section 4.1.5). The SRAM/DRAM boundary in `PowerModel.loihi2()` therefore has no bearing on binary vs graded choice for this platform — both require DRAM access.

---

## 5. Data Flow Summary

```
[Filterbank stream]
        │
        ▼ (CPU)
[Pre-processing: channel flagging, zero-DM subtraction]  ← optional
        │
        ▼ (on-chip, broadcast to all bands)
┌───────────────────────────────────────────────────────────┐
│  Band S=S_0         Band S=S_1   ...   Band S=S_K          │
│  Encoding            Encoding           Encoding           │
│  (N_chan neurons)    (N_chan)           (N_chan)            │
│       │                  │                  │              │
│  SND tree            SND tree          SND tree            │
│  (DM_0–DM_1)         (DM_1–DM_2)       (DM_{K-1}–DM_K)   │
│       │                  │                  │              │
│  Boxcar MF           Boxcar MF         Boxcar MF           │
│       │                  │                  │              │
│  Threshold + NMS     Threshold + NMS   Threshold + NMS     │
└───────────────────────────────────────────────────────────┘
        │ (sparse candidate lists from on-chip NMS, per band)
        ▼ (CPU)
[Full CCL on per-band candidate regions]
        │
        ▼ (CPU)
[Cross-band merging]
        │
        ▼ (CPU)
[Temporal coincidence veto]
        │
        ▼
[Candidate list: SNR, DM, time, width, members]
```

For the Northern Cross configuration (Section 4.1), $K = 6$ bands with $S \in \{1,2,4,8,16,32\}$ and DM boundaries 10–145–289–578–1157–2313–3000 pc cm⁻³.
