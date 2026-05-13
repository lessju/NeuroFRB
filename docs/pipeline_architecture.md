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

The encoding layer converts the continuous-valued power spectrogram into a spike representation compatible with SNN processing. Each channel is independently z-score normalised:

$$z_c(t) = \frac{s_c(t) - \mu_c}{\sigma_c}$$

where $\mu_c$ and $\sigma_c$ are the mean and standard deviation of channel $c$ over the current processing chunk. Four encoding modes are supported with different sensitivity–hardware trade-offs.

**Delta encoding (default).** A spike is emitted when the normalised signal exceeds threshold $\theta$:

$$x_c(t) = \begin{cases} 1 & z_c(t) > \theta \\ 0 & \text{otherwise} \end{cases}$$

The spike rate decreases monotonically with $\theta$: for Gaussian noise, the fraction of samples exceeding $\theta$ is $\tfrac{1}{2}\mathrm{erfc}(\theta/\sqrt{2})$. At $\theta = 1.0\sigma$, approximately 16% of samples produce spikes.

**Fundamental sensitivity limit of delta encoding.** The per-channel, per-sample contribution of an FRB to the z-score is approximately $\mathrm{SNR}_\mathrm{total} / \sqrt{N_\mathrm{chan}}$. For a total detection SNR of 8 and $N_\mathrm{chan} = 1024$, this is 0.25$\sigma$ — well below any practical $\theta$. Delta encoding produces no spikes from the pulse; the SDG tree has nothing to accumulate, and the detection fails. This is the primary sensitivity bottleneck for faint, high-DM FRBs where the per-channel signal amplitude is sub-threshold.

**Float encoding (sensitivity ceiling).** Rather than thresholding, the full z-score value is passed as a floating-point number to the SDG tree. The tree then acts as a plain delay-and-add matched filter on continuous values, recovering the full sensitivity of direct matched filtering. Float encoding is unsuitable for neuromorphic hardware (requires 32-bit data paths at every synapse) but provides the reference ceiling against which all spike encoders are benchmarked.

**Thermometer encoding (recommended).** A bank of $K$ binary spike streams is generated at uniformly spaced thresholds $(\theta_0, \theta_1, \ldots, \theta_{K-1})$, and the streams are summed to produce integer-valued outputs in $[0, K]$. Using thresholds $(0, 0.25, 0.5, 0.75, 1.0)\sigma$ with $K = 5$, even a 0.25$\sigma$ per-channel excursion fires the lowest-threshold stream. The sum is a coarsely quantised approximation to the z-score amplitude that captures sub-threshold signal information discarded by delta encoding. The hardware cost relative to delta encoding is $K$ encoding neurons and $K \times 1$-bit leaf synapses per channel, while all internal tree synapses are unchanged.

**Integrate-and-fire (IaF) encoding.** Each channel maintains an accumulator $v_c$ that integrates only the positive (rectified) z-score, incrementing by $\max(z_c(t), 0)$ at each timestep. When $v_c \geq \theta_\mathrm{IAF}$, one spike fires and $v_c$ resets to zero. For wide, faint pulses where each sample contributes a small positive z-score sustained over many consecutive timesteps, the IaF encoder fires when the accumulated within-channel signal reaches $\theta_\mathrm{IAF}$, even if no single sample exceeds a useful threshold. The typical noise firing rate is $\phi(0) / \theta_\mathrm{IAF} \approx 0.40 / \theta_\mathrm{IAF}$ fires per sample (where $\phi(0) = 1/\sqrt{2\pi}$). **IaF is not effective for narrow high-DM pulses** with within-channel width $\lesssim 2$ scrunched bins: the total accumulated charge per firing opportunity is $\approx 0.25\sigma \times W_\mathrm{bins} \ll \theta_\mathrm{IAF}$, and the channel cannot fire before the pulse passes. Signal must instead be aggregated across channels by the SDG tree itself.

| Mode | Output range | Leaf synapses/channel | Sensitivity | Notes |
|---|---|---|---|---|
| delta | 0 or 1 | $1 \times 1$-bit | ~0.66 × float | Baseline; lowest cost |
| thermo | 0 to 5 | $5 \times 1$-bit | ~0.92 × float | Recommended; $5\times$ leaf synapses |
| iaf | 0 or 1 | $1 \times 1$-bit | ~0.85 × float (wide pulses) | Per-channel accumulator state |
| float | $\mathbb{R}$ | $1 \times 32$-bit | 1.0 × | Sensitivity ceiling; not deployable |

On neuromorphic hardware, encoding maps to a neuron per channel (and per stream for thermo). In the multi-rate architecture, each scrunch band maintains its own encoder population operating at its scrunched time resolution; the encoders accumulate $S$ consecutive native samples before evaluating the threshold.

### 2.4 SDG Dedispersion (On-Chip)

#### 2.4.1 Problem Statement

Incoherent dedispersion for DM trial $d$ computes the channel-coherent sum:

$$y_d(t) = \sum_{c=0}^{N_\mathrm{chan}-1} x_c\!\left(t - \delta_c(d)\right)$$

where $\delta_c(d) = \lfloor \Delta t(f_c, d) / \delta t \rceil \geq 0$ is the integer-rounded dispersive delay (in samples) of channel $c$ at DM $d$ relative to the top channel, and $x_c(t)$ is the spike raster. Lower-frequency channels arrive later, so $\delta_c$ is positive and the sum looks *backward* in time — each channel contributes the sample it received $\delta_c$ steps ago, which is available in the ring buffer. Computing this directly for all $N_\mathrm{DM}$ trial DMs costs $O(N_\mathrm{chan} \times N_\mathrm{DM})$ additions per time step. For a realistic pipeline ($N_\mathrm{chan} \sim 10^3$, $N_\mathrm{DM} \sim 10^3$–$10^4$), this is too expensive for real-time operation on chip.

#### 2.4.2 Existing Algorithms and Their Limitations for Neuromorphic Hardware

Two tree-based algorithms achieve $O(N_\mathrm{chan} \log N_\mathrm{chan})$ additions per time step by factoring the sum hierarchically.

**Taylor tree (de-dispersion tree).** Each node at level $\ell$ accumulates the outputs of two children shifted by $2^\ell$ samples. This achieves exact, smearing-free dedispersion. However, the inter-node delay at level $\ell$ must equal exactly $2^\ell$ native samples, so the DM step size at each level is fixed by the channel geometry and the tree level; only DM trials whose integer delays form a strict base-2 ladder are natively supported. In practice, an arbitrary DM grid requires interpolation or re-gridding, introducing either approximation or overhead. The tree is always binary (depth $\log_2 N_\mathrm{chan}$), producing deep pipelines with many inter-level spike transmissions and higher latency.

**FDMT (Fast Dispersion Measure Transform).** FDMT supports arbitrary DM grids but computes inter-band delays that are not generally integer multiples of $\delta t$. It resolves fractional delays by distributing each input spike across two adjacent output time slots using linear interpolation — each spike contributes to *two* output cells per DM trial. On neuromorphic hardware, this doubles the effective spike rate at every tree level, compounding through the pipeline and eroding the sparse-spike advantage that makes SNN dedispersion energy-efficient. FDMT is well-suited to CPU/GPU implementations that work with dense arrays; it is poorly matched to the event-driven model of neuromorphic hardware.

#### 2.4.3 The SDG Algorithm

The Sparse Delay-line Graph (SDG) achieves $O(N_\mathrm{chan} \log N_\mathrm{chan})$ additions per time step, supports an *arbitrary* DM trial grid (including the quasi-geometric Heimdall grid of Section 2.1), and preserves the **no-smearing property**: each input spike contributes to exactly one output cell per DM trial, at every level of the tree.

**The no-smearing property.** The delays $\delta_c(d)$ are integer by definition (equation above). Within a level-$\ell$ subtree that spans a sub-band $[f_a, f_b]$, the required inter-node delay for DM trial $d$ is:

$$\tau(d) = \lfloor K_\mathrm{DM} \cdot d \cdot (f_a^{-2} - f_b^{-2}) / \delta t \rceil \in \mathbb{Z}^+$$

Because every delay is an exact integer, each spike is shifted by a deterministic whole number of time steps. There is no fractional component to distribute across adjacent time slots; the spike lands in exactly one output cell. This is the precise sense in which SDG is smearing-free: it computes the same integer-delay sum as a direct implementation of the dedispersion equation, but in $O(\log N_\mathrm{chan})$ tree levels rather than $O(N_\mathrm{chan})$ direct terms.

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

The SDG maps onto standard SNN primitives with no approximation:

- **Ring buffer = neuron state.** Each SDG node stores its output history in a ring buffer of depth equal to the maximum delay any parent will request. On neuromorphic hardware, this is the neuron's internal state memory — a buffer already present in the hardware model.
- **Integer delay = synaptic delay.** Each synapse from child to parent carries a configurable integer delay $\tau_i$. Both SpiNNaker 2 and Loihi 2 support configurable per-synapse delays as a native hardware feature. The parent neuron reads the child's history entry from $\tau_i$ timesteps ago by using a delayed synaptic connection — no additional mechanism required.
- **Accumulation = membrane integration.** Summing the $B$ delayed inputs is the standard leaky integrate-and-fire accumulation step (here with unit weights and no leak).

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

**Scrunch band criterion.** The SDG applies integer delays in units of the scrunched time resolution $\delta t_S = S \cdot \delta t$. For a channel whose true dispersive delay is not an exact multiple of $\delta t_S$, the quantisation error is at most $\pm\,\delta t_S / 2$. If this error exceeds the effective pulse width, the pulse contribution from many channels is displaced into an adjacent scrunched bin, splitting the coherent channel sum and degrading sensitivity. The condition for reliable alignment is:

$$S \cdot \delta t \;\leq\; \tau_\mathrm{eff}(\mathrm{DM}) = \sqrt{\tau_\mathrm{smear}(\mathrm{DM})^2 + W_\mathrm{min}^2}$$

where $\tau_\mathrm{eff}$ is the effective pulse width (intrinsic width $W_\mathrm{min}$ and intra-channel smearing added in quadrature) and $S$ is the largest power of 2 satisfying the inequality. The band boundaries are the DMs at which $\tau_\mathrm{eff}$ reaches successive powers of 2 in sample units:

$$\tau_\mathrm{eff}(\mathrm{DM}_k) = 2^k \cdot \delta t \quad \Longrightarrow \quad \tau_\mathrm{smear}(\mathrm{DM}_k) = \sqrt{(2^k \delta t)^2 - W_\mathrm{min}^2}$$

Band $k$ uses scrunch factor $S_k = 2^k$ and covers $[\mathrm{DM}_{k-1}, \mathrm{DM}_k)$. For $W_\mathrm{min} = 0$ this simplifies to $\tau_\mathrm{smear}(\mathrm{DM}_k) = 2^k \delta t$, which assigns the smallest $S$ consistent with the quantisation constraint and limits the quantisation error to $\pm 25\%$ of the smearing at every band boundary. An earlier formulation used $\tau_\mathrm{smear} = S \cdot \delta t$ as the boundary, which over-scrunched by a factor of 2 and allowed quantisation errors up to $\pm 50\%$ — sufficient to displace a substantial fraction of channel contributions into the wrong scrunched bin for narrow pulses.

The number of bands and their DM boundaries are instrument-dependent (Section 4).

**Sensitivity constraint on maximum scrunch factor.** As $S$ increases the effective time resolution decreases. For a narrow pulse spanning $W$ native samples, the number of scrunched bins is $W_S = W / S$. When $W_S < 2$, the matched filter has only 1–2 bins to accumulate over, limiting peak SNR. A configurable maximum scrunch factor $S_\mathrm{max}$ caps the auto-derived band assignments: no band uses $S > S_\mathrm{max}$ regardless of the smearing criterion. At DM = 891.5 pc cm⁻³ for the Northern Cross, the unconstrained auto-derived value is $S = 8$, which maps a 1.57 ms pulse to 1.4 scrunched bins. Capping at $S_\mathrm{max} = 4$ yields 2.83 scrunched bins, allowing a $W = 2$ boxcar to improve SNR by $\sqrt{2} \approx 1.41\times$. The cost is approximately $2\times$ higher compute in the affected high-DM bands.

#### 2.5.3 Hardware Realisation

Each scrunch band runs an independent SDG tree at its own scrunched rate $\delta t_S = S \cdot \delta t$. The trees operate in parallel: the raw data stream is broadcast to all encoder populations simultaneously. On neuromorphic hardware, parallelism is natural — each band maps to an independent neural population with its own time-constant parameter. Candidate times at the scrunched rate are converted back to native samples before cross-band merging (Section 2.8).

### 2.6 Matched Filtering (On-Chip)

Following dedispersion, each dedispersed time series $y_d(t)$ is passed through a bank of boxcar matched filters of varying widths $W$. The SNR for width $W$ at time $t$ is:

$$\mathrm{SNR}_d(t, W) = \frac{\displaystyle\sum_{t'=t}^{t+W-1} y_d(t') - \mu_d W}{\sigma_d \sqrt{W}}$$

where $\mu_d$ and $\sigma_d$ are the mean and noise standard deviation of $y_d$. The noise is estimated robustly from the MAD of the dedispersed series: $\sigma_d = 1.4826 \cdot \mathrm{median}(|y_d - \tilde{y}_d|)$. The output SNR plane retains the maximum over all tested widths:

$$\mathrm{SNR}_d(t) = \max_{W \in \mathcal{W}} \, \mathrm{SNR}_d(t, W)$$

**DM-scaled width set.** Because the SDG accumulates rounding errors at each tree level (up to $\delta t / 2$ per level), the effective pulse width at the root slightly exceeds the physical pulse width. The set $\mathcal{W}$ is therefore extended at high DM to include widths proportional to the dispersive sweep, ensuring coverage of artificially broadened pulses. The base width set and the DM-scaling coefficient are configurable parameters (Section 4).

**Hardware mapping.** Each boxcar is computed as a running sum using a binary partial-sum tree with $\log_2 W$ stages. Fan-in at each summation node = 2; fan-out = 2. The depth of the matched-filter layer scales logarithmically with the maximum tested width.

### 2.7 Candidate Detection

A detection is declared at position $(d, t)$ in the SNR plane when $\mathrm{SNR}_d(t) > \Theta$ for a configurable detection threshold $\Theta$. The above-threshold binary mask is morphologically closed to bridge small gaps caused by integer-delay quantisation across adjacent DM trials, then connected-component labelling (CCL) identifies contiguous islands in the 2D DM–time plane.

Each island is characterised by its peak SNR and location $(d^\star, t^\star)$, the DM grid value $\mathrm{DM}_{d^\star}$, the corresponding arrival time, the boxcar width $W^\star$ achieving peak SNR, and the island area in pixels (a proxy for detection confidence). Islands with fewer than a configurable minimum area (`MINIMUM_MEMBERS` pixels) are discarded. A value of 5–10 pixels is appropriate for sensitivity to faint events while rejecting isolated single-pixel noise excursions; larger values (50+) improve purity at the cost of missing small islands from real FRBs near the detection threshold.

**Boxcar width in the multi-rate pipeline.** Candidate boxcar widths are estimated at the scrunched time resolution of each band. Before reporting, they are converted to native samples by multiplying by $S$: a scrunched width of $W_S$ bins at scrunch factor $S$ corresponds to $W = S \cdot W_S$ native samples, and the reported `boxcar_log2` is recomputed as $\lfloor \log_2 W \rceil$. For example, a band with $S = 4$ and a scrunched width of 2 bins has native width 8 samples and `boxcar_log2 = 3`, not the scrunched value of 1.

**Hardware mapping.** Thresholding is a per-neuron comparison, trivial on any neuromorphic device. Full CCL requires global connectivity across the 2D plane, which does not map efficiently onto local neuromorphic routing fabrics. On-chip, it is approximated by lateral inhibition (non-maximum suppression): output neurons suppress neighbours within a radius matching the expected island size, propagating only local maxima. This is sufficient for well-separated detections; the full software CCL is applied on the CPU for quality (Section 2.8). The inhibitory fan-out per neuron scales with the suppression radius.

### 2.8 Post-Processing (CPU)

**CCL (full quality).** Candidate islands from the on-chip approximation are re-analysed in software using full connected-component labelling on the CPU, allowing accurate characterisation of overlapping or complex islands.

**Cross-band candidate merging.** A bright FRB triggers sidelobe detections in bands adjacent to its true DM band, because the SDG's integer-delay rounding causes leakage across the DM grid. Sidelobe candidates are merged using a greedy SNR-sorted algorithm: candidates are processed in descending SNR order; each un-seeded candidate absorbs all other candidates within configurable DM and time tolerances. The highest-SNR candidate is retained as the group representative.

**Temporal coincidence veto.** Broadband RFI produces simultaneous detections across the full DM axis, while a genuine FRB is concentrated within a narrow DM range determined by its true DM and the SDG sidelobe extent. Candidates within a sliding time window are examined; if the span of DM trial indices in the window exceeds a configurable minimum (`VETO_MIN_DM_SPAN`), all candidates in that window are vetoed. The threshold is chosen so that the wide DM spread of full-band RFI is vetoed while the narrow DM spread of FRB sidelobes is not.

The `VETO_MIN_DM_SPAN` must be set with care when the detection threshold is lowered to improve sensitivity. At lower thresholds, marginal noise candidates near the true DM of an FRB can appear within the same veto time window. If these noise candidates collectively span a large DM-index range, the combined span can exceed a low threshold and veto the real FRB as collateral. For detection thresholds of 5.5$\sigma$–6$\sigma$, a minimum DM-span of $\sim$2000 trials ($\sim$58% of the full Northern Cross grid) prevents false vetoing while still removing broadband RFI that spans the full grid.

**Candidate matching (evaluation only).** For offline evaluation against known injections, candidates are matched to injections using one-to-one greedy assignment sorted by candidate SNR. Each injection and each candidate is claimed at most once, ensuring the number of true positives cannot exceed the number of injections.

---

## 3. Design Decisions

**Why SDG rather than FDMT or Taylor tree?**
FDMT distributes each spike across two output time slots to handle fractional delays. On neuromorphic hardware, this doubles the effective spike rate per tree level, compounding through the pipeline and negating the energy advantage of sparse spiking. The Taylor tree is smearing-free but is restricted to a binary tree and a power-of-2-spaced DM grid, limiting both the achievable depth-vs-latency tradeoff and the DM grid flexibility. The SDG achieves smearing-free dedispersion with an arbitrary DM grid and configurable branching factor, enabling shallow trees and Heimdall-compatible quasi-geometric DM grids simultaneously.

**Why incoherent rather than coherent dedispersion?**
Coherent dedispersion requires phase-preserving voltage data and per-DM-trial complex heterodyne operations. Neither the data format (intensity filterbank) nor the SNN execution model is suited to this. Incoherent dedispersion on power data is natively compatible with the spike encoding framework and is the standard approach in real-time FRB search pipelines.

**Why multi-rate rather than single-rate?**
Intra-channel smearing scales as $\mathrm{DM} / f_c^3$, which is severe at low centre frequencies. A single time resolution can recover the optimal SNR only for pulses whose intrinsic width equals the smearing scale; all other DMs lose sensitivity. Multi-rate scrunching adapts the time resolution to the smearing at each DM, recovering $\sqrt{S}$ in SNR at scrunch factor $S$ relative to single-rate processing. The gain compounds with DM and is most important at low centre frequencies where smearing is largest.

**Why is CCL on the CPU rather than on-chip?**
Full CCL requires global connectivity across the 2D DM–time plane, which does not map onto the local routing fabrics of current neuromorphic chips. The on-chip lateral inhibition approximation fails when two events overlap in the DM–time plane (e.g. simultaneous RFI and FRB). The CPU CCL step costs negligible latency relative to the multi-second chunk duration imposed by the dispersive sweep.

**Branching factor tradeoff.**
The branching factor $B$ controls the depth-vs-fanin tradeoff: larger $B$ yields shallower trees (fewer inter-level transmissions, lower latency, less cumulative integer-delay rounding error) but higher per-node fan-in (more synapses per neuron). On chips where synapse tables are cheaper than inter-core communication — which is the case for both SpiNNaker 2 and Loihi 2 — large $B$ is preferred. The exact optimum depends on the ratio of synapse cost to communication cost for a given chip, and should be tuned at deployment time.

**Scrunch band criterion: quantisation over smearing.**
An earlier design derived scrunch factor $S$ from the condition $\tau_\mathrm{smear} = S \cdot \delta t$ (smearing fills one scrunched bin). This was motivated by the observation that scrunching beyond the smearing scale provides no additional temporal resolution. However, it ignored the effect of the integer-delay quantisation intrinsic to the SDG: the per-channel alignment error is ±$S\delta t/2$, which under the old rule equalled ±$\tau_\mathrm{smear}/2$ — up to 50% of the pulse width at each band boundary, and 76–82% for the final (highest-DM) band.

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
| SDG cluster size $C$ | 4 | Matches SpiNNaker 2 QPE tile |
| SDG branching factor $B$ | 8 | 3-level tree for 256 clusters |
| Encode mode | thermo | 5 streams at $(0, 0.25, 0.5, 0.75, 1.0)\sigma$ |
| Encoding threshold $\theta$ | 1.0$\sigma$ | delta / iaf modes only |
| Max scrunch factor $S_\mathrm{max}$ | 4 | Prevents over-scrunching of narrow pulses |
| Detection threshold $\Theta$ | 5.5$\sigma$ | |
| CCL closing element | 9 × 9 | Bridges inter-trial gaps |
| Minimum island members | 5 | |
| Boxcar base widths $\mathcal{W}_\mathrm{base}$ | {1,2,4,…,512} samples | |
| DM-scale smearing factor $\alpha$ | 0.1 | Sets $W_\mathrm{max}$ growth with DM |
| Merge DM tolerance | 20 pc cm⁻³ | Cross-band sidelobe merging |
| Merge time tolerance | 200 ms | |
| Veto time window | 100 ms | |
| Veto DM-span threshold | 2000 DM indices | ~58% of full grid |
| Channel flagging $\kappa$ | 5 | |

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

**Compute check.** Band 0 contains 37,987 SDG neurons. Distributed across 152 SpiNNaker 2 cores, each core handles ~250 neurons. At 300 MHz, 250 neuron updates require ~10 µs — well within 138 µs. The bottleneck is not arithmetic but synchronization.

**SpiNNaker 2 synchronization constraint.** SpiNNaker 2 uses a global barrier at the end of every timestep to guarantee spike delivery before the next step begins. The minimum achievable timestep with global synchronization is approximately 200–500 µs (router propagation latency across the chip mesh), **exceeding the 138 µs requirement of Band 0**. Mitigation options:

- *Raise minimum scrunch factor to $S = 2$*: $\delta t = 276$ µs, within the synchronization window. Sacrifices sensitivity for DMs 10–145 pc cm⁻³.
- *Quasi-asynchronous local operation*: Process Band 0 within a single QPE tile using local message-passing, bypassing the global barrier. Non-standard but has been demonstrated on SpiNNaker (original).
- *FPGA front-end for Band 0*: An FPGA handles native-rate dedispersion up to DM ≈ 145 pc cm⁻³; SpiNNaker 2 handles Bands 1–5.

Bands 1–5 ($\delta t \geq 276$ µs) are within reach of standard SpiNNaker 2 synchronization.

**Loihi 2.** Loihi 2's neurocore fabric uses configurable per-timestep scheduling without a global barrier. Timesteps as short as a few microseconds are achievable. The 138 µs requirement of Band 0 is comfortably within Loihi 2's capability; all six bands can run in real time.

#### 4.1.6 Resource Utilisation

The full 6-band pipeline (encoding + SDG trees, excluding matched filter and detection) requires:

| Resource | Value |
|---|---|
| Total encoding neurons | 6 144 |
| Total SDG neurons | 124 680 |
| Total SDG synapses (delta) | 925 956 |
| History buffer (16-bit) | 38.5 MB |
| Spike input buffer (1-byte) | 39 KB |
| SDG neuron/synapse memory | 9.4 MB |
| **Total on-chip memory** | **~47.6 MB** |

Per-band breakdown:

| Band ($S$) | SDG neurons | SDG synapses | History (MB) |
|---|---|---|---|
| 1 | 37 987 | 283 708 | 8.77 |
| 2 | 19 566 | 145 096 | 6.83 |
| 4 | 20 270 | 150 628 | 7.10 |
| 8 | 20 595 | 153 152 | 7.22 |
| 16 | 20 632 | 153 464 | 7.23 |
| 32 | 5 630 | 39 908 | 1.39 |

The matched filter and detection layers add approximately 9 000 neurons and 20 000 synapses.

**Encoding-mode synapse scaling.** SDG synapses are partitioned into *leaf synapses* (level-0 connections from encoder neurons to the first cluster layer) and *internal synapses* (levels 1+ tree-to-tree connections). Only leaf synapses scale with the encoding mode; internal synapses are determined entirely by the tree topology and DM grid and are independent of the encoder.

| Encoding mode | Leaf synapse multiplier | Internal synapses |
|---|---|---|
| delta | 1× | unchanged |
| thermo (5 streams) | 5× | unchanged |
| iaf | 1× | unchanged |
| float | 1× (32-bit width) | unchanged |

Switching from delta to thermo encoding increases total synapses by a factor of approximately $1 + 4 \times f_\mathrm{leaf}$, where $f_\mathrm{leaf}$ is the fraction of synapses that are leaf-level. For the Northern Cross pipeline this fraction is small (leaf clusters are narrow in DM space), so the total synapse count increase is modest despite the 5× leaf multiplier. The `resource_summary()` function reports the leaf/internal split and the encoding-adjusted total for any configured encode mode.

**Current limitations.**

*History buffer memory.* The 38.5 MB history buffer is the dominant cost. Each tree node stores up to $d_n$ samples (Section 2.4.4), and $d_n \propto K_\mathrm{DM} \cdot \mathrm{DM} / f_c^2$. At 408 MHz the delays per unit DM are $(1420/408)^2 \approx 12\times$ larger than at 1.4 GHz, so the buffer is 12× larger than a comparable high-frequency pipeline for the same DM search range. Band 0 alone requires 8.77 MB, exceeding the local SRAM of any single neuromorphic core and requiring DRAM offload or distributed storage across cores.

*Processing chunk size.* The 42,500-sample minimum overlap (5.87 s) forces chunk sizes of 60,000–100,000 samples (8–14 s) in practice, setting the minimum detection latency. Limiting the DM search to 1000 pc cm⁻³ would reduce the sweep to ~14,200 samples (1.96 s) and cut the chunk size by 3×.

*Integer-delay quantisation.* Each tree level accumulates a rounding error of up to $\delta t_S / 2$. Across 4 levels, the matched filter peak can be shifted by up to $2\delta t_S$. The DM-scaled width set (parameter $\alpha$) partially compensates. More fundamentally, the per-channel alignment error of ±$\delta t_S / 2$ is large relative to the effective pulse width for narrow pulses (see Section 4.1.4); the corrected scrunch band criterion (Section 2.5.2) bounds this error to ±25% of the effective pulse width across most of the DM range.

*Off-chip CCL.* CCL is implemented in software. On-chip lateral inhibition may suppress or merge candidates when multiple events overlap.

**Potential improvements.**

*Reduce history buffer bitwidth.* Using 8-bit integers instead of 16-bit halves the buffer to ~19 MB. The maximum accumulated count per sample is bounded by $C \times B^L \leq 256$, within 8-bit range for most tree levels.

*Progressive quantisation.* At high DM, accumulated counts are noise-dominated; 4-bit or 1-bit quantisation at upper tree levels may be sufficient, compressing high-band memory substantially.

*DM grid coarsening.* Spacings as fine as 0.09 pc cm⁻³ near DM = 10 are finer than needed for extragalactic FRBs. A coarser grid at low DM would reduce Band 0 neuron count proportionally.

*Event-driven sparse history.* At $\theta = 1.0\sigma$, ~16% of samples spike. Storing only non-zero history entries would reduce the effective history buffer by ~6×, at the cost of more complex on-chip indexing.

#### 4.1.7 SpiNNaker 2 Mapping

SpiNNaker 2 is manufactured by IMEC in 22 nm FD-SOI. Each chip contains 152 Arm M4F cores grouped in QPE tiles of 4 cores. Each core supports ~1000 neurons and ~16,000 synapses in a typical SNN workload.

The $C = 4$ cluster partitioning aligns naturally with the QPE tile: one QPE tile processes one leaf cluster. With 124,680 SDG neurons at ~1000 neurons/core, the SDG trees require approximately **125 cores** (~1 SpiNNaker 2 chip). Including matched filtering and detection, the full pipeline is estimated at **~3 SpiNNaker 2 chips**.

The 38.5 MB history buffer exceeds the 1 MB local SRAM per core; Band 0 (8.77 MB) must be distributed across ~9 cooperative cores or offloaded to external DRAM. Band 0 real-time feasibility requires the mitigation strategies described in Section 4.1.5.

#### 4.1.8 Intel Loihi 2 Mapping

Intel Loihi 2 (Intel 4 process, 31 mm²) contains 1 million programmable neuron compartments and 120 neurocore tiles, each with 8 KB local SRAM, plus on-package LPDDR4 DRAM accessible via Lakemont management cores. The chip supports configurable per-synapse delays, directly matching the SDG delay-line requirement.

With 131,680 total neurons (SDG + encoding + detection), the pipeline fits within a **single Loihi 2 chip** by neuron count. The 38.5 MB history buffer far exceeds the 960 KB aggregate on-chip SRAM (120 × 8 KB) and must be offloaded to on-package DRAM. Under this arrangement the pipeline fits on **1–2 Loihi 2 chips**. All six bands can run in real time (Section 4.1.5).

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
│  SDG tree            SDG tree          SDG tree            │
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
