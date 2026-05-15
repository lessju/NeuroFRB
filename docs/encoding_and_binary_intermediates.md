# Encoding Modes and Binary Intermediate Activations

This document analyses the encoding choices available in NeuroFRB and the behaviour of binary intermediate activations at SND tree nodes — a potential power-saving mechanism for neuromorphic deployment. It accompanies the power-sensitivity trade-off analysis in the paper.

---

## 1. Input Encoding

### 1.1 Role of the Encoder

The encoding layer converts the z-score-normalised filterbank array $z_c(t)$ into a spike raster $x_c(t)$ before entering the SND tree. Four modes are implemented:

| Mode | Output | Leaf synapses/channel | Cost model |
|---|---|---|---|
| `delta` | $\{0, 1\}$ | $1 \times 1$-bit | Baseline |
| `iaf` | $\{0, 1\}$ | $1 \times 1$-bit | + per-channel accumulator |
| `thermo` | $\{0,\ldots,5\}$ | $5 \times 1$-bit | $5\times$ encoder neurons and leaf synapses |
| `float` | $\mathbb{R}$ | $1 \times 32$-bit | Sensitivity ceiling; not deployable |

Internal tree synapses (level 1 and above) are **independent of the encoder mode**: they always combine child-node outputs regardless of what those outputs represent. The encoding choice therefore affects only leaf (level-0) synapses and encoding-neuron state, not the cost of the internal tree.

### 1.2 Delta Encoding

A spike is emitted when the normalised signal exceeds threshold $\theta$:

$$x_c(t) = \mathbf{1}\!\left[z_c(t) > \theta\right]$$

For Gaussian noise the per-sample fire probability is:

$$p_\mathrm{chan}(\theta) = \frac{1}{2} \operatorname{erfc}\!\left(\frac{\theta}{\sqrt{2}}\right)$$

| $\theta$ (σ) | $p_\mathrm{chan}$ |
|---|---|
| 1.0 | 15.87% |
| 1.2 | 11.51% |
| 1.5 | 6.68% |
| 2.0 | 2.28% |
| 2.5 | 0.62% |

The channel fire rate is the single most important parameter governing the behaviour of binary intermediate activations (Section 3).

> **Note:** The fire rates above assume per-channel noise is Gaussian after z-scoring. Raw filterbank intensity data does not satisfy this assumption. See Section 1.4 for the distribution of real data and how the implementation handles it.

### 1.3 Sensitivity Limit of Delta Encoding

For a pulse with total (post-dedispersion) SNR $\rho$ and $N_\mathrm{chan}$ channels, the per-channel z-score contribution is approximately $\rho / \sqrt{N_\mathrm{chan}}$. For $\rho = 8$, $N_\mathrm{chan} = 1024$: per-channel contribution $\approx 0.25\sigma$. At any practical threshold $\theta$, the channel does not fire from the pulse alone; it fires only when noise fluctuation happens to exceed $\theta - 0.25\sigma$ above its usual level. This sets a fundamental sensitivity floor for delta encoding that is absent in float encoding.

The SND tree partially recovers this loss by coherently summing contributions from all channels at the correct DM trial. The effective SNR gain from combining $N_\mathrm{chan}$ binary channels is $\sqrt{N_\mathrm{chan}}$.

### 1.4 Non-Gaussian Noise in Real Filterbank Data

The fire rate table in Section 1.2 and all cascade analyses in Section 3 assume per-channel noise is zero-mean Gaussian after z-scoring. Raw filterbank data violates this assumption in two ways.

**Chi-squared intensity distribution.** The filterbank stores channel-integrated power, not voltage amplitude. For Gaussian receiver noise, single-polarisation single-sample power follows an exponential distribution (chi-squared with 2 degrees of freedom):

$$p(s) = \frac{1}{\mu} e^{-s/\mu}, \quad s \geq 0, \quad \text{mean} = \mu, \quad \text{variance} = \mu^2$$

Averaging $N_\mathrm{avg}$ samples reduces the variance to $\mu^2 / N_\mathrm{avg}$ but the distribution remains right-skewed — heavy-tailed relative to a Gaussian with the same mean and variance. The Northern Cross data histogram confirms this: values span 25,000–65,000 ADU, with a long right tail far in excess of a Gaussian fit (see notebook cell 8).

**Inflated standard deviation and its two consequences.** When $\sigma_c = \mathrm{std}(s_c(t))$ is inflated by the right tail:

1. *Threshold over-correction.* $\theta_\mathrm{eff} = \theta \cdot (\sigma_c^\mathrm{true} / \sigma_c^\mathrm{inflated}) < \theta$. A nominal threshold of $1.5\sigma$ might act as $1.95\sigma$ of the true noise, cutting $p_\mathrm{chan}$ from 6.7% to 2.5%. This errs conservatively (fewer spikes) but degrades FRB sensitivity.

2. *Spurious spikes from the tail.* Impulsive RFI events (ADC glitches, strong transients) simultaneously elevate many channels. Channel-flagging catches persistently bad channels but can miss short-duration bursts that do not dominate the full-chunk variance. After z-scoring with inflated $\sigma_c$, these samples produce large $z$ values across many DM trials in the SND plane, generating the dense "swarms" of false positives visible in the S=2 and S=4 MF planes.

**Implemented fix: two-pass sigma-clipping.** The `_robust_z_score` function in [encoders.py](../neurofrb/encoders.py) applies a single iteration of 5σ clipping before computing the noise estimate:

$$\text{Pass 1:}\quad \mu_0, \sigma_0 = \mathrm{mean}(s_c),\, \mathrm{std}(s_c)$$
$$\text{Clip:}\quad s_c^\mathrm{clip}(t) = \mathrm{clip}\!\left(s_c(t),\; \mu_0 - 5\sigma_0,\; \mu_0 + 5\sigma_0\right)$$
$$\text{Pass 2:}\quad \mu, \sigma = \mathrm{mean}(s_c^\mathrm{clip}),\, \mathrm{std}(s_c^\mathrm{clip})$$
$$\text{Output:}\quad z_c(t) = \left(s_c(t) - \mu\right) / \sigma$$

The clipped series excludes the heavy right tail from the variance estimate, making $\sigma$ track the true noise floor. The original (unclipped) series is then z-scored: outliers still produce large $z$ values but the threshold $\theta$ now operates at its intended Gaussian significance. The clipping is one-sided in effect (the left side of the chi-squared distribution is bounded by zero, well within 5σ for typical data), costing approximately 2× the time of a single mean/std pass.

**Impact on cascade analysis.** With robust normalisation, the fire rate table in Section 1.2 is approximately recovered: real data $p_\mathrm{chan}$ is close to the theoretical Gaussian value at each $\theta$. Without it, $p_\mathrm{chan}$ can differ by a factor of 2–3, invalidating the Section 3 cascade predictions.

**IAF encoder and non-Gaussian data.** The IAF fire rate approximation $p_\mathrm{IAF} \approx 0.40/\theta$ (Section 5.2) assumes $\mathrm{E}[\max(z,0)] = 1/\sqrt{2\pi} \approx 0.40$, valid for Gaussian $z$. After robust normalisation this holds. Without it, the heavy tail inflates $\mathrm{E}[\max(z,0)]$, the true IAF fire rate exceeds $0.40/\theta$, and the cascade can saturate even at nominally safe thresholds.

---

## 2. Intermediate Activation Modes

Three mutually exclusive tree modes control how each SND node combines its $B$ child inputs. The choice affects history-buffer bit-width, DM-time plane statistics, and the matched-filter SNR.

| Mode | Parameters | Node output | Bits/history entry | Root normalisation |
|---|---|---|---|---|
| C — Float | `graded_cap=0`, thresholds=0 | float32 accumulation | 32 | ÷ $\sqrt{N_\mathrm{chan}}$ |
| B — Graded | `graded_cap=N`, thresholds=0 | integer ∈ [0, N] | $\lceil\log_2(N+1)\rceil$ | none (MAD adapts) |
| A — Binary | `leaf_threshold > 0` or `internal_threshold > 0` | {0, 1} | 1 | none (MAD adapts) |

### 2.1 Mode C — Float Accumulation (Default, `graded_cap = 0`)

Each SND tree node outputs the full accumulated **float32** sum of its $B$ child inputs. Leaf nodes output a float in $[0, C]$; internal nodes output a float in $[0, B_\mathrm{eff} \times \text{max-child-value}]$ (recursively). The root output is divided by $\sqrt{N_\mathrm{chan}}$ before the matched filter, placing all DM rows on a common SNR scale.

This is the default and most sensitive mode. The matched filter's MAD-based normalisation correctly handles the quasi-Gaussian statistics of the float DM-time plane. History buffers require 32 bits per entry — the dominant memory cost at high DM.

### 2.2 Mode B — Graded with Cap (`graded_cap = N`)

Each SND tree node accumulates an **integer** sum of its $B$ child inputs and clips the result to $[0, N]$:

$$y_n(t) = \min\!\left(\sum_{i=0}^{B-1} y_{k_i}(t + \tau_i),\; N\right)$$

The clip is applied after every accumulation: leaf clusters, L1 nodes, L2 nodes, and the root. For $N = 15$ (4-bit graded mode), history buffers require 4 bits per entry — an 8× saving over float mode. The root output is **not** divided by $\sqrt{N_\mathrm{chan}}$; the per-row MAD normalisation of the matched filter adapts to the bounded statistics.

**Cascade saturation.** The cap introduces a non-trivial saturation behaviour that depends on the tree depth and encoder threshold. Because each level sums $B$ children (each potentially near $N$), the pre-cap sum grows as $B^{\ell}$ through the levels. For a deep tree the root saturates at $N$ in noise unless $\theta$ is raised substantially above the Mode C default. See Section 3.7 for the full NC tree analysis.

### 2.3 Mode A — Binary Leaf Nodes (`leaf_threshold` $= K_L$)


After summing the $C$ input channels, the leaf cluster output is binarised:

$$y_\mathrm{leaf}(t) = \mathbf{1}\!\left[\sum_{c=0}^{C-1} x_c(t + \delta_c) \geq K_L\right]$$

For $K_L = 1$ (OR gate): the cluster fires if any channel in the cluster fired.  
For $K_L = C$ (AND gate): the cluster fires only if all channels fired simultaneously.

With delta encoding and $C = 4$:

| $\theta$ (σ) | $K_L = 1$ | $K_L = 2$ | $K_L = 3$ | $K_L = 4$ |
|---|---|---|---|---|
| 1.0 | 49.9% | 13.7% | 1.8% | 0.1% |
| 1.2 | 38.7% | 9.0% | 1.0% | 0.05% |
| 1.5 | 24.2% | 4.0% | 0.3% | 0.008% |
| 2.0 | 8.8% | 0.9% | 0.04% | 0.0007% |

### 2.4 Mode A — Binary Internal Nodes (`internal_threshold` $= K_I$)

After summing the $B$ child inputs, each internal node output is binarised:

$$y_n(t) = \mathbf{1}\!\left[\sum_{i=0}^{B-1} y_{k_i}(t + \tau_i) \geq K_I\right]$$

This applies to all non-leaf levels (levels 1 through root). The `sqrt(n_chan)` normalisation at the root is skipped when any threshold is non-zero, since the matched filter's per-row MAD normalisation adapts to any output scale.

---

## 3. Noise Cascade Analysis

### 3.1 Northern Cross Tree Structure

For $N_\mathrm{chan} = 1024$ (the Northern Cross filterbank), $C = 4$, and branching factor $B = 8$:

$$N_\mathrm{clusters} = 1024 / 4 = 256 \text{ leaf clusters}$$

The three combine levels above the leaf layer are:

| Level | Nodes | Children per node |
|---|---|---|
| L1 | 32 | 8 (from 256 clusters) |
| L2 | 4 | 8 (from 32 nodes) |
| Root | 1 | **4** (from 4 nodes) |

**The root has $B_\mathrm{root} = 4$ children.** This is a hard structural constraint: the threshold $K_I$ must satisfy $K_I \leq 4$ for the root to ever fire. The valid range is $K_I \in \{1, 2, 3, 4\}$.

> **Note:** The default `Instrument()` constructor has $N_\mathrm{chan} = 512$, which gives a different tree (B_root = 2). All analysis in this document applies to the actual Northern Cross filterbank data with $N_\mathrm{chan} = 1024$.

### 3.2 Cascade Failure Modes

With binary internal nodes, the fire probability propagates up the tree as:

$$p_{\ell+1} = P\!\left(B(B_\ell,\, p_\ell) \geq K_I\right)$$

There are three distinct failure modes, each producing zero candidates:

**Saturation (all 1s).** If $p_\mathrm{root} \approx 1$, the DM-time plane is a dense binary matrix. The matched filter's per-row variance collapses to $\approx 0$ and all boxcar SNR values are near zero.

**Insufficient contrast.** For $p_\mathrm{root} > 0.5$, the matched filter SNR at the FRB location is:

$$\mathrm{SNR}(W) = \sqrt{W} \cdot \sqrt{\frac{1-p_\mathrm{root}}{p_\mathrm{root}}}$$

For $p_\mathrm{root} = 0.5$: $\mathrm{SNR}(64) = 8.0$ (exactly at the default threshold). For $p_\mathrm{root} > 0.5$ the SNR drops below 8 even for a perfect signal.

**Structural impossibility ($K_I > B_\mathrm{root}$).** For $N_\mathrm{chan}=1024$, $K_I \geq 5$ produces zero candidates regardless of input.

### 3.3 Cascade Arithmetic for the Northern Cross Tree (n_chan=1024)

The table below shows the noise fire rate at each level and the estimated matched-filter SNR. Probabilities are computed analytically from the binomial distribution; all were verified empirically against synthetic noise.

#### Mode C leaves — float accumulation (`leaf_threshold = 0, graded_cap = 0`), varying `internal_threshold`

With Mode C leaves, the L1 node sums $B \times C = 32$ Bernoulli($p_\mathrm{chan}$) inputs as a float. "Mode B leaves" (graded cap) are analysed in Section 3.7.

| $\theta$ (σ) | $K_I$ | $p_{L1}$ | $p_{L2}$ | $p_\mathrm{root}$ | SNR($W$=64) | Outcome |
|---|---|---|---|---|---|---|
| 1.0 | 1 | 99.6% | ~100% | ~100% | 0.0 | Saturated |
| 1.0 | 4 | 77.0% | 66.1% | 19.1% | 16.5 | Works (dense) |
| 1.5 | 3 | 36.2% | 60.0% | 47.5% | 8.4 | Borderline |
| **1.5** | **4** | **16.3%** | **2.8%** | **~0%** | — | Too sparse |
| 2.0 | 3 | 3.6% | 0.2% | ~0% | — | Too sparse |

#### Binary leaves (`leaf_threshold = 1`), varying `internal_threshold` and $\theta$

| $\theta$ (σ) | $K_I$ | $p_\mathrm{leaf}$ | $p_{L1}$ | $p_{L2}$ | $p_\mathrm{root}$ | SNR($W$=64) | Outcome |
|---|---|---|---|---|---|---|---|
| 1.0 | 4 | 49.9% | 63.5% | 87.5% | 59.4% | 4.9 | Insufficient contrast |
| 1.2 | 4 | 38.7% | 37.5% | 35.0% | 1.5% | **65** | ✓ Sparse regime |
| **1.5** | **3** | **24.2%** | **30.1%** | **45.2%** | **24.1%** | **14** | **✓ Works** |
| 1.5 | 4 | 24.2% | 10.3% | 0.6% | ~0% | — | Too sparse |
| 2.0 | 2 | 8.8% | 15.2% | 35.0% | 43.7% | 9.1 | Borderline |

**Empirically verified configurations** (synthetic noise, n_chan=1024):
- `enc=1.5σ, leaf=1, K=3`: p_root = 24.6% (predicted 24.1%) ✓
- `enc=1.2σ, leaf=1, K=4`: p_root = 1.7% (predicted 1.5%) ✓

### 3.4 FRB Signal Detection in Mode A (Binary)

For a pulse at the correct DM, the per-channel fire rate is elevated by $\Delta p$:

$$\Delta p \approx \frac{1}{2}\operatorname{erfc}\!\left(\frac{\theta - \rho/\sqrt{N_\mathrm{chan}}}{\sqrt{2}}\right) - p_\mathrm{chan}(\theta)$$

For an FRB at Heimdall-SNR $\rho = 8.6$, $N_\mathrm{chan} = 1024$, $\theta = 1.5\sigma$:
- $\Delta p_\mathrm{chan} \approx 4.3\%$, so $p_\mathrm{chan,signal} \approx 11\%$
- Propagating through the tree: $p_\mathrm{leaf,signal} \approx 37\%$, $p_{L1} \approx 61\%$, $p_{L2} \approx 98\%$, $p_\mathrm{root,signal} \approx 100\%$

The matched-filter SNR at width $W$ (assuming $p_\mathrm{root,signal} \approx 1$):
$$\mathrm{SNR}(W) = \sqrt{W} \cdot \frac{1 - p_\mathrm{root,noise}}{\sqrt{p_\mathrm{root,noise}(1 - p_\mathrm{root,noise})}}$$

For $W = 64$, $p_\mathrm{root,noise} = 0.241$: $\mathrm{SNR} \approx 14$. For $W = 32$: $\mathrm{SNR} \approx 10$.

**Empirically verified FRB detection** (synthetic injection at Heimdall-SNR = 8.6, DM=365.3 pc/cm³):
- `enc=1.5σ, leaf=1, K=3`: FRB SNR = **10.0** (detection threshold 8) ✓
- `enc=1.2σ, leaf=1, K=4`: FRB SNR = **29.4** ✓

### 3.5 Width-Dependent Sensitivity and Multi-Rate Scrunching

Binary mode introduces a **pulse-width-dependent sensitivity floor** that is absent in graded mode. The matched-filter SNR scales as $\sqrt{W}$ where $W$ is the effective boxcar width in samples:

$$\mathrm{SNR}(W) = \sqrt{W} \cdot \frac{p_\mathrm{root,signal} - p_\mathrm{root,noise}}{\sqrt{p_\mathrm{root,noise}(1 - p_\mathrm{root,noise})}}$$

In the multi-rate pipeline, each scrunch band uses a time resolution $S \times \delta t$. A pulse of intrinsic width $W_\mathrm{ms}$ spans $W_\mathrm{ms} / (S \times \delta t)$ scrunched samples. Narrow, high-DM pulses are placed in high-scrunch bands where they span very few samples, severely limiting the achievable $\sqrt{W}$ gain.

The table below shows predicted binary-mode matched-filter SNR for the four injected FRBs in the benchmark chunk (enc=1.5σ, leaf=1, K=3, $p_\mathrm{root,noise} = 24\%$):

| DM (pc/cm³) | Graded SNR | Width (ms) | Scrunch $S$ | Samp in band | Best $W$ | Binary SNR | Detected |
|---|---|---|---|---|---|---|---|
| 76.9 | 5.2 | 7.21 | 1 | 52 | 64 | **14** | ✓ |
| 365.3 | 8.6 | 5.79 | 2 | 21 | 32 | **10** | ✗ (marginal) |
| 745.1 | 9.6 | 2.72 | 4 | 5 | 8 | **5** | ✗ |
| 891.5 | 8.1 | 1.57 | 4 | 3 | 4 | **3.6** | ✗ |

The key insight is that DM=76.9 is **detected despite its lower graded-mode SNR** because its wide pulse (52 native samples, no scrunching) provides a large $\sqrt{W}$ gain. Conversely, DM=745.1 is **missed despite its higher graded-mode SNR** because the 4× scrunch reduces its effective width to only 5 samples, capping the binary SNR at ~5.

This behaviour is qualitatively different from graded mode, which is approximately SNR-invariant with respect to pulse width after the DM-scaled matched filter. Binary mode preferentially recovers **wide, low-DM FRBs** and has systematically reduced sensitivity for **narrow, high-DM FRBs**.

### 3.6 Sensitivity Margin on Real Data

Real filterbank data introduces additional noise sources absent from pure-Gaussian simulations:
- Non-Gaussian noise tails increase effective $p_\mathrm{root}$ above the theoretical value, reducing the detection margin
- Flagged channels (typically 2–5% of channels) lower the effective $N_\mathrm{chan}$, reducing the per-DM-trial signal sum
- RFI at specific DMs can masquerade as signal in binary mode

These effects are most consequential for the marginal cases in Section 3.5 (DM=365.3, predicted binary SNR≈10): on real data this pulse was not recovered at `DETECTION_THRESHOLD=6`, consistent with the real noise floor raising $p_\mathrm{root}$ above the Gaussian-noise prediction.

For FRBs whose Heimdall-SNR is close to the detection threshold (< 10), binary mode detection is marginal and may require lowering `DETECTION_THRESHOLD` from 8.0 to 6.0–7.0, accepting a higher false-positive rate controlled by the CCL `minimum_members` filter.

### 3.7 Mode B Cascade Saturation for the Northern Cross Tree

For Mode B with $N = 15$, the cap is applied at every level. Because each internal node sums $B = 8$ children, the pre-cap sum grows as $B^\ell$ through the levels. For the NC tree (4 levels: leaf → L1 → L2 → root), the root mean before capping is:

$$\mu_\mathrm{root}^\mathrm{pre\text{-}cap} \approx B_\mathrm{root} \times B \times B \times C \times p = 4 \times 8 \times 8 \times 4 \times p = 1024\,p$$

(assuming all intermediate caps are inactive, i.e. $p$ is small enough that L1 and L2 outputs are mostly below 15). For the root to be unsaturated on average, we need $1024\,p \ll 15$, which requires $p \ll 0.0146$, i.e. $\theta \gtrsim 2.18\sigma$.

The table below shows noise statistics at each tree level for three encoder thresholds:

| $\theta$ | $p$ | L0 mean | L1 mean | L2 mean | Root pre-cap mean | Root saturated? |
|---|---|---|---|---|---|---|
| 1.0σ | 15.87% | 0.63 | 5.08 | 40.6 | ~15 (L2 fully sat.) | Yes — plane = 15 |
| 1.5σ | 6.68% | 0.27 | 2.14 | 17.2 | ~15 (L2 ~71% sat.) | Yes — plane ≈ 15 |
| 2.0σ | 2.28% | 0.09 | 0.73 | 5.84 | **23.4** | Yes — root sat. |
| **2.5σ** | **0.62%** | **0.025** | **0.20** | **1.59** | **6.4** ± 2.5 | **No — viable** |
| 3.0σ | 0.13% | 0.005 | 0.042 | 0.34 | 1.3 ± 1.2 | No — but very sparse |

**Viable operating window: $\theta \geq 2.5\sigma$.** At $\theta = 2.5\sigma$ the root noise distribution is approximately Normal$(6.4, 2.5)$, well below the cap and with adequate variance for the matched filter. At $\theta = 2.0\sigma$ the root saturates $\approx 96\%$ of the time and the plane collapses to all-15s (SNR $\approx 0$).

**FRB signal propagation at $\theta = 2.5\sigma$.** For a pulse at Heimdall-SNR $\rho = 9$, $N_\mathrm{chan} = 1024$:

- Per-channel signal z-score: $9 / \sqrt{1024} = 0.281\sigma$, raising the effective threshold to $2.5 - 0.281 = 2.219\sigma$
- Signal fire rate: $p_\mathrm{sig} \approx 5.8\%$ (vs noise rate $0.62\%$)
- L0 signal mean: $4 \times 5.8\% = 0.23$ (vs 0.025 noise)
- L1 signal mean: $8 \times 0.23 = 1.86$ (vs 0.20 noise)
- L2 signal mean: $8 \times 1.86 = 14.9$ — approaches cap, $\approx 49\%$ saturated
- Root signal: each L2 at $\approx 14.9$ → after cap, $\approx 15$; root $\approx 15$ (the cap)

Matched-filter SNR at $W = 64$:
$$\mathrm{SNR}(W=64) \approx \frac{(15 - 6.4) \times \sqrt{64}}{2.5} \approx \mathbf{27}$$

This is competitive with Mode C at the same $\theta$, because Mode B's cap concentrates the signal toward 15 (a form of non-linear amplification). However, **Mode C at $\theta = 1.0\sigma$** has much better sensitivity because the lower threshold admits more FRB signal energy: at $\theta = 1.0\sigma$ a $\rho = 9$ FRB raises the per-channel fire rate by $\Delta p \approx 17.5\%$, resulting in proportionally stronger L2 and root signal.

**Mode B vs Mode A at $\theta = 2.5\sigma$.** Binary mode (Mode A) at $\theta = 1.5\sigma$ / $K_I = 3$ achieves similar memory savings (1-bit history) with a viable operating point at $\theta = 1.5\sigma$ — a much less aggressive threshold that preserves more FRB sensitivity. For the NC tree, Mode B offers minimal advantage over Mode A: the higher-dynamic-range output benefits from Mode B are lost because the cap saturates L2 near the signal level anyway.

**Mode B benefit for shallower trees.** For a tree with only 2 levels (leaf + root), the root pre-cap mean is $B \times C \times p = 32p$. The cap is inactive for $p < 0.47$ (i.e. $\theta > 1.56\sigma$), and at $\theta = 2.0\sigma$ the root distribution is Normal$(0.73, 0.84)$ — well within range. For such compact arrays, Mode B provides the full 8× buffer saving without any saturation penalty, and outperforms Mode A because it preserves graded signal information at the root.

---

## 4. Operating Point Recommendations

### 4.1 Mode C — Float (Default, Recommended)

```
ENCODING_THRESHOLD = 1.0
LEAF_THRESHOLD     = 0
INTERNAL_THRESHOLD = 0
GRADED_CAP         = 0
```

Maximises sensitivity. The DM-time plane is divided by $\sqrt{N_\mathrm{chan}}$ before the matched filter. History buffers require 32 bits per entry — the dominant memory cost. Recommended production setting.

### 4.2 Mode B — Graded Cap (NC tree: viable only at $\theta \geq 2.5\sigma$)

```
ENCODING_THRESHOLD = 2.5
LEAF_THRESHOLD     = 0
INTERNAL_THRESHOLD = 0
GRADED_CAP         = 15
```

For the NC tree (4 levels, $N_\mathrm{chan}=1024$), the root saturates at the cap in noise for $\theta < 2.2\sigma$ (see Section 3.7). At $\theta = 2.5\sigma$, the root noise distribution is Normal$(6.4, 2.5)$ — well-conditioned for the matched filter. Predicted matched-filter SNR $\approx 27$ at $W=64$ for $\rho = 9$ FRBs (the L2 signal saturates at the cap, concentrating signal toward 15). History buffers require only 4 bits per entry (8× saving vs Mode C).

> **NC tree caveat.** The high $\theta = 2.5\sigma$ required by Mode B on the NC tree reduces per-channel FRB sensitivity relative to Mode C at $\theta = 1.0\sigma$. Mode B is most beneficial for shallower trees (2 levels), where the cap is inactive at moderate thresholds and Mode B recovers the full 8× buffer saving without sensitivity loss.

### 4.3 Mode A — Binary (Paper Investigation)

For the Northern Cross tree ($N_\mathrm{chan}=1024$, $C=4$, $B=8$, $B_\mathrm{root}=4$), two practical operating points have been verified:

**Balanced (recommended for binary mode):**
```
ENCODING_THRESHOLD = 1.5
LEAF_THRESHOLD     = 1
INTERNAL_THRESHOLD = 3
DETECTION_THRESHOLD = 7.0  # lower threshold compensates for sensitivity loss
```
Root noise fire rate ≈ 24%; matched-filter SNR ≈ 10–14 for $\rho \approx 9$ Heimdall-SNR FRBs.

**High-contrast (very sparse regime):**
```
ENCODING_THRESHOLD = 1.2
LEAF_THRESHOLD     = 1
INTERNAL_THRESHOLD = 4
```
Root noise fire rate ≈ 1.5%; single-pixel noise spikes produce artificially high SNR but are suppressed by `minimum_members ≥ 5`. FRB streaks produce SNR ≈ 29 for $\rho \approx 9$. Trades more false-positive pressure for higher signal SNR.

> **Constraint reminder:** `internal_threshold >= 5` is structurally impossible for this tree (root has only $B_\mathrm{root} = 4$ children). Any such value produces zero candidates.

### 4.4 Choosing Between Modes

| Mode | Parameters (NC tree) | Root noise | Favours | Sensitivity loss vs C | Buffer saving |
|---|---|---|---|---|---|
| C — Float | `cap=0, enc=1.0` | Gaussian (normalised) | All widths equally | None (reference) | None |
| B — Graded | `cap=15, enc=2.5σ` | Normal(6.4, 2.5) | All widths | Moderate (high θ forces less signal) | 8× (4-bit) |
| A — Balanced | `leaf=1, int=3, enc=1.5` | 24% binary | Wide ($W \gtrsim 32$) | Narrow high-DM FRBs missed | 32× (1-bit) |
| A — Sparse | `leaf=1, int=4, enc=1.2` | 1.5% binary | Wide ($W \gtrsim 16$) | Narrow high-DM FRBs missed | 32× (1-bit) |

Mode A is not a uniform sensitivity reduction — it is a **pulse-width filter**. FRBs with intrinsic width $\gtrsim 5$ ms at low-to-moderate DM (S=1 or S=2 bands) are well recovered. FRBs with width $\lesssim 3$ ms in high-scrunch bands (S=4 or S=8) fall below the binary SNR floor regardless of their Mode C detection significance.

For the NC tree specifically, Mode B offers marginal advantage over Mode A: the 4-bit output benefit is largely lost to deep-tree saturation, and Mode A achieves a better sensitivity-to-memory-saving ratio at a lower (more FRB-friendly) encoder threshold.

---

## 5. Minimising Power Consumption on Neuromorphic Hardware

### 5.1 Why Static Binary Spiking Is Insufficient

With delta encoding at threshold $\theta$, the background fire rate is fixed at $p_\mathrm{chan}(\theta)$ regardless of sky activity. At $\theta = 1\sigma$: 15.87% per channel per sample. On neuromorphic hardware, dynamic power consumption is proportional to the total number of spikes processed — leaf synapses, history buffers, and internal tree operations all draw power on every spike event. With $N_\mathrm{chan} = 1024$ channels each firing 15.87% of the time, the tree is always processing noise at close to its peak rate, even during the 99.999% of time when no FRB is present.

Raising $\theta$ reduces the background rate but (as shown in Section 3) quickly collapses detection sensitivity: the cascade saturates at high rates and dies at low rates, with only a narrow viable window around $\theta \approx 1.5$–$2.0\sigma$. The fundamental issue is that a static threshold encodes noise and signal identically — there is no threshold that simultaneously gives near-zero background activity and reliable FRB detection.

### 5.2 Approach 1: Temporal Integration (IAF Encoding)

The integrate-and-fire encoder (already implemented as `iaf_encode`) accumulates signal across time before firing:

$$a_c(t) \mathrel{+}= \max\!\bigl(z_c(t),\, 0\bigr), \qquad x_c(t) = \mathbf{1}[a_c(t) \geq \theta], \qquad a_c(t) \leftarrow 0 \text{ on fire (hard reset)}$$

Note: the implemented encoder **rectifies** the input, accumulating only positive z-score excursions. The optional `leak` parameter multiplies the accumulator by $(1-\lambda)$ each step; by default `leak=0` (no decay).

For zero-mean Gaussian noise with no leak, the accumulator increases on average by $\mathrm{E}[\max(z,0)] = 1/\sqrt{2\pi} \approx 0.40\sigma$ per step. The mean time to fire is $\theta / 0.40$, giving:

$$p_\mathrm{IAF}(\theta) \approx \frac{0.40}{\theta}$$

This is **not comparable to the delta encoding threshold scale**. A delta threshold of $\theta = 1\sigma$ gives $p_\mathrm{chan} = 15.9\%$; an IAF threshold of $\theta = 1\sigma$ gives $p_\mathrm{IAF} \approx 40\%$ — more than double.

> **Warning:** `encoder_threshold=1.0` with `encode_mode="iaf"` gives a fire rate of ~40%, not ~16%. With `leaf_threshold=1` and `internal_threshold=1`, the cascade saturates at the root (p_root ≈ 100%), the matched-filter MAD collapses to zero, and **no candidates are produced**.

To match the fire rate of a delta encoder, use a substantially higher IAF threshold:

| $\theta_\mathrm{delta}$ | $p_\mathrm{chan}$ | Equivalent $\theta_\mathrm{IAF}$ |
|---|---|---|
| 1.0σ | 15.9% | **2.5σ** |
| 1.5σ | 6.7% | **6.0σ** |
| 2.0σ | 2.3% | **17σ** |

For a genuine FRB signal, $z_c(t) > 0$ is sustained across the pulse duration, so the accumulator builds monotonically and fires reliably even at high thresholds where pure noise would rarely fire. This asymmetry — temporal integration suppresses zero-mean noise but not a sustained positive signal — is the key advantage over delta encoding at matched fire rates.

### 5.3 Approach 2: Spatial Coincidence at the Leaf (`leaf_threshold`)

Requiring $K_L \geq 2$ channels in a cluster to fire simultaneously exploits the statistical independence of noise across channels. For independent Bernoulli($p$) channels:

$$p_\mathrm{leaf}(K_L = 2) = \binom{4}{2} p^2 (1-p)^2 + \binom{4}{3} p^3 (1-p) + p^4$$

At $\theta = 1\sigma$: $p_\mathrm{leaf}(K_L=1) = 49.9\%$, $p_\mathrm{leaf}(K_L=2) = 13.7\%$ — a 3.6× reduction. For an FRB, channels within a cluster are simultaneously elevated (the pulse spans the cluster bandwidth), so $p_\mathrm{leaf,signal}$ drops much less than $p_\mathrm{leaf,noise}$. Higher $K_L$ values give stronger suppression at the cost of rejecting weak FRBs with only partial cluster coverage.

This is already exposed via the `leaf_threshold` parameter and costs nothing additional on hardware — it is just a change to the cluster node's threshold comparator.

### 5.4 Limitations of Explicit Activity Gating

An intuitive approach is a two-tier gate: a cheap always-on detector that enables the SND tree only when it fires. The `snd_gated.py` module explores this pattern. However, it faces two structural problems that limit its applicability to the FRB search problem.

**Problem 1: DM blindness.** A zero-DM broadband gate computes $\sum_c z_c(t)$ without dedispersion. A dispersed FRB at high DM has its signal smeared across $\Delta t_\mathrm{sweep} \sim 714$ ms at DM=365 pc/cm³ — the per-sample broadband signal is diluted by a factor of $\sqrt{W_\mathrm{sweep}}$ relative to the pulse peak SNR. For a Heimdall-SNR=9 FRB at DM=365, the per-sample broadband contribution is $\rho / \sqrt{W_\mathrm{sweep}} \approx 9 / \sqrt{5174} \approx 0.13\sigma$ — far below any useful gate threshold. A gate at zero DM is effectively only sensitive to low-DM, bright FRBs, which is a small subset of the search space.

A gate that dedisperses at a coarse set of DM trials would address this, but that requires its own history buffers — which leads to the second problem.

**Problem 2: Buffer memory cannot be eliminated.** The dispersive delay history buffers are the fundamental memory cost of the algorithm. For the Northern Cross at DM=3000 pc/cm³, the delay span is ~42,000 native samples, or ~2,600 samples in the S=16 scrunch band. These buffers must be maintained continuously regardless of whether the tree is "active" — discarding them between gate windows breaks the streaming continuity. The multi-rate scrunching exists precisely to reduce this cost (buffer length scales as $1/S$); explicit gating provides no additional reduction in memory footprint.

Activity gating therefore reduces only the arithmetic cost of tree execution, not the memory cost. On neuromorphic hardware where static memory leakage and buffer access are the dominant power terms at high DM, gating the tree logic provides limited benefit.

### 5.5 The Neuromorphic Execution Model

On event-driven neuromorphic hardware (Intel Loihi, IBM TrueNorth, SpiNNaker), **activity gating is implicit**: synaptic operations only consume energy when the pre-synaptic neuron fires. A neuron that never fires draws only its static leakage power. The hardware already implements the equivalent of "don't compute if there's no spike" at the granularity of individual synapses.

This means the problem reduces to: **minimise the input spike rate**. If the encoder neurons fire rarely, all downstream neurons fire rarely, and the entire tree consumes proportionally less energy — without any explicit gating logic and without affecting the history buffers (which exist in memory but are not accessed unless an upstream spike arrives).

The encoder-level and leaf-level mechanisms (Sections 5.2 and 5.3) directly control this rate. On event-driven hardware, reducing $p_\mathrm{chan}$ from 15.87% to 3% via IAF encoding translates directly to a ~5× reduction in total synapse events, regardless of DM, pulse width, or buffer configuration.

### 5.6 Viable Combined Architecture

| Layer | Mechanism | Background activity | Power mechanism |
|---|---|---|---|
| Encoder | IAF (no leak, $\theta=2.5\sigma$) | ~16% (matches delta@1σ) | Temporal integration suppresses zero-mean noise; sustained signal still fires reliably |
| Encoder | IAF (no leak, $\theta=6\sigma$) | ~7% (matches delta@1.5σ) | Stronger noise suppression; narrow pulses may not accumulate enough charge to fire |
| Leaf cluster | `leaf_threshold=2` | ~1% at leaf output | Spatial coincidence further suppresses cascade |
| Internal nodes | Binary threshold ($K_I=3$) | ~24% at root | Limits internal cascade at the cost of pulse-width sensitivity |

The history buffers remain a fixed memory cost independent of these choices. Their size is governed solely by the maximum dispersive delay and the scrunch factor; multi-rate scrunching (already implemented) is the primary tool for reducing this cost.

---

## 6. Summary of Constraints for the Northern Cross Tree (n_chan=1024)

1. **Root fan-in = 4.** Valid internal threshold range: $K_I \in \{1, 2, 3, 4\}$. Any $K_I \geq 5$ produces zero candidates.

2. **Minimum encoder threshold.** With $K_I = 3$: requires $\theta \geq 1.2\sigma$; at $\theta = 1.0\sigma$ the cascade saturates at the root. With $K_I = 4$ and binary leaves: any $\theta$ from 1.0σ to 1.5σ is viable (1.0σ gives p_root≈59%, 1.5σ gives p_root≈0%, 1.2σ gives p_root≈1.5% which is the sweet spot).

3. **Leaf binarisation recommended for Mode A.** Mode C leaves with $K_I = 3$ give p_root≈47% (borderline SNR). Binary leaves ($K_L = 1$) give p_root≈24% (SNR ≈ 14). Binary leaves consistently outperform Mode C leaves for the same $K_I$ when internal thresholds are applied.

4. **Matched-filter compatibility.** The matched filter requires either (a) quasi-Gaussian statistics (Mode C or Mode B with $\theta \geq 2.5\sigma$) or (b) a sparse binary plane where FRB streaks are distinguished from single-pixel noise spikes by CCL (Mode A). Planes with $0.5 \lesssim p_\mathrm{root} < 1$ in binary mode, or near-uniform planes at the cap value in graded mode, produce SNR $\approx 0$ regardless of FRB strength.

5. **Mode B viable range.** For the NC 4-level tree, Mode B (`graded_cap=15`) requires $\theta \geq 2.5\sigma$ to avoid root saturation. At lower thresholds the DM-time plane collapses to a uniform matrix of 15s. For shallower trees (≤2 levels), Mode B works at $\theta \geq 1.6\sigma$.

6. **Width-dependent sensitivity floor (Mode A).** Binary mode SNR scales as $\sqrt{W}$ where $W$ is the pulse width in samples in the relevant scrunch band. Pulses spanning $\lesssim 8$ samples in their scrunch band produce binary SNR $\lesssim 5$, falling below any practical detection threshold. For the Northern Cross at $\delta t = 0.138$ ms: this corresponds to $W_\mathrm{ms} \lesssim 8 \times S \times 0.138$ ms (e.g. $\lesssim 4.4$ ms in the S=4 band). Mode A is not a uniform sensitivity penalty — it preferentially recovers wide, low-DM FRBs and systematically misses narrow, high-DM FRBs.
