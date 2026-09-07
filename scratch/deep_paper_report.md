# Deep Comparative Analysis of the Two Foundational Papers

This report provides a comprehensive, rigorous mathematical and algorithmic breakdown of the two papers provided in the project workspace:
1. **Chu et al. (IEEE TVT 2022 / arXiv:2110.10435):** *RSS-Based Multiple Sources Localization With Unknown Log-Normal Shadow Fading*
2. **Hu et al. (IEEE TSP 2025 / arXiv:2505.13070):** *RSS-Based Localization: Ensuring Consistency and Asymptotic Efficiency*

---

# PART I: Chu et al. (IEEE TVT 2022) — Multi-Source RSS Localization & SDU

## 1. Problem Formulation & System Model
* **Scenario:** $K$ unknown radio emitters located at $p_k = [x_k, y_k]^T \in \mathbb{R}^2$ ($k=1,\dots,K$) transmitting simultaneously.
* **Anchor Network:** $M$ base stations at known coordinates $a_i \in \mathbb{R}^2$ ($i=1,\dots,M$).
* **Superimposed Power Model:** Because transmitters operate simultaneously in the same frequency band, the total linear power received at anchor $i$ is the non-coherent sum of received signal powers:
  $$P_i = \sum_{k=1}^K P_{0,k} \left( \frac{\|p_k - a_i\|}{d_0} \right)^{-\beta} 10^{\epsilon_{i,k}/10}$$
  where $\epsilon_{i,k} \sim \mathcal{N}(0, \sigma^2)$ represents log-normal shadow fading with **unknown variance** $\sigma^2$.

## 2. Mathematical Challenges in Multi-Source RSS
1. **The Log-Normal Sum Problem:** The sum of independent log-normal random variables does not have a closed-form probability distribution.
2. **Fenton-Wilkinson Approximation:** Chu et al. use the Fenton-Wilkinson method to approximate the multi-source power sum by a single effective log-normal random variable $\Lambda_i \sim \text{LN}(\mu_{z,i}, \sigma_{z,i}^2)$, matching the first two moments.
3. **Severe Multi-Modality:** The likelihood function is non-convex in both the number of sources $K$, their unknown locations $\{p_k\}$, and their unknown transmit powers $\{P_{0,k}\}$.

## 3. The Proposed Sequential Dictionary Updating (SDU) Algorithm
Chu et al. reformulate multi-source localization into a sparse Bayesian compressive sensing (BCS) framework:
1. **Spatial Discretization:** The 2-D surveillance region $\mathcal{X}$ is discretized into $G = G_x \times G_y$ potential grid coordinates $\{g_1, g_2, \dots, g_G\}$.
2. **Dictionary Matrix Construction:** Construct $\mathbf{D} \in \mathbb{R}^{M \times G}$, where each column $j$ corresponds to the theoretical path loss vector from grid point $g_j$ to all $M$ anchors:
   $$D_{i,j} = \left( \frac{\|g_j - a_i\|}{d_0} \right)^{-\beta}$$
3. **Hierarchical Bayesian Formulation (Sparse Bayesian Learning):**
   * The linear observation vector is modeled as $\mathbf{y} = \mathbf{D}\mathbf{w} + \mathbf{e}$, where $\mathbf{w} \in \mathbb{R}^G$ is a sparse coefficient vector representing source powers at each grid node.
   * Assign Gaussian priors with individual hyperparameter variances $\alpha_j$: $w_j \sim \mathcal{N}(0, \alpha_j^{-1})$.
   * Assign Gamma hyperpriors to enforce sparsity ($\alpha_j \to \infty$ prunes non-source grid points).
4. **Sequential Dictionary Updating (SDU):**
   * **Coarse Search:** Solve BCS on a coarse grid (e.g., $20 \times 20$).
   * **Adaptive Thresholding:** Calculate threshold $\tau = \mu_w + c \cdot \sigma_w$. Columns with weight below $\tau$ are discarded.
   * **Fine Local Refinement:** Place high-density sub-grids around surviving peaks and re-run BCS.
   * **K-Means Clustering:** Apply $K$-means clustering to surviving active grid coordinates to extract the final $K$ emitter positions.

## 4. Strengths & Critical Failure Modes Identified in Our Project
* **Strengths:** Eliminates the need to know the number of sources $K$ in advance; robust against unknown noise variance $\sigma^2$ when sources have equal transmit powers.
* **Failure Modes & Audit Insights:**
  * **Unequal Emitter Power Failure:** When source powers differ significantly (e.g. $P_1 = 0\text{ dBm}$ vs $P_2 = -15\text{ dBm}$), the dominant emitter drives the global threshold $\tau$, causing SDU to completely prune the sub-grid around the weaker source ($100\%$ missed detection).
  * **High Computational Burden:** BCS requires $\mathcal{O}(M^3)$ or $\mathcal{O}(G^3)$ matrix inversions per Expectation-Maximization iteration.

---

# PART II: Hu et al. (IEEE TSP 2025) — Closed-Form Consistency & Asymptotic Efficiency

## 1. Problem Formulation & Theoretical Motivation
* **Scenario:** Single unknown target at $p = [x, y]^T \in \mathbb{R}^2$ with $M$ anchors at $a_i \in \mathbb{R}^2$.
* **Measurement Equation:**
  $$y_i = P_0 - 10\gamma \log_{10}\|p - a_i\| + v_i, \qquad v_i \sim \mathcal{N}(0, \sigma^2)$$
* **The Fundamental Dilemma Identified by Hu et al.:**
  1. **Linear Least Squares (LLS) Inconsistency:** Existing closed-form LLS algorithms square distance relations relative to a reference anchor. However, because $\mathbb{E}[10^{-v_i/10\gamma}] = \exp\left(\frac{\ln^2 10 \cdot \sigma^2}{200\gamma^2}\right) \ne 1$, standard LLS introduces an uncorrected systematic bias. As $M \to \infty$, LLS **does not converge to the true position** (it is inconsistent).
  2. **Convex Relaxations (SDP/SOCP):** Relax non-convex quadratic constraints into semidefinite cones. When shadow fading $\sigma$ is moderate-to-high, the relaxation gap is strictly non-zero, leading to asymptotic estimation bias.
  3. **Maximum Likelihood Estimation (MLE):** While MLE is asymptotically efficient, the likelihood surface is non-convex with numerous saddle points and local minima. Local gradient descent requires an initial guess already inside the global basin of attraction.

## 2. Hu’s Two-Step Analytical Estimator
Hu et al. solve this open problem by constructing a two-step estimator that guarantees both strong consistency and asymptotic efficiency with zero iterative optimization:

### Step 1: Bias-Corrected Transformed Linear Estimator ($\hat{p}^{(1)}$)
* Transform the logarithmic RSS into transformed range variables:
  $$z_i \triangleq 10^{\frac{P_0 - y_i}{10\gamma}} = d_i \cdot 10^{-\frac{v_i}{10\gamma}} = d_i \cdot \eta_i$$
* Compute the expected value and variance of the multiplicative log-normal noise factor $\eta_i$:
  $$\mu_\eta = \mathbb{E}[\eta_i] = \exp\left( \frac{\ln^2 10 \cdot \sigma^2}{200\gamma^2} \right)$$
* Correct the bias in the squared-distance linear formulation relative to reference anchor $a_1$:
  $$\mathbf{A} p = \mathbf{b}_{\text{corr}} + \mathbf{e}$$
* Solve the linear system in closed form:
  $$\hat{p}^{(1)} = (\mathbf{A}^T \mathbf{A})^{-1} \mathbf{A}^T \mathbf{b}_{\text{corr}}$$
* **Theorem 1 (Strong Consistency):** Hu et al. prove that as anchor count $M \to \infty$, $\hat{p}^{(1)}$ converges almost surely to the true transmitter coordinate:
  $$\hat{p}^{(1)} \xrightarrow{a.s.} p^*$$

### Step 2: Single-Step Gauss-Newton Refinement ($\hat{p}^{(2)}$)
* Starting directly from the consistent estimate $\hat{p}^{(1)}$, execute **exactly one** Gauss-Newton iteration on the non-linear range residuals:
  $$\hat{p}^{(2)} = \hat{p}^{(1)} - \left( \mathbf{J}^T(\hat{p}^{(1)}) \mathbf{J}(\hat{p}^{(1)}) \right)^{-1} \mathbf{J}^T(\hat{p}^{(1)}) \mathbf{r}(\hat{p}^{(1)})$$
* **Theorem 2 (Asymptotic Normality & CRLB Attainment):** Hu et al. prove that $\hat{p}^{(2)}$ achieves the Cramér-Rao Lower Bound asymptotically with optimal convergence rate:
  $$\sqrt{M}(\hat{p}^{(2)} - p^*) \xrightarrow{d} \mathcal{N}\left(0, \mathbf{F}^{-1}(p^*)\right)$$

## 3. Execution Speed & Small-Anchor Limitations (Our Project's Contribution)
* **Computational Speed:** Requires only one linear least-squares solve + one matrix update. In our benchmarks, it executes in **$0.06\text{ ms}$ ($60\ \mu\text{s}$)**—over $700\times$ faster than iterative solvers.
* **Small-Anchor Limitation ($M=6$):** Hu’s asymptotic theorems hold as $M \to \infty$. However, in realistic sparse sensor networks with only $M=6$ anchors, linearizing exponential shadow-fading noise inflates distance variance under moderate-to-high noise ($\sigma \ge 4\text{ dB}$). In our 1,000-scene evaluation:
  * At $\sigma = 0\text{ dB}$: Hu attains exact $0.00\text{ m}$ RMSE (perfect consistency).
  * At $\sigma = 4\text{ dB}$: Hu produces $1153.08\text{ m}$ RMSE, whereas multistart IPOPT with exact Hessian curvature tracks the CRLB floor ($597.37\text{ m}$) at $730.57\text{ m}$ RMSE.

---

# PART III: Synthesis & Comparative Mapping to Our Project

| Metric / Dimension | Chu et al. (IEEE TVT 2022) | Hu et al. (IEEE TSP 2025) | Our Manuscript (Khalaj, 2026) |
|---|---|---|---|
| **Target Setup** | Multiple Sources ($K \ge 1$) | Single Source ($K = 1$) | Single Source ($K = 1$) & Multi-Source Audit |
| **Noise Model** | Log-Normal Shadowing (Unknown $\sigma^2$) | Log-Normal Shadowing (Known $\sigma^2$) | Log-Normal Shadowing ($\sigma \in [0, 10]\text{ dB}$) |
| **Optimization Approach** | Sparse Bayesian Learning (BCS) + SDU Grid Refinement | Two-Step Closed-Form (Bias-Corrected LLS + 1 GN Step) | Multistart IPOPT with Exact Analytical Hessians |
| **Initialization Method** | $K$-Means on Active Dictionary Weights | Bias-Corrected Linear Closed-Form | Candidate Stratification (LHS vs. Uniform) + Top-3 Prescreening |
| **Theoretical Guarantees** | Sparse Recovery under RIP / Moments | Strong Consistency + Asymptotic CRLB Attainment | Exact Sampling Invariance + CRLB Bounds |
| **Typical Runtime** | $\approx 200\text{--}800\text{ ms}$ (BCS Matrix Inversions) | $\mathbf{0.06\text{ ms}}$ ($60\ \mu\text{s}$, single matrix step) | $\mathbf{45.42\text{ ms}}$ ($22.6\times$ speedup over 50-start search) |
| **Performance in Sparse Geometries ($M=6, \sigma \ge 4\text{ dB}$)** | Pruning errors under unequal powers | Variance inflation from log-normal linearization | **Closest to CRLB floor ($1.14\text{--}1.25\times$)** |
