# AHCO: A Distributional Proxy-Star and Anisotropic Trust-Region Framework for High-Dimensional, Low-Budget Mixed-Variable Black-Box Optimization

**Author:** Deepak Pandey (Independent Researcher)  
**Repository:** <https://github.com/eaheog-DecisionScience/AHCO-rust>  
**Implementation:** `ahco-rust` v0.1.5 (`ahco.rs`)

---

## Abstract

We formalize the Adaptive Hypothesis Coordinate Optimizer (AHCO), a derivative-free sequential optimization algorithm designed for mixed continuous–categorical black-box problems in the high-dimensional, low-budget regime ($B < d$). AHCO combines (1) a budget-adaptive grouped screening design with co-occurrence credit assignment, (2) a distributional relational graph of signed pairwise and 2-hop mediated *proxy-star* hypotheses alongside category-conditioned continuous expectations $\mathbb{E}[x_j \mid c_k = \ell]$, (3) an anisotropic coordinate-wise trust-region metric induced by relational coupling strength, (4) a flattened randomized regression-tree surrogate with runtime AVX2 evaluation, (5) a Thompson-sampled six-strategy bandit featuring piecewise distributional in-silico simulation, and (6) a two-phase metric-weighted finite-difference constraint projection operator. Across a reproducible 20-seed, 97-dimensional, 40-evaluation benchmark suite (`sphere`, `sparse-sphere`, `ellipsoid`, `rosenbrock`, and a 97-parameter `diabetes-mlp`), AHCO achieves the lowest/best median objective across all five tasks, outperforming Uniform Random Search, Optuna TPE, and Nevergrad OnePlusOne with sub-second optimizer overhead.

---

## 1. Problem Formulation

Consider a bounded mixed-variable maximization problem over the $d$-dimensional unit hypercube $\mathcal{X} = [0, 1]^d$ under a strict sequential evaluation budget $B \in \mathbb{N}$:

$$\max_{x \in \mathcal{X}} f(x) \quad \text{subject to} \quad v(x) \le 0,$$

where $f : \mathcal{X} \to \mathbb{R}$ is a derivative-free black-box objective and $v : \mathcal{X} \to \mathbb{R}$ is a constraint violation function (either a cheap known constraint $v_{\text{known}}(x)$ or an objective-reported violation $v_{\text{eval}}(x)$).

### 1.1 Mixed Coordinate Representation

Each coordinate $j \in \{1, \dots, d\}$ has type $k_j \in \{\text{Real}, \text{Categorical}(r_j)\}$ with $r_j \ge 2$:
- **Real coordinates:** $x_j \in [0, 1]$ maps linearly to physical bounds $[l_j, u_j]$ via $l_j + x_j(u_j - l_j)$.
- **Categorical coordinates:** $x_j$ is snapped to the centre of one of $r_j$ equal-width cells:
  $$\ell_j(x_j) = \min\left(\lfloor r_j x_j \rfloor,\, r_j - 1\right), \qquad \operatorname{snap}_j(x_j) = \frac{\ell_j(x_j) + \tfrac{1}{2}}{r_j}.$$
  For surrogate fitting over an active subset $A \subseteq \{1, \dots, d\}$, each categorical coordinate $j \in A$ is expanded into an $r_j$-dimensional one-hot vector, while real coordinates pass through unchanged.

### 1.2 Effective Score and Rank Transformation

Given $n$ evaluated points $\{(x^{(i)}, y^{(i)}, v^{(i)})\}_{i=1}^n$ (with non-finite values mapped to $-10^{100}$), AHCO assigns an effective score $s^{(i)}$:
- **Feasibility-First:** Feasible points ($v^{(i)} \le 0$) retain $s^{(i)} = y^{(i)}$; infeasible points receive $s^{(i)} = \min_{\text{feas}} y - 1 - v^{(i)}$.
- **Penalty (default weight $\lambda = 5$):** $s^{(i)} = y^{(i)} - \lambda \max(v^{(i)}, 0)$.

To stabilize tree splitting and correlation estimation against arbitrary objective scaling, effective scores $\{s^{(i)}\}_{i=1}^n$ are mapped to centered rank scores $\tilde{y}^{(i)} \in [-1, 1]$:
$$\tilde{y}^{(i)} = \frac{2\,\operatorname{rank}(s^{(i)})}{n - 1} - 1 \quad (n > 1),$$
where $\operatorname{rank}(s^{(i)}) \in \{0, \dots, n-1\}$ breaks ties in observation order.

---

## 2. Budget-Adaptive Grouped Bootstrap and Co-occurrence Screening

When $B$ is small (e.g., $B = 12$), allocating a fixed 6-point bootstrap leaves only half the budget for adaptive search. AHCO scales the initial grouped design size $N_s$ dynamically:

$$N_s(B) = \min\!\left(B,\; \operatorname{clamp}\!\left(\left\lfloor \frac{B}{3} \right\rfloor,\, 3,\, 6\right)\right).$$

For each bootstrap point $t \in \{1, \dots, N_s\}$:
1. Draw group count $g_t = \operatorname{clamp}(\operatorname{round}(d^{U_t}), 1, d)$ with $U_t \sim \mathrm{Uniform}[0.4, 0.9)$.
2. Draw group centres $c_{t,1}, \dots, c_{t,g_t} \stackrel{\text{i.i.d.}}{\sim} \mathrm{Uniform}[0.05, 0.95]$ and assign each coordinate $j$ a group label $L_{t,j} \sim \mathrm{Uniform}\{1, \dots, g_t\}$.
3. Set $x^{(t)}_j = \operatorname{clip}(c_{t, L_{t,j}} + \varepsilon_{t,j}, 0, 1)$ with $\varepsilon_{t,j} \sim \mathcal{N}(0, 0.04^2)$ for real coordinates, and draw uniformly over levels for categorical coordinates.

Using the rank scores $\tilde{y}^{(1)}, \dots, \tilde{y}^{(N_s)}$ of the bootstrap points, AHCO computes:
- **Co-occurrence pair affinity:** $C_{jk} = \sum_{t=1}^{N_s} \tilde{y}^{(t)} \mathbb{I}[L_{t,j} = L_{t,k}]$. Pairs with $C_{jk} > 0.20$ are merged via disjoint-set union to seed `early_blocks`.
- **Group-weighted marginal proxy maxima:**
  $$\hat{x}^{\text{grp}}_j = \frac{\sum_{t : \tilde{y}^{(t)} > 0} \tilde{y}^{(t)} x^{(t)}_j}{\sum_{t : \tilde{y}^{(t)} > 0} \tilde{y}^{(t)}}.$$

---

## 3. Active Subspace Selection and Marginal Proxy Maxima

After bootstrap and whenever a strict improvement ($s^{(n)} > \max_{i < n} s^{(i)} + 10^{-12}$) or trust-region restart occurs, AHCO selects an active coordinate set $A$ of size $m = \min(d, \max(k_{\max}, \min(d, 3)))$ (default $k_{\max} = 14$).

For each coordinate $j \in \{1, \dots, d\}$, let $z^{(i)}_j = 2x^{(i)}_j - 1 \in [-1, 1]$:
- **Real univariate effect:**
  $$e_j = \max\!\left(\left|\operatorname{corr}(z_j, \tilde{y})\right|,\; \left|\operatorname{corr}\!\left(z_j^2 - \tfrac{1}{3},\, \tilde{y}\right)\right|\right).$$
- **Categorical univariate effect:**
  $$e_j = \eta_j = \sqrt{\frac{\mathrm{SS}_{\text{between}}(\tilde{y} \mid \ell_j)}{\mathrm{SS}_{\text{total}}(\tilde{y})}}.$$
- **Bootstrap stability ($S_j$):** Across $K = 24$ shared random half-samples of size $\max(4, \lceil n/2 \rceil)$, $S_j$ is the fraction of subsamples where $|\operatorname{corr}(z_j, \tilde{y})| \ge 0.22$ (or $\eta_j \ge 0.22$).
- **Tree split-gain importance ($I_j$):** Normalized total squared-error reduction summed over all encoded columns of coordinate $j$ in a 35-tree randomized forest.

Coordinates are scored by $w_j = (e_j + 0.6 S_j + 0.8 I_j) \cdot \gamma_j$ (with $\gamma_j = 1.15$ if $j \in A_{\text{prev}}$), selecting the top $\lfloor 0.7 m \rfloor$ deterministically and sampling the remainder proportionally to $w_j + 0.05$.

For inactive coordinates ($j \notin A$), AHCO estimates marginal proxy maxima $x^*_j$:
- Real coordinates: maximizer on $[0, 1]$ of the quadratic regression $\tilde{y} \approx a z_j + b (z_j^2 - 1/3)$ (if $a^2 + b^2 > 10^{-12}$).
- Categorical coordinates: level $\ell$ maximizing mean $\tilde{y}$ among observations at level $\ell$.

---

## 4. Distributional Proxy-Star Relational Graph and Anisotropic Trust Regions

### 4.1 Signed Pairwise and Mediated Proxy-Star Hypotheses

For every pair of active real coordinates $(j, k)$, let $p^{(i)}_{jk} = z^{(i)}_j z^{(i)}_k$ and $r_{jk} = \operatorname{corr}(p_{jk}, \tilde{y})$. A direct hypothesis $h = (j, k, \delta_{jk}, c_{jk}, \varnothing)$ is retained when $|r_{jk}| \ge 0.15$ and its sign agreement across the $K = 24$ half-samples satisfies:

$$\pi_{jk} = \frac{1}{K}\sum_{b=1}^{K} \mathbb{I}\!\left[r^{(b)}_{jk} \cdot r_{jk} > 0\right] \ge 0.70,$$

with direction $\delta_{jk} = \operatorname{sgn}(r_{jk}) \in \{+1, -1\}$ (proportional vs. inverse coupling) and heuristic confidence:

$$c_{jk} = \pi_{jk} \cdot \min\!\left(\frac{|r_{jk}|}{0.40},\, 1\right).$$

**Transitive 2-hop composition:** Given two retained direct hypotheses $(j, u, \delta_{ju}, c_{ju})$ and $(u, k, \delta_{uk}, c_{uk})$ sharing mediator $u$, AHCO infers a mediated hypothesis $(j, k, \delta_{ju}\delta_{uk}, c_{ju}c_{uk}, u)$ whenever $c_{ju}c_{uk} \ge 0.20$, retaining the highest-confidence hypothesis per unordered pair $\{j, k\}$. Connected components of retained hypotheses induce interaction blocks $\mathcal{B}_1, \dots, \mathcal{B}_q$.

### 4.2 Cross-Category Mixed Conditioning

For each active categorical coordinate $c$ with levels $\{0, \dots, r_c - 1\}$ and each active continuous coordinate $j$, AHCO tracks the empirical conditioned expectation:

$$\mu_{j \mid c = \ell} = \mathbb{E}[x_j \mid \ell_c(x_c) = \ell] = \frac{1}{N_{c,\ell}} \sum_{i : \ell_c(x^{(i)}_c) = \ell} x^{(i)}_j.$$

When a candidate switches categorical levels ($\ell_c(x^{\text{cand}}_c) \neq \ell_c(x^{\text{anchor}}_c)$) and $N_{c,\ell} \ge 2$, the continuous proxy star is nudged toward the sample-weighted conditioned mean:

$$\hat{\mu}_{\text{switch}}(j) = \frac{\sum_{c \in \mathcal{C}_{\text{switched}}} N_{c,\ell_c}\, \mu_{j \mid c=\ell_c}}{\sum_{c \in \mathcal{C}_{\text{switched}}} N_{c,\ell_c}}.$$

### 4.3 Anisotropic Metric Trust Regions

Rather than using an isotropic hypercube of radius $\mathrm{TR}$ for all coordinates, AHCO scales each coordinate's trust-region radius according to its total relational coupling:

$$\mathrm{TR}_j = \mathrm{TR} \cdot \left(1 + \frac{1}{2} \kappa_j\right),$$

where $\kappa_j$ sums the clipped confidences $\operatorname{clip}(c_{jk}, 0, 1)$ of all retained hypotheses incident to $j$, plus the clipped conditioned-mean range $\operatorname{clip}(\max_\ell \mu_{j \mid c=\ell} - \min_\ell \mu_{j \mid c=\ell}, 0, 1)$ over categorical–continuous pairs with at least 2 observations per level.

---

## 5. Vectorized Randomized Forest Surrogate

Every two evaluations (or upon an active-set change), AHCO fits $T = 45$ randomized regression trees on the active encoded data and rank scores $\tilde{y}$. At each internal node with $\ge 5$ samples and depth $< 8$, $\lceil \sqrt{d_{\text{enc}}} \rceil$ random columns are inspected with 6 uniform random thresholds per column, selecting the split maximizing squared-error reduction (with child size $\ge 2$).

For fast candidate scoring, all $T$ trees are compiled into contiguous flat arrays (`FlatForest`: `split_features`, `thresholds`, `left`, `right`, `values`, `roots`). On x86-64 CPUs with AVX2, tree predictions are evaluated in 4-wide vector batches (`_mm256_set_pd` / `_mm256_cmp_pd` / `_mm256_blendv_pd`) with a portable scalar fallback, yielding empirical mean $\hat{\mu}(x)$ and population standard deviation $\hat{\sigma}(x)$, and UCB acquisition:

$$\alpha(x) = \hat{\mu}(x) + 1.4\,\hat{\sigma}(x).$$

---

## 6. Multi-Armed Bandit and Piecewise Distributional Simulation

AHCO selects among six proposal strategies $\mathcal{S} = \{\text{Ucb}, \text{Block}, \text{Direction}, \text{Inactive}, \text{ProxyStar}, \text{GroupHypothesis}\}$ using Thompson-style Beta–Gamma sampling:

$$\theta_s \sim \frac{\mathrm{Gamma}(w_s, 1)}{\mathrm{Gamma}(w_s, 1) + \mathrm{Gamma}(l_s, 1)}, \qquad s^* = \arg\max_{s \in \mathcal{S}_{\text{avail}}} \theta_s,$$

with exponential recency decay $w_s \leftarrow 1 + 0.96(w_s - 1)$, $l_s \leftarrow 1 + 0.96(l_s - 1)$ after each evaluation, and updates $w_{s^*} \leftarrow w_{s^*} + 1.2$ on improvement or $l_{s^*} \leftarrow l_{s^*} + 1.0$ otherwise. The base trust-region $\mathrm{TR}$ starts at $0.45$, expands by $1.5\times$ (up to $0.85$) after 2 consecutive improvements, contracts by $1/1.8$ (down to $10^{-3}$) after $\max(2, \lceil m/4 \rceil)$ consecutive failures, and restarts at $0.30$ around one of the top-6 points if $\mathrm{TR} \le 0.005$.

### Piecewise Distributional Simulation (`GroupHypothesis`)

For each step under `GroupHypothesis`:
1. **Piecewise Anchor:** Choose $x_{\text{anc}} = x^*$ with probability $0.70$, else $x_c$.
2. **Local Pseudo-Gradient & Noise:** Over the $4m + 8$ nearest neighbors to $x_{\text{anc}}$ in active coordinates, estimate slope $g_j = \frac{\operatorname{cov}(x_j - x_{\text{anc}, j}, \tilde{y})}{\operatorname{var}(x_j - x_{\text{anc}, j}) + 10^{-4}}$ and residual noise $\nu_j = \sqrt{\max(0, \operatorname{var}(\tilde{y}) - \operatorname{cov}(x_j - x_{\text{anc}, j}, \tilde{y})\,g_j)}$.
3. **Local vs. Global Proxy Star:** Construct $x^*_{\text{local}, j} = \operatorname{clip}(x_{\text{anc}, j} + \mathrm{TR}_j \operatorname{clip}(g_j, -1, 1), 0, 1)$, enforce signed relational consistency along retained hypotheses ($c_{jk} \ge 0.20$), and construct $x^*_{\text{global}}$ from marginal maxima.
4. **In-Silico Simulation Pool (192 candidates):** Sample blend $\beta \sim \mathrm{Uniform}[0.25, 0.75]$, form $\beta x^*_{\text{local}, j} + (1 - \beta) x^*_{\text{global}, j}$, add category-conditioned nudges when categoricals switch, suppress perturbation with probability $0.50$ on high-noise/weak-slope coordinates ($\nu_j > 0.45$ and $|g_j| < 0.20$), enforce signed relational consistency ($c_{jk} \ge 0.25$), set inactive coordinates to $x^*_j$ with probability $0.70$, and select the candidate maximizing $\alpha(x)$.

---

## 7. Two-Phase Metric Constraint Projection

When a cheap known constraint $v(x) > 0$ is violated, `project_feasible` repairs a candidate $x$ without consuming objective budget $B$:
1. Estimate the finite-difference gradient $\nabla v(x)$ over modifiable real coordinates with step $h = 10^{-4}$.
2. Using metric weights $w_j = \max(\mathrm{TR}_j / \mathrm{TR}, 1)$, form the weighted step direction $d_j = w_j (\nabla v(x))_j$ and denominator $D = \sum_j d_j^2$.
3. Execute two phases — 1 coarse step ($\text{max\_step} = 0.5$) followed by up to 11 fine steps ($\text{max\_step} = 0.25$) — with 6-step backtracking line search $\alpha \in \{\alpha_0 2^{-k}\}_{k=0}^5$:
   $$x_j \leftarrow \operatorname{clip}\!\left(x_j - \alpha \frac{v(x)\, w_j d_j}{D},\; 0,\; 1\right),$$
   accepting the first $\alpha$ that strictly reduces $v(x)$ after categorical snapping.

---

## 8. Empirical Evaluation

### 8.1 97-Dimensional, 40-Evaluation Suite (20 Seeds)

We evaluate AHCO (`v0.1.5` architecture, `kmax = 14`, $B = 40$, seeds `0..19`) against Uniform Random Search, Optuna TPE (10 startup trials), and Nevergrad OnePlusOne ($\sigma = 0.25$, bounded $[0,1]^d$) across four analytic objectives (optimum $0$) and a 97-parameter $10 \to 8 \to 1$ $\tanh$ MLP on `sklearn.datasets.load_diabetes` (75/25 split, `random_state = 2025`). Full artifacts are stored in [`benchmarks/results/adaptive-2026-11-21-97d-40eval-20seeds/`](./benchmarks/results/adaptive-2026-11-21-97d-40eval-20seeds/).

| Task ($d = 97$, $B = 40$) | AHCO Median [95% CI] | Optuna-TPE Median [95% CI] | Nevergrad-1+1 Median [95% CI] | Random Median [95% CI] |
|---|---:|---:|---:|---:|
| `sphere` | **-0.0448** [-0.0530, -0.0415] | -0.0774 [-0.0816, -0.0724] | -0.0952 [-0.1006, -0.0896] | -0.0941 [-0.0974, -0.0897] |
| `sparse-sphere` | **-0.0167** [-0.0247, -0.0142] | -0.0216 [-0.0282, -0.0150] | -0.0296 [-0.0354, -0.0206] | -0.0401 [-0.0474, -0.0348] |
| `ellipsoid` | **-0.0347** [-0.0419, -0.0266] | -0.0439 [-0.0496, -0.0381] | -0.0393 [-0.0452, -0.0374] | -0.0662 [-0.0704, -0.0625] |
| `rosenbrock` | **-101.01** [-124.88, -82.28] | -236.69 [-248.61, -222.69] | -305.83 [-346.07, -292.48] | -323.05 [-332.84, -311.19] |
| `diabetes-mlp` (train neg-MSE) | **-2.42** [-4.07, -1.92] | -4.89 [-6.20, -4.08] | -7.45 [-8.38, -6.10] | -7.70 [-9.37, -6.69] |
| `diabetes-mlp` (held-out MSE $\downarrow$) | **2.41** [1.85, 4.72] | 5.46 [4.33, 6.99] | 6.96 [4.84, 8.61] | 7.60 [6.23, 9.56] |

Holm-corrected two-sided Mann–Whitney U tests (`comparisons.csv`) confirm statistically significant improvements for AHCO over all three baselines on `sphere` ($p_{\text{Holm}} \le 1.56 \times 10^{-5}$) and `rosenbrock` ($p_{\text{Holm}} = 2.45 \times 10^{-6}$), and over Optuna-TPE ($p_{\text{Holm}} = 0.031$ on held-out MSE) and Nevergrad/Random ($p_{\text{Holm}} \le 0.0042$) on `diabetes-mlp`.

### 8.2 Note on Effective Dimensionality vs. Coordinate Count

In [`benchmarks/run_california_mlp.py`](./benchmarks/run_california_mlp.py), we also tested a 100-coordinate MLP tuning wrapper whose 100 coordinates collapse via slice means into only **9 effective degrees of freedom** at $B = 20$ evaluations. Under such degenerate parameterization and ultra-low budget, variance across seeds dominates (AHCO wins seeds 42 and 44; Optuna-TPE wins seed 43), underscoring that multi-seed evaluation and non-redundant parameterizations are essential for comparing high-dimensional optimizers.

---

## 9. Limitations and Future Work

- **Correlation-based screening:** Univariate linear/quadratic screening and product-correlation pair inference can miss high-order non-monotone interactions without pairwise signatures.
- **Scale-dependent penalty weights:** Under `ConstraintMode::Penalty`, the penalty weight $\lambda$ must be matched to the objective range.
- **Noisy objectives:** AHCO assumes deterministic or low-noise evaluations and does not maintain an explicit observation noise model.
- **Ablation studies:** While end-to-end 20-seed gains over AHCO-v4 (`-0.0526` $\to$ `-0.0448` on `sphere`, `-148.39` $\to$ `-101.01` on `rosenbrock`, `4.07` $\to$ `2.41` held-out MSE on `diabetes-mlp`) are established, isolated per-component ablations remain future work.
