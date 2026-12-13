# What is the minimum achievable localization error?

Short answer, for the 2-Tx `uniform_test` distribution (N = 10⁴ molecules per Tx,
T = 1 s, r = 5 µm, D = 79.4 µm²/s, d ∈ [5.3, 15] µm):

| | MAPE (mean / median) | Angle error (mean) |
|---|---|---|
| **Cramér–Rao bound, unlabeled hits (the real problem)** | **1.70% / 1.54%** | **0.93°** |
| Cramér–Rao bound if every hit's Tx were known | 1.35% / 1.33% | 0.72° |
| Physics MLE (this folder, no training), 400 synthetic test scenes | 1.76% / 1.37% | 0.93° |
| Physics MLE on the 10 real raw scenes (bound for those scenes: 1.65% / 0.90°) | 1.93% / 1.17% | 1.05° |
| Paper (K-means + AngleNN + SizeNN) | 3.97% | 1.97° |
| DETR `k1nz7ccj` | 4.34% | 2.15° |
| K-means + count inversion | 12.9% | 7.0° |

(bounds and DETR on the paper's 2000 test scenes; the paper row is our re-run of its pipeline on the same scenes.)

Current learned models are ≈2.5× above the floor, and a maximum-likelihood
estimator built on the exact physics reaches the floor without any training.

---

## 1. Exact likelihood of the data

One molecule starts at x₀ = d·a (|a| = 1) outside an absorbing sphere of radius r.
Let h(u, t | d, a) be the joint density of the absorption direction u (per
steradian) and time t. Solving D∇²ĉ − sĉ = −δ(x − x₀) with ĉ = 0 on |x| = r in
the Laplace domain gives, by axial symmetry about a,

$$
h(u,t\mid d,a)=\sum_{\ell\ge0}\frac{2\ell+1}{4\pi}\,j_\ell(t;d)\,P_\ell(a\cdot u),
\qquad
\hat j_\ell(s;d)=\frac{k_\ell(qd)}{k_\ell(qr)},\quad q=\sqrt{s/D},
$$

with k_ℓ the modified spherical Bessel function of the second kind.
Checks: ℓ = 0 gives the textbook first-passage density
(r/d)(d−r)/√(4πDt³)·exp(−(d−r)²/4Dt), whose integral is
F_hit = (r/d) erfc((d−r)/√(4Dt)); s → 0 gives the exterior Poisson kernel
Σ(2ℓ+1)/(4π)(r/d)^{ℓ+1}P_ℓ.

Numerics (`hitting_density.py`): ratios k_ℓ(qd)/k_ℓ(qr) by a stable forward
recurrence, cumulative modes C_ℓ(t) = L⁻¹[ĵ_ℓ/s] by fixed-Talbot inversion
(32 nodes), ℓ ≤ 400, 61 log-spaced time bins (1e-5 … 1 s). C₀ matches the
closed form to 2·10⁻¹¹, C_ℓ(∞) = (r/d)^{ℓ+1}, densities integrate to F_hit.

**Validation against the simulator** (10 raw scenes, 20 Tx, 75 861 labeled hits):
probability-integral-transform KS distances, pooled, are 0.0028 (direction),
0.0035 (time) and 0.0025 (direction given time). The 5% critical value is
0.0049, so the formula is consistent with the simulator. Hit counts lie within
binomial noise of N·F_hit. Very close Tx show a slight time deviation
(simulator step 1 µs).

## 2. Fisher information

Each molecule is either not absorbed by T (probability 1 − F) or absorbed in
time bin b at direction u (density h_b(a·u | d) per steradian). With N
independent molecules, a binomial point process:

$$
\mathcal I = N\Big[\sum_b\int\frac{\nabla h_b\,\nabla h_b^{\!\top}}{h_b}\,d\Omega
+\frac{\nabla F\,\nabla F^{\!\top}}{1-F}\Big]
= \underbrace{\frac{N\,\nabla F\nabla F^{\!\top}}{F(1-F)}}_{\text{count}}
+\underbrace{N F\;\mathbb E_f\!\left[\nabla\log f\,\nabla\log f^{\!\top}\right]}_{\text{shape}},
\quad f=h/F .
$$

Here “count” is how many hits arrive, and “shape” is where and when they land.

**Single Tx, labeled.** By symmetry the matrix is diagonal in (two tangent
angles, d):

$$
\mathcal I_{\alpha\alpha}=N\pi\sum_b\int_0^\pi\frac{(\partial_\theta h_b)^2}{h_b}\sin\theta\,d\theta,
\qquad
\mathcal I_{dd}=2N\pi\sum_b\int_0^\pi\frac{(\partial_d h_b)^2}{h_b}\sin\theta\,d\theta+\frac{N F'^2}{1-F}.
$$

**Two Tx, unlabeled.** A hit's source is not observed. We give the estimator
the number of hits from each Tx for free (this only adds information, so the
result is still a lower bound). The hits are then a mixture with density
p = (h₁ + h₂)/(F₁ + F₂), and

$$
\mathcal I = \sum_k \frac{N F_k'^2}{F_k(1-F_k)}\,e_{d_k}e_{d_k}^{\!\top}
+ N(F_1+F_2)\;\mathbb E_p\!\left[\frac{\nabla p\,\nabla p^{\!\top}}{p^2}\right],
\qquad
\partial_{d_k}p=\frac{\partial_d h_k-h_kF_k'/F_k}{F_1+F_2}.
$$

The expectation is computed by Monte Carlo from p (40k samples per scene;
160k samples change the mean bound by < 0.1%). Positions:
‖Δp‖/‖p‖ ≈ ‖(Δd/d, θ_x, θ_y)‖, averaged over the Gaussian N(0, 𝓘⁻¹).

## 3. Results

### Single transmitter, hits labeled (`crb_single.py`)

| d (µm) | F_hit(1 s) | angle bound | (without time) | mean-direction estimator | distance bound | count-only | MAPE bound |
|---|---|---|---|---|---|---|---|
| 5.3 | 0.925 | 0.043° | 0.055° | 0.137° | 0.032% | 0.169% | 0.09% |
| 7 | 0.624 | 0.27° | 0.35° | 0.42° | 0.18% | 0.41% | 0.53% |
| 10 | 0.346 | 0.68° | 0.82° | 0.85° | 0.36% | 0.59% | 1.28% |
| 13 | 0.202 | 1.13° | 1.29° | 1.30° | 0.49% | 0.70% | 2.08% |
| 15 | 0.142 | 1.46° | 1.62° | 1.63° | 0.56% | 0.75% | 2.67% |

* The two practical estimators behave as predicted. With true labels, the
  measured mean-direction error (~1.0°) and count-inversion error (0.56%) agree
  with their formulas.
* Direction is the dominant term. Distance is cheap: the shape of the hit
  pattern (angular spread plus timing) gives up to 5× better distance than the
  count alone.
* **The DETR's input representation is not the bottleneck.** HEALPix
  nside = 8 × 20 time bins on [0, 0.5 s] keeps almost all the information:
  0.70° vs 0.68° and 0.36% vs 0.36% at d = 10; 0.17° vs 0.14° at d = 6.

### Two transmitters, unlabeled (`crb_mixture.py`, paper's 2000 test scenes)

| angular separation | bound MAPE | labeled bound | DETR k1nz7ccj | DETR / bound |
|---|---|---|---|---|
| 0–20° | 2.90% | 1.39% | 6.94% | 2.4 |
| 20–40° | 2.01% | 1.31% | 5.77% | 2.9 |
| 40–60° | 1.74% | 1.32% | 4.91% | 2.8 |
| 60–90° | 1.67% | 1.37% | 4.45% | 2.7 |
| 90–120° | 1.52% | 1.34% | 3.89% | 2.6 |
| 120–180° | 1.49% | 1.36% | 3.30% | 2.2 |

| Tx distance | bound | DETR | DETR / bound |
|---|---|---|---|
| 5–7 µm | 0.31% | 4.25% | **13.7** |
| 7–9 µm | 0.86% | 3.24% | 3.8 |
| 9–11 µm | 1.49% | 3.46% | 2.3 |
| 11–13 µm | 2.27% | 4.66% | 2.1 |
| 13–15 µm | 3.19% | 5.90% | 1.9 |

* Not knowing which hit came from which Tx costs only 1.35% → 1.70% on
  average. It matters mostly when the Tx are < 40° apart.
* The DETR is about 2.5× above the floor everywhere, and 14× above it for close
  Tx. There its errors look like an absolute-precision floor of about 0.25 µm
  (5–6 µm: 2.4° angle, 2.1% distance, +1.4% distance bias). The loss is in
  absolute µm, so relative accuracy on close Tx is not rewarded; a
  relative/log-distance loss would target this directly.

## 4. The bound is achievable: physics MLE (`mle.py`)

$$
\log L = \sum_i \log\frac{h(u_i,b_i\mid d_1,a_1)+h(u_i,b_i\mid d_2,a_2)}{F_1+F_2}
+\log\mathcal N\!\big(n;\,N(F_1+F_2),\,N\textstyle\sum_k F_k(1-F_k)\big)
$$

The fit starts from K-means plus count inversion and uses L-BFGS-B. It takes
about 0.35 s per scene on one CPU and uses no training data.

| data | MLE MAPE (mean / median) | MLE angle | bound | ratio |
|---|---|---|---|---|
| 400 test scenes sampled from the exact model | 1.76% / 1.37% | 0.93° | 1.74% / 0.95° | 1.01 |
| the 10 real simulator scenes (20 Tx) | 1.93% / 1.17% | 1.05° | 1.65% / 0.90° | 1.17 |

By separation (synthetic), MLE / bound = 0.89, 0.98, 1.01, 1.02, 1.04 for
0–20°, 20–40°, 40–60°, 60–90°, 90–180°. No Tx had an error above 5× its bound.
On the same synthetic scenes K-means gives 12.95% / 7.0°, matching its
real-data numbers (12.7% / 6.9°), so the synthetic scenes are representative.
On real data the remaining 17% gap is within noise for 20 Tx and may partly come
from simulator discretisation (fitted effective radius ≈ 5.06 µm,
N_eff ≈ 9830). Calibrating r and N would remove that.

## 5. Best error for ANY method: Bayes risk (`bayes_risk.py`)

The bound in §3 covers only unbiased estimators, and a neural net is biased.
The quantity that covers every method is the Bayes risk under the dataset's own
prior (d ~ U[5.3, 15] µm, directions uniform, as in `config.csv`). It is the
smallest average error any estimator can reach. For each synthetic scene the
exact posterior is sampled by importance sampling. The proposal is a
multivariate t (ν = 6) centred at the MLE, with 1.5× the inverse FIM as its
scale, in gnomonic tangent coordinates plus d. The likelihood is exact: the
mixture term, the total count, and a Gaussian correction from the i.i.d.
mixture to fixed N molecules per Tx. The Bayes estimate for relative error is
the posterior-weighted geometric median. Its posterior expected loss, averaged
over scenes, estimates the Bayes risk with no reference to the truth.

| set | scenes | posterior exp. loss (= Bayes risk) | CRB on same scenes | Bayes est. realised | MLE realised | median ESS |
|---|---|---|---|---|---|---|
| random test scenes | 125 | 1.755% / 0.948° | 1.730% / 0.945° | 1.661% | 1.668% | 1880 / 3000 |
| separation < 20° | 50 | 2.46% | 2.36% | 2.28% | 2.42% | 1550 |
| separation < 5° | 2 | 6.2% | 6.0% | 6.1% | 7.3% | 160 |

Per scene, (posterior expected loss)/(CRB) has median 0.999 and 5–95% range
0.97–1.06. Paired difference: +0.028 ± 0.011 percentage points (MAPE) and
+0.005 ± 0.005° (angle). Rescaling the 2000-scene CRB mean by the ratio of sums
(1.016) gives **Bayes risk ≈ 1.72% MAPE, ≈ 0.93° angle** on the paper's test
distribution. The MLE reaches it: realised MLE − Bayes = 0.007 ± 0.014 points.
Below about 5° of separation, the MLE loses roughly 1 point to the Bayes
estimator.

Why the bound is essentially exact here: each Tx gives 10³–10⁴ hits. The
posterior is about 0.05 µm wide while the prior spans 9.7 µm, so the prior
adds about 3×10⁻⁵ of the Fisher information (Van Trees). Bernstein–von Mises
then makes the posterior Gaussian with the inverse FIM as covariance.

## 6. Caveats

* Assumes the number of Tx is known (as in both the paper and the 2-Tx DETR),
  and that N, D, r and T are known exactly.
* The count part gives the per-Tx counts for free, which keeps it a valid lower
  bound.
* Same machinery extends to K Tx (mixture of K components) and to the 3/4-Tx
  sets; not computed yet.

## Reproduce

```bash
cd multi-tx/analysis
python crb_single.py                                     # single-Tx table
python crb_mixture.py --scenes <split csv> --out crb.csv # 2-Tx bound per scene (~2 min / 2000 scenes)
python mle.py --cache density_bank.npz                   # MLE on the 10 raw scenes
python mle.py --cache density_bank.npz --synthetic 400 --scenes <split csv>
python bayes_risk.py --cache density_bank.npz --scenes <split csv> --n_random 60   # ~30 s / scene
python bayes_risk.py --cache density_bank.npz --n_random 0 --n_close 50         # separation < 20 deg
```

`density_bank.npz` (~290 MB, built on first run in ~3 min) caches the exact
densities on a 0.05 µm distance grid. The raw data and `config.csv` are taken
from the paper repo (`nanonetworking/multitx-cluster-guided/dataset`).
