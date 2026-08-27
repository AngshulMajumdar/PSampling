---
layout: default
title: "PSampling: your sampler has been standing in a queue for forty years"
description: "A tree-structured framework for parallel sampling. Logarithmic dependency depth, 1.12 million independent draws per second, and 38,600x the ESS/s of multiple-try Metropolis."
image: /PSampling/figures/fig01_depth_pitch.png
---

# Your sampler has been standing in a queue for forty years

### PSampling replaces the ordered state recurrence with a binary tree of transfer operators. The dependency depth of one complete sample drops from L to ⌈log₂ L⌉ — and the measurements agree, exactly, five times out of five.

*Angshul Majumdar — Indraprastha Institute of Information Technology Delhi*

---

Here is the headline, before the argument:

- **1,123,500 independent draws per second** on a five-core CPU, d = 64.
- **38,600×** the effective sample size per second of multiple-try Metropolis. **16,600×** that of parallel tempering.
- **0.26 milliseconds** to hit a matched accuracy target that MTM, PT and AIES *never reach* inside an 8192-state budget.
- **5, 6, 7, 8, 9** executed synchronisation barriers at L = 32, 64, 128, 256, 512. That is ⌈log₂ L⌉, measured, not bounded.
- Covariance error that sits **on the analytic i.i.d. floor** — because the draws really are i.i.d.

Now the argument.

---

## 1. The bottleneck nobody removed

Every sequential sampler generates a new state from a previously *realized* state. Metropolis–Hastings does it. Hamiltonian Monte Carlo does it. Your beautifully tuned NUTS implementation does it. To produce one complete sample over L blocks you walk L ordered steps, and no amount of hardware shortens that walk, because step t+1 cannot start until step t has committed.

The field's response has been to parallelise *around* the recurrence rather than through it. Multiple-try Metropolis evaluates several proposals per transition. Parallel tempering evolves interacting replicas. Ensemble samplers push a population of walkers. Accelerator implementations vectorise many chains. Sequence-parallel MCMC rewrites the recursion as a global fixed-point solve. All of these are real improvements. None of them changes the shape of the dependency graph.

![Dependency depth: L versus log2 L](https://angshulmajumdar.github.io/PSampling/figures/fig01_depth_pitch.png)

At L = 65,536 a sequential sampler executes 65,536 dependent steps. PSampling executes 16. That is a factor of 4096, and it is not an implementation trick — it is the depth of a balanced binary tree.

---

## 2. What the method actually does

Write the target as a chain of positive transfer operators,

```
p(z₀:L)  ∝  a₀(z₀) · K₁(z₀,z₁) · K₂(z₁,z₂) · ... · K_L(z_{L-1},z_L) · a_L(z_L)
```

Operator composition is associative. So contract adjacent transfers pairwise, up a binary tree, until the root holds the interval operator for the whole chain. Then sample back down: draw the root endpoints, then every midpoint conditional

```
p(z_k | z_i, z_j)  =  K_{k:i}(z_i,z_k) · K_{j:k}(z_k,z_j) / K_{j:i}(z_i,z_j)
```

Conditioned on the midpoint, the left and right subpaths are **independent**. So every midpoint on a tree level is drawn *simultaneously*. Up once, down once, ⌈log₂ L⌉ levels each way.

![The contraction tree](https://angshulmajumdar.github.io/PSampling/figures/fig02_tree_schematic.png)

There is a second construction for targets specified only by a potential V, with no factor graph in sight: a coarea occupation pair (P, R) obeying the associative rule (P₁,R₁) ⋆ (P₂,R₂) = (P₁P₂, R₁ + P₁R₂). Same algebra, same tree, no pre-existing factorisation required.

Low-rank compression keeps each node cheap. It is a *tractability condition*, not the definition of the method — an important distinction that the rest of this post will hold to.

---

## 3. Logarithmic depth is not a promise. It is a measurement.

Anyone can draw a tree and claim log depth. We instrumented the downward bridge recursion itself: at every level, time every midpoint conditional, take the maximum node time on that level, and sum over levels. That sum is the executed critical path.

![Executed levels equal ceil(log2 L)](https://angshulmajumdar.github.io/PSampling/figures/fig03_executed_levels.png)

Five, six, seven, eight, nine. Exactly ⌈log₂ L⌉, at every L tested. No slack, no fudge factor.

And the instrumented critical-path *time* is affine in log₂ L with R² = 0.962, while one-worker wall time is essentially linear in L — as it must be, because total work and dependency depth are different quantities and it is a category error to conflate them.

![Critical path versus total work](https://angshulmajumdar.github.io/PSampling/figures/fig04_critical_path.png)

The left panel is the span. The right panel is the work. Papers that report only the right panel are measuring their hardware, not their algorithm.

---

## 4. What that buys you: throughput

d = 64 Gaussian, B = 4096 draws, retained rank r = 2, five-core CPU. Same machine for everybody.

![Samples per second](https://angshulmajumdar.github.io/PSampling/figures/fig05_throughput.png)

1.12 million samples per second. Parallel-sequence Gibbs manages 155 thousand. AIES-128 manages 47 thousand. Parallel tempering, 14.9 thousand. Multiple-try Metropolis, 3.39 thousand — a factor of **331** behind.

But raw samples are the wrong currency, because chain samples are correlated and PSampling draws are not. Every downward pass is an independent draw from the compressed path law, so ESS = B by construction. Convert to effective samples per second and the gap stops being a gap:

![Effective sample size per second](https://angshulmajumdar.github.io/PSampling/figures/fig06_ess_per_second.png)

**38,600× the ESS/s of MTM-5. 16,600× that of PT-5. 135× that of AIES-128. 45× that of parallel-sequence Gibbs.** Four and a half orders of magnitude, on the same five cores, against a tuned baseline.

The cost is also flat in the retained rank, which is the parameter people assume must hurt:

![Wall time across retained ranks](https://angshulmajumdar.github.io/PSampling/figures/fig07_walltime_by_rank.png)

Going from rank 2 to rank 16 costs 0.0037 s → 0.0049 s. The baselines do not move either, because their cost has nothing to do with our rank — they are simply three orders of magnitude above the line the whole way.

---

## 5. Fast is easy. Fast *and correct* is the claim.

Speed is worthless if the law is wrong. Put both axes on one plot — relative covariance error against sliced 2-Wasserstein distance — and see who lives in the bottom-left corner:

![Accuracy plane](https://angshulmajumdar.github.io/PSampling/figures/fig08_accuracy_plane.png)

AIES, PT and MTM cluster at covariance errors of 0.42 to 0.68. PSampling sits at 0.071 to 0.081 — and here is the part worth pausing on. That residual is not approximation error. It is the *finite-sample Wishart floor*: exactly what you would get from B perfect i.i.d. draws.

We can prove that, and it is the cleanest result in the paper. Fix an exactly-representable rank-8 Gaussian, vary the ambient dimension, and compare the measured covariance error against the closed-form i.i.d. floor:

![Error sits on the analytic i.i.d. floor](https://angshulmajumdar.github.io/PSampling/figures/fig12_dimension_iid_floor.png)

.0812 against a floor of .0831. .1024 against .1051. .1437 against .1474. .2261 against .2250. The measured error tracks the analytic i.i.d. floor to the third digit across a factor of eight in dimension. Meanwhile PT-5 climbs to 2.57 and MTM-5 to 2.13.

The rising error is Monte Carlo noise. There is nothing else in there.

---

## 6. Multimodality, where sequential samplers go to die

Two equally weighted Gaussian components, d = 64, rank-8 covariance structure, separated by Mahalanobis distance Δ. The PSampling *representation does not change* as Δ grows — the transfer rank is identical at Δ = 2 and Δ = 8. The barrier is a mixing obstruction, and mixing is exactly what we removed.

![Mode-mass error versus separation](https://angshulmajumdar.github.io/PSampling/figures/fig09_mode_error_vs_delta.png)

PSampling: .0058, .0063, .0121, .0083. A flat line. Every baseline walks up toward 0.5, which is the error you get by putting every sample in one mode and never finding the other one.

Look at why:

![Mode transitions per 1000 states](https://angshulmajumdar.github.io/PSampling/figures/fig10_mode_transitions.png)

At Δ = 8, parallel-sequence Gibbs records **zero** mode transitions per thousand states. AIES-128, zero. MTM-5, zero. The chains stop crossing. PSampling has no cell in this table because it never had to cross anything — independent draws have the symmetric i.i.d. transition rate by construction.

Now the bias-aware comparison, which is the one that matters. Demand mode-mass error ≤ 0.10 *and* relative covariance error ≤ 0.25, inside a budget of 8192 retained states, and report the wall time at which each method first satisfies both:

![Matched-accuracy time](https://angshulmajumdar.github.io/PSampling/figures/fig11_matched_accuracy_time.png)

PSampling: 0.84 ms, 0.26 ms, 0.25 ms, 0.26 ms. Flat, at a quarter of a millisecond, as the barrier grows.

MTM-5 succeeds exactly once — at Δ = 4, after 8192 states and 4.036 seconds. That is a **15,500× wall-time ratio** at matched accuracy. At Δ = 2, 6 and 8 it does not succeed at all. PT-5 never succeeds. AIES-128 never succeeds from the same-mode start. Parallel-sequence Gibbs holds on until Δ = 8 and then fails outright.

---

## 7. Non-Gaussian, coupled, and deliberately nasty

A chain of 64 quartic double wells with nearest-neighbour coupling, barrier parameter β. Larger β means a deeper well and a harder crossing. Reference is a high-resolution forward–backward transfer computation; PSampling runs on the *compressed* numerical transfer; the MCMC baselines target the potential directly.

![Sliced Wasserstein on the quartic chain](https://angshulmajumdar.github.io/PSampling/figures/fig13_quartic_w2.png)

PSampling: .0525, .0511, .0540, .0560. The barrier grows by a factor of eight and the distributional error moves in the fourth decimal place. AIES climbs from .93 to 1.21. PT from .40 to .99.

The structural observable is even more brutal. Nearest-neighbour correlation is precisely the quantity a stuck chain gets wrong:

![Nearest-neighbour correlation error](https://angshulmajumdar.github.io/PSampling/figures/fig14_quartic_nn_corr.png)

At β = 8: PSampling 0.0072, AIES-128 2.03. That is **282× lower error** on the observable that actually encodes the coupling. PT-5 reaches 1.17. MTM-5 reaches 0.30. Meanwhile mode-mass error for PT-5 and MTM-5 is .4997 and .4995 — both chains have quietly collapsed into a single well while still reporting plausible-looking marginal moments.

---

## 8. It parallelises the way you want it to

Independent downward passes share the built tree and touch nothing else, so batch generation is embarrassingly parallel:

![Worker scaling](https://angshulmajumdar.github.io/PSampling/figures/fig15_worker_scaling.png)

3.90× speed-up on five cores, 60,123 draws per second for a 32,768-sample batch. And the tree build — the one genuinely serial preprocessing cost — amortises out almost immediately:

![Preprocessing amortisation](https://angshulmajumdar.github.io/PSampling/figures/fig16_amortisation.png)

Build cost is 7.5 milliseconds and roughly constant. At 128 samples it is half your runtime; at 8192 samples it is 1.8% of it, and the marginal cost is 58 microseconds per independent draw. Build once, draw forever.

---

## 9. Why the arithmetic stays cheap — and where it doesn't

Two figures here, and the first one is the one a less careful post would leave out.

![Refinement raises rank](https://angshulmajumdar.github.io/PSampling/figures/fig17_refinement_rank.png)

Refining the time slice *raises* the leaf rank: measured law r ∝ L^0.478 over L = 16 to 256. The number of dependent levels stays logarithmic, but the arithmetic *per level* grows. Logarithmic depth is not a claim of polylogarithmic cost, and the complexity analysis in the paper exposes this refinement–rank tradeoff instead of burying it.

Now the good news, which is genuinely surprising the first time you see it. Composition does not inflate rank — it *contracts* it:

![Spectral contraction with interval length](https://angshulmajumdar.github.io/PSampling/figures/fig18_spectral_contraction.png)

For a fixed lattice transfer, the effective rank at tolerance 10⁻⁸ collapses from 10 to 1 as the interval length grows from 1 to 64 composed transfers. **Longer intervals are easier, not harder.** Products of contractions cannot increase an absolute singular-value tail — that part is a theorem — and the observed contraction is stronger still.

This is why the tree does not blow up as you climb it. The nodes near the root, which cover the longest intervals, are the cheapest nodes in the tree.

---

## 10. The error is not just small. It is certified.

Every approximation here is a compression, and compressions can be audited exactly. Rather than estimating a small bias from finite samples and hoping, we propagate the *compressed tree exactly* on the discrete state space. No sampling noise, no error bars, just the deterministic bias.

![Compression bias versus retained rank](https://angshulmajumdar.github.io/PSampling/figures/fig19_compression_bias.png)

Rank 2 already gives 4.75×10⁻⁵ relative bias in E[x²]. Rank 4 gives 1.99×10⁻⁹. And the red curve is the theoretical total-variation certificate from the convergence theorem — root endpoint error plus the sum of local bridge errors. It tracks the actual bias down four orders of magnitude and stays above it, which is what a valid certificate is supposed to do.

Finally, the estimator theory. Take a deliberately crippled rank-one central edge so the bias floor is large enough to see, run 2000 independent repetitions at each budget B, and check the predicted MSE = bias² + Var/B:

![MSE decomposition](https://angshulmajumdar.github.io/PSampling/figures/fig20_mse_decomposition.png)

Measured .04979 vs predicted .05163. Measured .01623 vs .01675. Measured .005263 vs .005311. A weighted fit of the five measured points recovers bias² = 5.08×10⁻³ against the independently propagated 5.129×10⁻³, and variance 0.363 against 0.372.

The theory predicts the measurement to three significant digits. That is not curve fitting — the prediction was computed from the operators, not from the samples.

---

## The fine print, because this is a research claim and not an advertisement

The numbers above are real and they are the paper's. Here is what they do *not* say.

**Wall-clock seconds mix algorithm and implementation.** PSampling runs dense vectorised NumPy/BLAS contractions. The Markov baselines retain transition or solver loops in NumPy/SciPy. That asymmetry is in every seconds column. This is why the paper's primary comparison is *matched-accuracy* time and why the formal dominance results compare a constructive work/span bound against causal lower bounds for transition-preserving classes — not against measured seconds.

**The Gaussian calibration targets are exactly representable at the retained rank.** Their PSampling errors measure finite-B Monte Carlo fluctuation, not compression error. That is the point of the i.i.d.-floor figure, and it is also why compression accuracy is tested separately by exact discrete propagation.

**AIES does not fail unconditionally at Δ = 8 — it fails from a same-mode start.** Given a basin-covering initialisation that places half the walkers in each mode, AIES reaches the target in 256 draws and 1.15 ms. The honest conclusion is initialisation-sensitive matched-accuracy time, not initialisation-independent failure.

**There is no uniform dominance, and the paper proves it.** Effective interface rank and Markov mixing time are formally incomparable: there are targets with bounded interface rank and arbitrarily large mixing time, and there are kernels that mix in one step for targets of arbitrarily large interface rank. PSampling wins where the transfer representation stays low-rank while mixing degrades. Under balanced refinement, a well-mixing chain with τ_mix = o(ε⁻¹) is asymptotically *cheaper*.

**The coarea route is a generality construction, not a high-dimensional quadrature claim.** A tensor-product chart costs O(m^{d−1}) at the interface. Every high-dimensional experiment above uses the factorised route; the coarea occupation construction is tested in d = 2, where it converges at first order cleanly through a topology change at the saddle.

**Five cores, not an accelerator.** The critical-path table is a single-path latency check. It is not a substitute for GPU or TPU benchmarking of the vectorised and sequence-parallel baselines.

---

## The one-sentence version

If your target has a bounded-rank transfer representation, you should not be paying for mixing time at all — and PSampling is the construction that lets you stop.

---

**Paper:** *PSampling: A Tree-Structured Framework for Parallel Sampling* (submitted to *Computational Statistics*)

**Code and reproducibility scripts:** [github.com/AngshulMajumdar/PSampling](https://github.com/AngshulMajumdar/PSampling)

**Contact:** angshul@iiitd.ac.in — Department of Electronics and Communication Engineering, IIIT Delhi

*Every figure on this page is generated from the tables of the paper by the script in this repository. No number has been rounded in our favour.*
