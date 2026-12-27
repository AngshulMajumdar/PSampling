---
layout: default
title: "PSampling — tree-structured parallel sampling"
description: "Positive transfer contraction, conditional bridge reconstruction and computable path-law certificates."
---

# PSampling

### A tree-structured framework for parallel sampling

*Angshul Majumdar — Indraprastha Institute of Information Technology Delhi*

[Code and reproducibility archive](https://github.com/AngshulMajumdar/PSampling)

PSampling reorganizes a structured sampling problem as a balanced tree of
positive transfer operators. After constructing the tree, the endpoints are
sampled jointly and each midpoint is reconstructed from the normalized
product of its two child transfers. Disjoint branches can be sampled
concurrently.

The balanced construction and reconstruction have logarithmic dependency depth
in the number of transfers. This is a structural result, not a guarantee
of logarithmic arithmetic work, storage, or wall-clock speedup.

## 1. Coarea occupation trees

For targets expressed in energy coordinates, a compatible occupation
algebra uses the masses of disjoint energy intervals. A branch choice
selects a child in proportion to its occupation mass. Conditional energy
and level-coordinate reconstruction then recovers the target law. The
numerical example is coupled and nonseparable in two dimensions; it does
not imply a general high-dimensional coarea implementation.

A discrete set of quadrature nodes cannot converge in total variation to
an absolutely continuous target. The revised construction explicitly
reconstructs continuous samples. Omission of critical bands and tails
is charged separately from within-band quadrature and reconstruction error.

![Estimated full-TV upper bound versus coupled coarea grid size]({{ '/figures/revised_coarea.png' | relative_url }})

*Deterministic quadrature estimates from the archived coupled example. The
reported full-TV values are estimates of upper bounds, not interval-certified
enclosures. Finer grids reduce reconstruction error; smaller omitted bands
reduce the omission contribution.*

## 2. Positive compression and accuracy certificates

Contiguous group compression preserves entrywise positivity. The stored
parent need not equal the product of its stored children, so each bridge
conditional is normalized using the latter, with zero/nonfinite weights
rejected and products normalized in log scale. The certificate propagates
stored endpoint marginals and charges the resulting local errors. Candidate
caps are increased until the requested finite-grid certificate tolerance
is met, with an explicitly checked exact fallback.

![Positive group cap against certificate and deterministic bias]({{ '/figures/revised_certificate.png' | relative_url }})

*Archived quartic lattice: maximum observable bias and independent reference
diagnostic are shown alongside the computable stored-marginal certificate.
They are distinct quantities. At full width the cap stores exact singleton
groups.*

## 3. Matched-accuracy validation

The revised comparison uses a genuinely non-Gaussian quartic chain. Its
methods include certified and exact trees, serial FFBS, grouped tensor-train
sampling, MALA, and parallel tempering. The plot uses the archived
end-to-end timings and point-estimated maximum RMSE against an independent
continuous reference; no interpolation or extrapolation is used.

![Archived time versus maximum observable RMSE for six methods]({{ '/figures/revised_matched_accuracy.png' | relative_url }})

*Measured CPU comparisons are not theoretical speed guarantees. The timing
records predate the last numerical safeguards; the corrected deterministic
TT reference and stable normalization have been regression-tested, but
the complete stochastic benchmark has not been retimed. The Markov
replicates have shared data-dependent tuning. Their bootstrap intervals
describe empirical variability under the realized tuning configuration,
not unconditional confidence bounds.*

## 4. Spatial and time-sliced refinement

The finite-grid experiments vary spatial resolution alongside time slicing.
The accepted positive group cap differs from the numerical matrix rank;
stricter accuracy tolerances can require near-full-width storage.

![Accepted positive group cap relative to grid width as resolution increases]({{ '/figures/revised_refinement.png' | relative_url }})

*Finite refinement results, not an asymptotic rank law or a universal
performance crossover.*

## 5. Reproduce the revision

The reference implementation is Python/NumPy/SciPy. It uses dense matrices
and one BLAS thread for the benchmark. Gaussian and known Gaussian-mixture
experiments are separately calibrated with exact direct samplers exploiting
their known factorized structure.

The repository contains the full audited scripts, JSON numerical results,
stored cold-chain traces, deterministic regression, LaTeX result tables,
and figure-generation code. It also includes a small demonstration of
certified quartic-chain sampling.

[Installation and reproduction instructions](https://github.com/AngshulMajumdar/PSampling#installation-python-312)

[Historical project version](https://github.com/AngshulMajumdar/PSampling/tree/f73f8b6bb77d2a58d313a6363e30a7a40dfdccf5) —
the old headline speedups and rank extrapolations are not part of the
revised numerical evidence.
