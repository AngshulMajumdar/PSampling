# PSampling

**PSampling: A Tree-Structured Framework for Parallel Sampling**

Angshul Majumdar · Indraprastha Institute of Information Technology Delhi (IIIT-Delhi)

[Project page](https://angshulmajumdar.github.io/PSampling/) ·
[Repository](https://github.com/AngshulMajumdar/PSampling)

Research implementation and archival reproducibility material accompanying the
audited major revision (December 2026). This replaces the earlier
presentation-only repository contents. The implementation is **Python
(NumPy/SciPy)**, not Rust.

## Method

PSampling factorizes a structured target into positive transfer operators,
contracts intervals in a balanced tree, samples the endpoints, and reconstructs
midpoints from their conditional bridge distributions. Disjoint child intervals
can be processed concurrently. For a chain of L transfers the balanced tree
has logarithmic dependency depth; the total arithmetic work and storage remain
distinct quantities. The reference code deliberately uses dense matrices and
CPU execution, not a production parallel/GPU kernel.

The coarea construction is an alternative occupation-tree algebra for energy
bands: branch weights are masses, and energy and shell-coordinate reconstruction
are performed within the selected band. It is illustrated by a coupled
two-dimensional target. Continuous within-cell reconstruction, rather than
discrete quadrature-node draws, is necessary for the stated total-variation
consistency.

Positive compression uses contiguous column grouping (Ward-style merging)
rather than truncated SVD. The stored-marginal certificate charges the root
endpoint discrepancy and local normalized bridge discrepancies propagated
under the stored law. Invalid candidates are rejected; an exact singleton
fallback is mandatory. Actual conditioning and numerical rank depend on
the target and discretization. All reported finite-matrix TV guarantees
refer to the stated exact-arithmetic bound evaluated in floating point,
not an interval-certified computation.

## Installation (Python 3.12)

```bash
git clone https://github.com/AngshulMajumdar/PSampling.git
cd PSampling
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python demo.py
```

On Windows PowerShell activate with `.venv\Scripts\Activate.ps1` and
use `$env:OPENBLAS_NUM_THREADS="1"` (likewise for OMP and MKL).

The small demo constructs the audited quartic transfer tree, selects a
valid cap given a requested TV certificate tolerance, and draws a batch
of continuously reconstructed paths. Run `python demo.py --help`.
The demo is a functional example, not a new benchmark.

## Reproduce the audit without rerunning the benchmark

The following fast checks regenerate the corrected nonsymmetric TT
reference, exercise the positivity and normalization safeguards, verify
archived replicate means/RMSE/bootstrap calculations, and regenerate the
LaTeX result tables.

```bash
python experiments/independent_checks.py --update-tt-only
python experiments/final_regression.py
python experiments/make_tables.py
python plot_results.py
```

These scripts write generated results beside the archived data.
Run in a copy if you require the original file hashes to remain identical.
The original numerical files are identified in `MANIFEST.sha256`.
The regression checks the nonsymmetric message recursions against full
enumeration, invalid candidate/fallback rejection, log-domain categorical
normalization under underflow, the cap-48 certificate, and all stored Markov
means and RMSE statistics. No full stochastic benchmark is needed for this
audit.

## Repository contents

| File or directory | Purpose |
| --- | --- |
| `experiments/quartic.py` | Positive tree construction, certificate, bridge draws, FFBS, grouped TT, MALA and parallel tempering |
| `experiments/coarea.py` | Coupled nonseparable coarea reconstruction and independent Cartesian quadrature |
| `experiments/refinement_extra.py` | Coupled spatial/time-sliced refinement and tolerance selection |
| `experiments/gaussian_direct.py` | Exact direct Gaussian and known Gaussian-mixture sampling calibration |
| `experiments/independent_checks.py` | Exhaustive five-site grid check and corrected deterministic TT bias |
| `experiments/final_regression.py` | Fast independent enumeration, numerical safeguards and archive regression |
| `experiments/scale_diagnostics.py`, `experiments/spectral_residuals.py` | Transfer scales and actual positive-compression residual diagnostics |
| `experiments/*_results.json` | Original numerical records, including corrected deterministic references |
| `experiments/MALA_trace.npz`, `experiments/PT_trace.npz` | Stored cold-chain observable traces |
| `tables/` | LaTeX tables generated from archived numerical data |
| `plot_results.py`, `figures/` | Revised project-page figures generated from stored records |
| `demo.py` | Small example of the audited finite-grid implementation |
| `MANIFEST.sha256` | Integrity manifest for archived experiments and tables |
| `legacy/` | Historical version pointer and migration notes |

## Optional full reproduction

**Warning:** the following overwrites archived JSON/NPZ records and produces
new wall-clock measurements. Run it in a fresh working copy.
Use Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and one BLAS thread.

```bash
python experiments/coarea.py
python experiments/quartic.py
python experiments/refinement_extra.py
python experiments/independent_checks.py
python experiments/scale_diagnostics.py
python experiments/spectral_residuals.py
python experiments/gaussian_direct.py
python experiments/final_regression.py
python experiments/make_tables.py
python plot_results.py
```

## Results and interpretation

- Coupled coarea: deterministic histogram reconstruction and
  within-cell integration, not a Monte Carlo timing comparison.
- Quartic-chain benchmark: genuinely lossy transfer compression, including
  exact and compressed trees, FFBS, grouped TT, MALA and parallel tempering.
  The independent continuous reference is separate from the finite-grid
  reference. Operating points are selected by point-estimated maximum RMSE
  over three observables.
- Gaussian calibration: direct i.i.d. samplers exploiting known factorized
  covariance and mixture structure, not evidence of exact finite-rank
  general density transfers. The unverified old high-dimensional AIES
  comparison is not used.
- Coupled refinement: accepted compression caps and numerical ranks are
  recorded separately; the finite sweep does not establish a universal
  positive-rank exponent or an accuracy-dependent performance crossover.
- Stored Markov arrays have shape (8192, 24, 3), with the three columns
  representing squared site value, nearest-neighbour product and positive-site
  fraction. Transitions are separately simulated under pooled data-dependent
  tuning; starting states are reused after tuning. Bootstrap intervals describe
  replicate variability under the realized configuration, omit tuning-selection
  uncertainty, and are not formal unconditional confidence bounds.
- Timing provenance: the archived timings and samples were produced on an
  AMD EPYC 7763 CPU with one BLAS thread before the final numerical safeguards
  were added. The deterministic TT reference was corrected and guard behavior
  regression-tested; the complete stochastic benchmark was not retimed or
  rerun. Measured times do not establish accelerator performance.
- The mathematical matrix certificate needs O(L n²) storage; the separate
  exact-reference bridge diagnostic uses an additional O(n³) temporary array.
  The final stochasticity diagnostic streams the bridge calculation.

See the [project page](https://angshulmajumdar.github.io/PSampling/) for
figures and examples from the revised records. Historical plots and headline
speedups from the prior site are not carried forward.

## License

The existing repository's GNU Affero General Public License, version 3,
is retained verbatim. See [LICENSE](LICENSE).
