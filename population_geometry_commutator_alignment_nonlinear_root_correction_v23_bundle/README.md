# Population Geometry v23 — Commutator Alignment & Nonlinear Root Correction Audit

Classification: NUMERICAL_DIAGNOSTIC_ONLY.

## Purpose
Separate the part of the frozen-response root error recoverable along the v22 operation-order correction from its orthogonal complement. Compare that one-direction correction with fixed, local Newton updates on the projected piecewise-affine profiles. This is an audit of existing interpolants, not a new solver run.

## Run
Python 3.13 recommended; NumPy and pandas in requirements.txt. From the population workspace:

```bash
B=population_geometry_commutator_alignment_nonlinear_root_correction_v23_bundle
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash "$B/scripts/run_on_server.sh" \
  --parent-v8 population_geometry_v8 --parent-v18 population_geometry_v18 \
  --parent-v22 population_geometry_v22 --out-dir population_geometry_v23 \
  2>&1 | tee population_geometry_v23.log
zip -r "${B%_bundle}_sendback.zip" population_geometry_v23 population_geometry_v23.log "$B"
```
Parents can also be sendback ZIPs; the output directory must be empty. The launcher authenticates the source manifest; the script authenticates all parent output entries and checks shared v8/v18 provenance. `--self-test` runs synthetic 3-4-5 and piecewise Newton checks only.

## Definitions and tests
For each of 64 width-8 windows and five inherited projectors, let F be the frozen estimate, A the re-solved projected roots, and P the post-response projected estimate. Set e=A-F, t=P-F (the negative of v22's exported commutator_difference). Alpha=(e.t)/(t.t), parallel=alpha*t, perpendicular=e-parallel. The Pythagorean split and gain identity are checked. The norm fractions are nonnegative, whereas alpha and cosine are signed. The illustrative near-3-4-5 screen is |parallel_fraction-0.8| <= 0.01; it is not an inferred physical ratio.

Construct projected profiles using the authenticated v22 raw-coordinate projector and v8 primitive samples. Before accessing the projected target coordinates for scoring, evaluate one Newton step starting from the original roots and one/two steps starting from F. Each update uses the value and slope in the current affine cell (right derivative at exact internal knots). No target-root selection, clipping, convergence loop or fallback root search is used in those estimators. Out-of-support or degenerate steps are invalid. The fixed-step scalar estimates alpha_hat=((N-F).t)/(t.t) are compared to the oracle. The full local Newton estimates are separate baselines. The projected reference roots are then reconstructed by isolated sign crossings and checked against v22. The finite error split is e=(N_original-F)+(A-N_original); the latter term captures the remainder of the one-step local approximation. It is not a causal attribution. The count of grid knots strictly between estimates and target roots tests the relevance of cell changes. All order tests use pairwise signs with the inherited 1e-8 Q tie screen.

## Outputs
- alignment_geometry.csv: signed angle, alpha, norm split, gain and local/remainder budgets.
- root_correction_components.csv: individual roots, slopes, errors, Newton updates and crossed knots.
- correction_models.csv: baseline, post, full Newton, aligned Newton and oracle scores.
- alpha_prediction.csv: alpha estimate errors and sign agreements.
- center_alignment_summary.csv, correction_summary.csv: descriptive summaries.
- kappa_postselection.csv: unchanged parent bytes.
- run_report.json, output_sha256.txt: counts, identities, limitations and provenance.

The included preflight was run against real authenticated v8/v18/v22 sendbacks. The fixed-step tests have access to full projected profiles, inherited support and original roots; they are not blind predictions of a new population. The Euclidean split is in raw Q coordinates, including for normalized projector variants. A zero remainder on an affine cell is expected algebraically. Correlated windows and stencils are not independent observations. No physical time, physical curvature, solver-admissibility or uncertainty claims are made. Kappa is not used to select or fit any result.
