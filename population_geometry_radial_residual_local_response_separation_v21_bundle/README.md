# Population Geometry v21 — Radial Residual & Local Response Separation Audit

## Purpose
Distinguish a radial primitive residual from the conversion of primitive values to local root positions. This is a numerical diagnostic of inherited piecewise-affine parameter-space data, not a physical-time or causal experiment. Width 8 only (64 windows, eight stencils per center).

## Run
From the population workspace, with the authenticated parent output directories (or their sendback ZIPs):

```bash
B=population_geometry_radial_residual_local_response_separation_v21_bundle
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 \
 bash "$B/scripts/run_on_server.sh" --parent-v8 population_geometry_v8 \
 --parent-v18 population_geometry_v18 --parent-v20 population_geometry_v20 \
 --out-dir population_geometry_v21 2>&1 | tee population_geometry_v21.log
zip -r "${B%_bundle}_sendback.zip" population_geometry_v21 population_geometry_v21.log "$B"
```
Use an empty output directory. Launcher checks SHA256 of every bundled file. All parent output manifest entries are authenticated; lineage is checked against parent reports. Python dependencies are listed in requirements.txt. `--self-test` runs synthetic tests only.

## Methods
With w=(-5,9,-5,1), D=w^T Q and R_P(Q)=w^T P(Q). Let P_parallel = w R_P/(w^T w), P_perp=P-P_parallel. At a common anchor a, define the truth-conditioned effective secants s_i=P_i(a)/(a-Q_i). For nonzero reference slope b, the exact split is D=direct+response+interaction, where direct=-w^T P_parallel/b, response=-sum_i w_i P_perp_i/s_i, interaction=-sum_i w_i P_parallel_i(1/s_i-1/b). This uses observed roots, is explanatory, and is convention dependent. Five anchors: collective, mean, median, collective minus/plus 2 Q. Three reference slopes: arithmetic, median, harmonic. Absolute contribution shares use sum of absolute contributions as denominator; medians of shares need not sum to one.

For full-profile counterfactuals, remove the Euclidean w-direction at every primitive grid knot, either in raw P units or after rescaling each entire profile by its fixed local secant slope around the collective anchor (half-width 1,2,4,8 Q). Scaling by a nonzero constant leaves original roots unchanged; projecting after scaling changes the intervention metric. Recompute isolated sign crossings on the inherited segment. D(projected) need not vanish even if w^T P_projected=0. The difference D-D(projected) is an exact contrast for this intervention, not unique causal attribution. All roots are used in these projections; they are not holdout predictions. Permutations compared using argsort; holdout directed comparisons use 1e-8 Q tie screen. Nonunique crossings are retained; isolated-crossing detection does not certify absence of tangencies or zero intervals.

Strict target-window holdout: exclude target primitive entirely. Baseline is -sum(w_j P_j)/w_i for j != i. Estimate the missing radial residual using the mean of two neighboring-center residual profiles, aligned in Q by the median of the three retained roots in each window and rescaled by the ratio of mean retained local secant slopes (half-width 2 Q). Add the estimated residual divided by w_i to the baseline. Both models use identical common support and exact merged affine knots, with no extrapolation beyond that support. Neighbor profiles include all four roots/primitive roles at their own centers; roles are not the same physical pair. Segment choice is inherited from collective roots, not independently blind. This is a predeclared diagnostic transfer rule, not a fitted generalizable model. Correlated stencils/windows, no physical uncertainty implied.

## Outputs
- anchor_factorial.csv: signed split and shares for all anchor/reference combinations; anchor_summary.csv: group medians.
- profile_residual_knots.csv: exact sampled knots in/padded around root envelope, including collective anchor when supported; primitive values and residual.
- projection_roots.csv: all projected crossing candidates; projection_budget.csv and projection_summary.csv: counterfactual residual, span and order.
- neighbor_profile_holdout.csv: held-out root predictions, candidates, support and errors; neighbor_holdout_summary.csv: comparison.
- kappa_postselection.csv: unchanged byte copy, never used in selection.
- run_report.json, output_sha256.txt: diagnostics, limitations and output integrity.

Preflight uses real v8/v18/v20 sendbacks. Python environment recorded in report. No new solver calculation. Classification NUMERICAL_DIAGNOSTIC_ONLY.
