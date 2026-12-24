# Population Geometry v4 — Collective Cancellation & Signed Contribution Balance Audit

## Scope
Numerical parameter-space diagnostic on the largest Converged component previously selected in v2/v3. No new solver run, physical metric, continuous winding, or dynamic perturbation is inferred. The v3 source is not modified. Kappa references are post-selection comparisons only.

## Run
Python 3.13 recommended; NumPy, pandas, Plotly. From the directory containing population_geometry_v3 and this bundle:

```bash
B=population_geometry_collective_cancellation_signed_contribution_balance_v4_bundle
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash "$B/scripts/run_on_server.sh" --parent-v3 population_geometry_v3 --out-dir population_geometry_v4 2>&1 | tee population_geometry_v4.log
```

The parent may instead be the original v3 sendback ZIP. All entries in the parent output manifest are checked before computation. A manifest is an integrity check, not an external signature. Output directory must be empty. Use `--no-plots` to omit HTML or `--self-test` to run analytic/synthetic tests only. No raw CSV population or v1/v2 input is required. Do not mix output directories from different runs.

## Definitions and support
For each v3 span a=2,4, each Q stride h, and each three/five-point estimator, retrieve the a unit-winding contributions at exactly the same Q and h. Never interpolate missing field values. Compare their average with the parent span field. Preserve only complete support and record counts. The five-point estimator uses the v3 inherited 4x arithmetic screening scale. It is not a physical error bound.

For contributions x_j, P=sum(max(x_j,0)), N=sum(max(-x_j,0)), A=P+N, S=P-N, B=S/A (undefined when A=0). Classify resolved opposite signs only if at least one x_j exceeds its positive arithmetic screen and another falls below its negative screen. Distinguish quiet zeros and unresolved/one-sign cases. At the parent root use the same local bracket interpolation on each contribution; the small interpolated sum is by construction, not independent evidence. Sign-resolved individual activity is the diagnostic. Effective contributor count A^2/sum(x_j^2) and maximum absolute share describe concentration.

## Robustness envelope
For independent relative weights 1+epsilon_j, |epsilon_j|<=delta<1, the exact worst-case envelope for the stored contributions is S +/- delta*A. Add (1+delta)*sum(screen_j) as a conservative arithmetic screening allowance. Find the closest negative and positive sample outside the original parent bracket that preserve signs under that envelope, within the same contiguous support block. The bracket is a discrete sign test under the specified weight model; it does not certify continuous existence, root uniqueness, solver accuracy or dynamical admissibility. Report support-limited cases rather than extrapolate. The local shift sensitivity A/|S'| and removal shifts x_j/S' are first-order descriptions only; finite removal not validated.

## Common support modulation
For unit pairs W3–W4 through W16–W17, intersect Q supports at each h. Compare relative range of M=(transport_left+transport_right)/2 against that on each full support. This controls for shrinking domain, not for changes in the solver or physical metric.

## Kappa neutrality
Keep constant 1/6 and both autonomous rules 10*(11/12)*n/Q and 10*((4*pi-1)/(4*pi))*n/Q. Evaluate only after roots are read, at lower, midpoint and upper labels, without privileging a label or fitting a coefficient. Midpoint is a descriptive coordinate, not physical fractional winding. No conclusion about dynamical kappa follows from geometric proximity.

## Outputs
- `root_balance.csv`: interpolated signed activity, screen, concentration and slope at each parent root.
- `root_contributions.csv`: unit terms and local removal sensitivities.
- `weight_robustness.csv`: discrete brackets for delta=0,0.001,0.01,0.05,0.1,0.2,0.5.
- `composition_support.csv`: exact support counts and replay discrepancies.
- `balance_profiles.csv.gz`: all complete-support balance fields.
- `common_support_modulation.csv`: common/full relative M excursion.
- `kappa_postselection.csv`: neutral references.
- `signed_balance.html`, `root_activity.html`: interactive plots.
- `run_report.json`, `output_sha256.txt`: genealogy, limitations, integrity.

## Preflight
Executed on the supplied v3 sendback on Python 3.13.5, NumPy 2.3.5, pandas 2.2.3. Selected actual outputs retained in preflight (not simulated). The 207 root instances include 104 three-point and 103 five-point cases (repeated scales, not independent observations). Parent v3 data are intentionally external; use the existing server directory or the original sendback. Python 3.6 compatibility has not been tested. Classification: NUMERICAL_DIAGNOSTIC_ONLY.
