# Population Geometry v2 — Metric Covariance, Curvature Alignment & Kappa0 Neutrality Audit

Classification: NUMERICAL_DIAGNOSTIC_ONLY.

## Run
From the directory containing the v1 output directory (or its full sendback ZIP):

```bash
B=population_geometry_metric_covariance_curvature_alignment_kappa_neutrality_v2_bundle
set -o pipefail
PYTHON_BIN=python3.6 OPENBLAS_NUM_THREADS=1 bash "$B/scripts/run_on_server.sh" \
  --parent population_geometry_v1 --out-dir population_geometry_v2 \
  2>&1 | tee population_geometry_v2.log
```

`--parent` also accepts `population_geometry_v1_full_sendback.zip`. The script authenticates the parent points and components using the v1 report. No original solver or raw CSV files are changed. A fresh output directory is recommended. `--self-test` runs only synthetic checks. Designed for Python 3.6+; the included local preflight actually used Python 3.13, not the remote 3.6 environment. Plotly is optional.

## Scope and interpretation
- The largest same-class connected Converged component is selected by size alone; the full population remains accounted for by classification. Isolated appendix points cannot supply contiguous local stencils. This audit does not infer a resolved energy surface from Stiffness records.
- Centered differences at integer strides 1, 2, 4, 8 require a complete square of same-component samples. Winding is discrete. A coarser stencil is a sensitivity check, not a refinement/convergence certificate. The stride-1 derivatives are replayed against v1.
- Under positive diagonal coordinate scaling, the Hessian is transformed by positive scalar multiplication and congruence, so its inertia is preserved algebraically. The negative determinant is checked on actual stencils. This is not invariance under arbitrary coordinate changes, nor a physical metric construction.
- Compare raw, v1 minmax and 26 predeclared factor perturbations (0.5, 1, 2 along each axis). Retain signed Gaussian curvature, mean-curvature crossings and absolute Gaussian-curvature maxima; edge maxima are flagged. Linear interpolation is a marker locator, not a root certificate. All metrics are diagnostic, not preferred physical observers.
- Longitudinal curvature alignment is measured by relative range across fixed common Q support, with predeclared winding subsets and alternating-winding discovery/holdout. Also compare affine versus constant inter-rib energy differences on alternating 20-point Q blocks. Neither holdout is a statistically independent experiment.
- Only after geometric extraction compare the historical kappa0 constructions: constant 1/6 and autonomous factors 11/12 and (4pi-1)/(4pi), each times 10W/Q. The constant has no spatial locus of its own. Per-marker percentile uses all admissible Q points on that same metric/stride/winding as a descriptive control. No p-values, parameter fitting, or multiple-testing claims. Neither proximity nor non-proximity validates or invalidates any prior dynamical kappa0 result.
- No new dynamic solver execution, model perturbation or physical inference about existence/stability is performed. The v1 summary source and dynamics genealogy are external parent inputs, not silently reconstructed.

## Outputs
`structure.csv`, `parent_replay.csv`, `metric_sweep.csv`, `geometry_markers.csv`, `kappa_comparison.csv`, `alignment_profiles.csv`, `alignment_holdout.csv`, `separability_holdout.csv`, `stride_sensitivity.csv`, `stencil_fields.csv.gz`, `population_energy_by_type.csv`, `alignment.html` (optional), `run_report.json`, `output_sha256.txt`.

Local preflight in `preflight/` used the authenticated real v1 sendback at stride 1 only plus a synthetic analytic quadratic test. Full multi-stride replay is intended for the user's VM. The input archive is not duplicated here. Preserve the parent and this source together with the resulting output and hashes.
