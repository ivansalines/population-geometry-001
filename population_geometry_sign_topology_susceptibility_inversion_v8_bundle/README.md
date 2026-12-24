# Population Geometry v8 — Sign Topology & Susceptibility Inversion Audit

## Scope
This is a numerical diagnostic of the same sampled parameter-space population, not a time-evolution or physical-stability audit. Authenticate all files in the v3 and v7 output manifests and check the recorded parent link. The v7 selected windows (widths 4–8) are extended to every contiguous common support segment available in the v3 unit-pair fields, including segments not containing the selected collective root. No interpolation across missing Q samples. A singleton in odd-width windows contributes to common activity but is not a mirror pair.

## Method
For mirror primitive terms L,R, P=L+R and D=R-L. Classify their product using independently screened signs of L and R, not by comparing the product with an arbitrary dimensionful threshold. +1 means concordant; -1 discordant; 0 unresolved. At each Q, A=sum(abs(P)) including any singleton, B=sum(abs(D)), G=B-A. The arithmetic screen for G is twice the sum of primitive screens, by the triangle inequality. The v3 arithmetic floor is used for the three-point estimator, and four times that floor for five-point, following v7. This is not a bound on original solver errors. Gamma=B/A is nominal and may be ill-conditioned; G_sign is the resolved dominance classifier.

Record runs of identical classified sign, and brackets between resolved opposite signs for each primitive term and for G. The interpolation between bracket endpoints is descriptive, not a proof of a continuous zero or uniqueness. In particular G is piecewise nonlinear under interpolation of the primitive terms; a bracket-interpolated G event is not asserted to be an exact primitive-interpolant zero. Directions refer to increasing Q, not physical time. Root replays interpolate primitive terms first, then compute activities. Each width comparison uses precisely the same Q samples across all available windows with the same center, stride and estimator. Counts are correlated, not independent samples. Kappa comparisons are postselection only, retaining the constant 1/6 and both autonomous references evaluated at lower, center and upper anchors. No anchor is privileged.

## Run
Python 3.13 recommended; NumPy, pandas and Plotly. From /nfs-mount:

```bash
B=population_geometry_sign_topology_susceptibility_inversion_v8_bundle
unzip -q "$B.zip"
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 \
  bash "$B/scripts/run_on_server.sh" \
  --parent-v3 population_geometry_v3 \
  --parent-v7 population_geometry_v7 \
  --out-dir population_geometry_v8 2>&1 | tee population_geometry_v8.log
```

Parents can be output directories or sendback ZIPs. Output directory must be empty. Source manifest is checked by the launcher. Use `--self-test` for synthetic checks, `--no-plots` to omit HTML, or `--summary-only` to omit large pointwise exports and plots. Full default exports may be sizable. The parent v7 helper is included with its archive anchor selection adapted to exclude embedded preflight copies; historical originals are unchanged.

## Outputs
- `root_replay.csv`, `shell_root_replay.csv`: collective and local replay, screening and nearest G event.
- `aggregate_fields.csv.gz`, `pair_fields.csv.gz`: pointwise signed margin, activities and local sign topology.
- `sign_events.csv`, `topology_runs.csv`, `segment_summary.csv`: signed brackets, classified runs and contiguous-support inventory.
- `matched_width_support.csv`: equal-Q width comparisons.
- `kappa_postselection.csv`: postselection reference comparisons.
- `susceptibility_map.html`, `center12_pair_topology.html`: interactive sampled topology.
- `run_report.json`, `output_sha256.txt`: genealogy, scope, limitations, and integrity.

## Preflight
The included preflight is the actual summary-only replay on the supplied v3 and v7 sendbacks, using Python 3.13.5. All 22 parent output hashes were checked. No new solver trajectories. Full pointwise export and HTML branch should be checked on the server; Python 3.6 compatibility is not tested. Classification: NUMERICAL_DIAGNOSTIC_ONLY.
