# Population Geometry v7 — Shell Coherence & Differential Susceptibility Audit

Classification: NUMERICAL_DIAGNOSTIC_ONLY.

## Purpose
Distinguish changes of shell activity that preserve relative weights from changes that disturb the internal balance of mirror pairs. No new solver trajectories, physical metric, dynamic admissibility or solver-error bound is inferred. All kappa constructions remain post-selection comparisons.

For each mirror pair of adjacent-winding contributions L,R, define P=L+R and D=R-L. With L'=(1+u-v)L and R'=(1+u+v)R, the change in the sum is exactly u P+v D. A central singleton has P=J and D=0. Independent shell weights are used, not one shared weight for every shell. For a common/differential box |u_r|<=U, |v_r|<=V, the exact nominal uncertainty envelope is U sum|P_r| + V sum|D_r|; restrict U+V<=1 for nonnegative weights. Strictly positive weights require U+V<1. Independent individual weights bounded by delta correspond to |u_r|+|v_r|<=delta per pair; max(|P|,|D|)=|L|+|R|. This identity is an arithmetic check, not an independent physical result.

The inherited arithmetic screen is inflated conservatively by 1+U+V. For a fixed U and sampled radius around the parent root, the frontier is the supremum V (capped by 1-U) for which negative and positive sample margins can both persist. Each side maximizes its own admissible margin over the available samples; no root uniqueness or continuous zero is certified. NO_STRICT_BRACKET means no strict sampled bracket under the requested common budget, not physical instability. The local susceptibility coefficients are sum absolute channel activity divided by the absolute slope of the total on the interpolation segment containing the root. They are first-order worst-case shift estimates, not measured finite dynamical responses. Odd windows include a central singleton only in the common channel. All 400 supported nested transitions from v6 are used.

## Run
From the directory containing the parent output directories (or sendback ZIPs):

```bash
B=population_geometry_shell_coherence_differential_susceptibility_v7_bundle
unzip -q "$B.zip"
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 \
  bash "$B/scripts/run_on_server.sh" \
  --parent-v3 population_geometry_v3 \
  --parent-v6 population_geometry_v6 \
  --out-dir population_geometry_v7 2>&1 | tee population_geometry_v7.log
zip -r "${B%_bundle}_sendback.zip" population_geometry_v7 population_geometry_v7.log "$B"
```

Both parents can be directories or ZIP sendbacks. The parent output manifests and their shared v3 ancestry are checked. Output directory must be empty. Optional `--no-plots` skips HTML; `--self-test` runs synthetic tests only. Tested locally with Python 3.13.5, numpy 2.3.5, pandas 2.2.3. Python 3.6 compatibility not verified.

## Outputs
- `root_channels.csv`: activities and local susceptibility at each replayed outer root.
- `shell_channels.csv`: signed P,D for each shell (including singleton), arithmetic resolution and susceptibility.
- `coherence_frontier.csv`: sampled two-budget tolerances for radii 0.1, 0.5, 1, 2, 5, 10 and nine common budgets.
- `channel_tolerances.csv`: single-channel and independent-unit sampled tolerance suprema.
- `v6_radius_replay.csv`: all 9600 parent radius tolerances, including matched unavailable samples.
- `tolerance_summary.csv`: counts and summary statistics by radius and scenario.
- `kappa_postselection.csv`: both historical autonomous constructions at all three anchors, constant 1/6 reference and implied anchor.
- `root_channel_activity.html`, `center12_coherence_frontier.html`: interactive diagnostics.
- `run_report.json`, `output_sha256.txt`: provenance and integrity manifest.

The preflight directory contains the complete local replay outputs and log, not a new simulation. Parent inputs are not duplicated; retain v3 and v6 sendbacks for reproducibility. The initial local attempt found an ambiguous v6 anchor (also in the preflight directory of the parent ZIP); the final script uses the unique nested_profiles.csv.gz anchor instead. Both parent authentication and output generation were successfully rerun.
