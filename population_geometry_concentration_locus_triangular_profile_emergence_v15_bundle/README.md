# Population Geometry v15 — Concentration Locus & Triangular Profile Emergence Audit

Classification: `NUMERICAL_DIAGNOSTIC_ONLY`.

## Purpose
Reconstruct each complete v14 overlap lobe from the v8 primitive paired fields, independently of the v13 active endpoint labels, and compare the concentration locus to the already computed collective roots. Separate nearly triangular profiles from the geometric fact that intersections of affine threshold intervals are piecewise affine.

## Inputs and execution
Python 3.13 recommended; NumPy and pandas in requirements.txt. Supply each parent output directory or its complete sendback ZIP. All output-manifest entries are hashed and the v13→v8 and v14→v13 manifest links are checked. The output directory must be empty. From `/nfs-mount`:

```bash
B=population_geometry_concentration_locus_triangular_profile_emergence_v15_bundle
unzip -q "$B.zip"
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash "$B/scripts/run_on_server.sh" \
 --parent-v8 population_geometry_v8 --parent-v13 population_geometry_v13 \
 --parent-v14 population_geometry_v14 --out-dir population_geometry_v15 \
 2>&1 | tee population_geometry_v15.log
zip -r "${B%_bundle}_sendback.zip" population_geometry_v15 population_geometry_v15.log "$B"
```

## Methods
- Use the exact v14 complete uncensored lobe IDs and parent endpoints. Within the lobe, reconstruct the four primitives from v8 by affine interpolation. Subdivide every cell at all zeros and signed pair equalities. Sum four folded interval intersection lengths at each knot. Replay against v13 endpoints, midpoints, and the union of knots; replay v14 area, median, centroid, interquartile width. Endpoint rounding to zero is permitted only after a relative residual check.
- Normalize position x=(Q-A)/(B-A) and normalize overlap by its integral. The symmetric tent T=4 min(x,1-x) has unit integral. Distance is one half of the integrated absolute difference, evaluated exactly for piecewise affine functions by splitting sign changes. A tent with the observed peak location is a descriptive shape comparison, not a prediction.
- Construct a second overlap using only the two boundary values of each of the four primitives. This endpoint-secant surrogate uses observed boundaries and is **not** an independent prediction. Recompute all switches and overlaps; do not fit to overlap samples. Record its area relative to the original and the shape distance whenever the surrogate area is positive. A zero surrogate has undefined normalized shape; retain the failure. A small nonzero area can also represent a poor reconstruction; always inspect the area ratio alongside shape distance. For a single active folded channel, the intersection length before clipping is the minimum of affine upper endpoints minus the maximum of affine lower endpoints; it is concave on a fixed affine/sign regime, but a symmetric tent requires additional conditions. Multiple channels, switches, and non-affine primitives need not generate a triangle.
- Compute total absolute slope jump activity on v13 active subcells in normalized Q, fraction in the central 10% and 20% of the lobe, positive jump fraction, and centroid of negative jumps. These are nominal shape descriptors, not physical impulses. Exact integration and slope jump metrics use full knots, not display samples.
- Match roots using complete segment keys. Report all complete lobes on each root segment separately from the subset strictly containing Q*. Count expected elementary exchanges, observed containing lobes and complete coverage; do not fill missing or censored lobes. Compare Q50 dispersion separately by width, avoiding trivial single-pair spans. Root hull membership is descriptive, not a prediction or independent validation. Center medians include correlated windows/stencils. The descriptive linear fit on centers 10–15 follows the range explored in v14, not a blind fit or physical law. Match persistence using the v14 eight-stencil family IDs. Copy kappa references unchanged, after selection.

## Outputs
`lobe_triangle_geometry.csv`: all reconstructed lobes, root association and signed Q offsets, exact distances, secant area ratios and diagnostics, slope-jump concentration. `root_concentration_locus.csv`: all 400 roots including those with incomplete coverage. `center_summary.csv`: center summaries with all-lobe and root-containing results kept separate. `matched_lobe_persistence.csv`: eight-stencil comparisons. `locus_fit.csv`: descriptive fit and residuals. `normalized_profiles.csv.gz` and `concentration_triangle_geometry.html`: 101-point presentation profiles, observed/secant/reference, not the integration grid. `kappa_postselection.csv`: unchanged reference. `run_report.json`, `output_sha256.txt`: provenance and integrity.

## Limits
No new solver data, physical dynamics, density, error bound or continuous physical root certificate. All reconstruction is conditional on nominal primitive interpolation and inherited selection. Shared data and overlapping stencils are correlated. The endpoint-secant test cannot establish causation or independent forecasting. No privileged kappa. Preflight ran on the actual three parent sendbacks; all outputs and log are retained. The HTML was generated, not manually browser-tested.
