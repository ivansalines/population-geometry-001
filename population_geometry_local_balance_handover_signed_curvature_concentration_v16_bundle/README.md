# Population Geometry v16 — Local Balance Handover & Signed Curvature Concentration Audit

Classification: NUMERICAL_DIAGNOSTIC_ONLY. No new solver integrations.

## Purpose
Test whether maxima of the closed overlap lobes from v15 coincide with isolated sign-changing local balances P_i=L_i+R_i=0, distinguish negative and positive slope-jump activity, and check the local cusp condition from independently reconstructed primitives. Parent v8 pair fields, v13 active subcells and endpoint events, and v15 lobe identities are authenticated against their output manifests and genealogy. The supplied preflight is a complete lightweight replay of the archived real population, not a physical certificate.

For coherently ordered folded magnitudes, opposite signs within each pair, and common left/right orientation, the overlap is max(0,(abs(abs(D_j)-abs(D_i))-abs(P_i)-abs(P_j))/2), where D=R-L. Eligibility is checked on the affine subcells; no use of this restricted identity outside the tested domain. On eligible adjacent cells, the slope jump is decomposed into gap, P_i and P_j terms. For isolated non-sample-knot crossings of exactly one P within eligible cells the predicted negative jump is -abs(P'), and a strict local maximum requires abs(background)<abs(P')/2. The background and cusp amplitude come from observed primitive slopes, not a holdout prediction. Marginal classification uses 1e-8 times the maximum absolute lobe slope, and raw binary results are retained. The screen is numerical, not a physical uncertainty bound.

Isolated sign-changing P zeros are computed using nominal piecewise affine interpolation on the full contiguous v8 segment, then restricted to each lobe interior (1e-8 Q matching tolerance). Zero intervals and tangencies are not counted. A peak match means at least one maximum-height knot (relative height tolerance 1e-10) matches an isolated zero. Plateau knots can therefore match without implying a unique maximum. Positive and negative internal slope-jump measures exclude the opening and closing edges. All v15 closed lobes are retained; root-containing lobes are reported separately. Root-window spans use distinct observed roots within the selected lobes, not all roots over the segment. Stencils and overlapping windows are correlated. No extrapolation, no physical density, no temporal interpretation, no kappa selection; kappa postselection is copied byte-for-byte.

## Run
From the directory containing the existing parent outputs:

```bash
B=population_geometry_local_balance_handover_signed_curvature_concentration_v16_bundle
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 \
 bash "$B/scripts/run_on_server.sh" \
 --parent-v8 population_geometry_v8 --parent-v13 population_geometry_v13 \
 --parent-v15 population_geometry_v15 --out-dir population_geometry_v16 \
 2>&1 | tee population_geometry_v16.log
```

Parents may also be their original sendback ZIPs. Output directory must be empty. `--self-test` runs only synthetic checks. `scripts/primitive_reference_v15.py` and `scripts/parent_reference.py` are the actual imported reference implementations retained for executable genealogy. `SOURCE_SHA256.txt` authenticates scripts, documentation, requirements and local preflight. Each run writes an output manifest.

## Output
- `lobe_balance_geometry.csv`: v15 fields plus roots, peak matches/ties, eligibility fractions, signed jump centroids, attribution fractions and split activity.
- `signed_curvature_events.csv.gz`: every internal subcell boundary of the selected closed lobes, with signed jump, balance/selector/channel flags, local/global peak flags, eligible split terms, and v13 attribution terms. Missing split terms mean ineligible or numerically unstable slope reconstruction.
- `isolated_balance_cusps.csv`: single-root off-sample-knot eligible cusp diagnostic, raw and screened classifications, margin and slopes.
- `root_balance_concentration.csv`: root-containing groups, expected pair coverage, span of observed local balance positions, area medians, peaks and negative jump centroids.
- `matched_balance_persistence.csv`: inherited 125 matched lobe families, eight-stencil ranges and match counts.
- `center_balance_summary.csv`: all and root-containing population center summaries.
- `kappa_postselection.csv`, `run_report.json`, `output_sha256.txt`.

## Sendback
```bash
zip -r "${B%_bundle}_sendback.zip" population_geometry_v16 population_geometry_v16.log "$B"
```

A complete local replay used Python 3.13.5, NumPy 2.3.5, pandas 2.2.3. Exact bytes can differ across environments. Compare numeric outputs with the recorded tolerances; authenticate each run's own manifest.
