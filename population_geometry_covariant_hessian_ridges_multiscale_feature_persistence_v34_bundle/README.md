# Population Geometry v34 — Covariant Hessian Ridges & Multiscale Feature Persistence Audit

## Scientific motivation and genealogy
The v29–v32 audits distinguished exact preservation of inherited affine roots from geometric response on the sampled energy graph. v32 left a 116-dimensional exact root-and-original-boundary-gradient kernel. v33 tracked directional transverse maxima and fixed-level contours, but did not establish coordinate-invariant ridges. Its six exact rational witnesses are reused here without moving the equilibrium or inventing a new perturbation family.

Original research observation (Ivan Salines): “le curvature attraversano n e Q dal piccolo al grande e dal basso lievemente verso l’alto”. Ascending chart position, energy height and ridge orientation are distinct measures. This audit asks which features persist when their transverse direction is determined by the local covariant Hessian rather than a fixed chart axis.

## Data and method
Authenticate every output manifest from v28 through v33 and verify their ancestry and the v1 source SHA256. Select Converged, geom_component=4, geom_branch=0, geom_status=eligible (15,117 points). Preserve exact decimal energies as rational numbers for root constraints. Reuse v33's geometry/evaluate functions and v29 scales. Chart coordinates are x=W/sw, y=Q/sq; z=E/(se*scale). W is an integer winding index, Q a parameter, not time. The scalar fields are absolute elementary normal-connection holonomy (rad) and absolute approximate Gaussian curvature (inverse squared normalized graph length). The former is a cell-integrated observable, not an intrinsic scalar density; the latter approximates a scalar. Treat their comparison as a diagnostic only.

At cell centers compute central first and second differences of scalar and graph height with radii 1 and 2, requiring every cell in the derivative box and one component. The graph metric is G=I+grad(z) grad(z)^T; the graph Christoffel correction is Gamma^k_ij=(G^-1 grad(z))_k z_ij. The covariant Hessian is H_f - (df^T G^-1 dz) H_z. Whiten by Cholesky G=L L^T, solve the symmetric eigenproblem L^-1 H_cov L^-T, and back-transform eigenvectors. The primary ridge condition is df(v_min)=0 and lambda_min<0. Require negative eigenvalue magnitude > strength_threshold times the 95th percentile of max absolute eigenvalues in that configuration; eigengap > gap_threshold times local spectral magnitude (with a tiny reference floor). Primary thresholds: 1e-3 gap and 1e-6 strength; controls: (1e-2,1e-5), (1e-4,1e-7). Reference recomputed for each configuration, so threshold-induced births are possible.

Extract linear crossings on squares of four valid derivative centers. Require negative/eigengap criteria at all four corners, orient the eigenline locally using embedded tangent dot products, reject poorly aligned lines, zero corners and four-crossing ambiguity. Connect segments by shared crossing edges; retain isolated segments and closed components. This conservative extraction can miss ridges, particularly near degeneracy or masked boundaries. Segment orientation is not a dynamical velocity. A track is oriented by increasing Q of its ends (W as tie breaker); local steps can reverse Q. Median orientation is a simple median of signed atan2 angles, not a circular-statistics certificate. Transverse_alignment reports absolute dot of segment tangent with strong eigenline (small is more perpendicular); not a hard acceptance threshold. The flat chart Hessian is a control; it intentionally omits graph metric and connection.

## Persistence protocol
24 nominal graph configurations = 3 energy scales × 2 normal stencils × 2 Hessian radii × 2 fields. Compare each to flat and both threshold controls. Compare resolutions and energy scales on common eligible square support. Matching is conservative mutual nearest segment midpoint in raw W,Q grid units, distance <=1.5, with a complete swept rectangle of common squares; ties rejected. The result is a segment-level correspondence proxy, not a one-to-one global track identity or proof of a birth/death. Report signed coordinate shift and normalized chart distance, not a geodesic distance. Track lengths are sums of embedded chord lengths. No smoothing across holes. No claim of nonlinear coordinate-invariant numerical convergence.

Full replay: six v33 exact directions, +/- 1e-8 and +/- 1e-6; all 16 inherited cases, nine roots each. Recheck exact L and original boundary-gradient constraints before replay. Compare perturbed covariant features to nominal for all 24 configurations, retaining unmatched counts. Check normal changes separately at each resolution; only h=1 boundary is exactly locked. No solver-admissibility or time interpretation.

## Execution
Use Python >=3.9, NumPy >=1.24, pandas >=2.0; Python 3.13 recommended on the research server. No SciPy dependency. From the parent output directory:

```bash
B=population_geometry_covariant_hessian_ridges_multiscale_feature_persistence_v34_bundle
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash "$B/scripts/run_on_server.sh" \
 --parent-v1 population_geometry_v1 --parent-v28 population_geometry_v28 \
 --parent-v29 population_geometry_v29 --parent-v30 population_geometry_v30 \
 --parent-v31 population_geometry_v31 --parent-v32 population_geometry_v32 \
 --parent-v33 population_geometry_v33 --out-dir population_geometry_v34
```
Parents can also be their original sendback ZIPs. Output must be empty. `--self-test` uses synthetic data only; `--smoke` uses central scale, two normal stencils, radius 1, holonomy and strong witness at +/-1e-6; `--baseline-only` omits finite replay. Full run may be substantially heavier than smoke. The inherited scripts are included as executable genealogy. SOURCE_SHA256.txt authenticates package files; output_sha256.txt authenticates generated artifacts. Local preflight is distinguished from server outputs.

## Reading the outputs
- ridge_summary.csv: stage/configuration-specific extraction counts, conditioning threshold reference and rejections.
- nominal_segments.csv and nominal_tracks.csv: actual ridge geometry and topology, with per-track orientation and elevation; read together by configuration and track ID.
- persistence_summary.csv and matched_segments.csv: paired configuration/replay comparisons on common support; counts before/after matching and signed displacement. Detailed rows retained for resolution/scale and finite replay, not flat/threshold controls.
- root_replay.csv and boundary_replay.csv: inherited root checks and normal locking controls; exact_witnesses.csv preserves the rational directions.
- scientific_summary.json and SCIENTIFIC_REPORT.md: actual run-specific summary, not a substitute for raw rows; csv_dictionary.json specifies field meanings. run_report.json records provenance, scope and limitations. A missing CSV means no rows were generated in that run; blank entries mean not applicable/unresolved.

Classification: NUMERICAL_DIAGNOSTIC_ONLY. Open questions: continuum and nonlinear reparametrization convergence, ridge topology stability, common boundary constraints for both stencils, local scale selection, dynamically admissible perturbations and relocated equilibrium. A disappearing segment under one control is not proof of physical disappearance.
