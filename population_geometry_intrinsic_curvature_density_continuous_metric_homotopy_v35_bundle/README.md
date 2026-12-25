# Population Geometry v35 — Intrinsic Curvature Density & Continuous Metric Homotopy Audit

## Research question and genealogy

The v29–v32 audits distinguished local affine equilibrium roots from transport of the energy-graph frame, then from normal-connection holonomy and boundary flux. The v32 exact intersection of root and original boundary-gradient constraints has dimension 116 in 272 raw energy coordinates. The v33–v34 audits distinguished directional maxima, level curves and covariant height-ridge candidates. In v34, the longest covariant ridge of absolute cell holonomy and that of the Gaussian curvature proxy at inherited energy divisor 0.5 had opposing endpoint inclinations in W,Q, while both increased in energy height. Their ridge catalogues changed dramatically as the energy divisor changed. This motivates an attribution experiment: is the difference partly a consequence of integrating curvature over a variable graph area rather than observing curvature per intrinsic area?

The observation motivating the direction measurements was: “Le curvature attraversano n e Q dal piccolo al grande e dal basso lievemente verso l’alto.” The experiment does not assume a universal rising ridge. W (winding n) is discrete, Q is a population parameter, not time; these are sampled graph features, not trajectories of the physical solver.

## Geometry and conventions

Use the authenticated v1 `points_all.csv.gz`, filtered exactly as v34: `Converged`, component 4, branch 0, status `eligible`. Preserve the v29 chart normalization divisors (sw,sq,se). Coordinates x=W/sw, y=Q/sq and z=E/se define the central graph. With height multiplier alpha, the new graph is X_alpha=(x,y,alpha*z) and its induced metric is g_alpha=I+alpha^2 grad(z) grad(z)^T. The old energy divisor factor is **1/alpha**, not alpha. The sampled homotopy is alpha=0.5,0.625,...,2 (13 points), with 0.5,1,2 always included. `--alpha-step` changes sampling, not the physical model. No claim is made about unsampled transitions.

Reuse v33 complete-neighbor normal stencils h=1,2 and v34 complete derivative boxes with radius r=1,2. Never bridge missing cells. The four corners of each unit chart cell provide oriented spherical normal area Omega, inherited from v31. The Gaussian curvature proxy uses centered first and second derivatives from corner slopes; its continuum analogue is K_alpha=alpha^2 det(D²z)/(1+alpha²|grad z|²)^2. The discrete connection and curvature proxy share source geometry and are not independent physical observations.

Let J= sqrt(1+|grad(alpha*z)|²), using the average of four corner gradients. Midpoint graph area A=J/(sw*sq). An alternate area A_tri is the mean of the sums of 3D triangle areas along each of the two diagonals. Both are approximations, not exact smooth-surface areas. Compute D=abs(Omega)/A and D_tri=abs(Omega)/A_tri; compare D to abs(K_proxy), and A to A_tri, without assuming equality. The orientation of signed Omega remains archived; absolute fields remove the sign for ridge selection. Relative D–K errors use strictly positive D and |K| with |K| denominator. The test records the maximum as well as median, with no arbitrary clipping of small positive values.

## Two separate homotopies

1. Height/metric homotopy: sample alpha, rebuilding graph, normals, area, curvature and metric at each value. Extract four primary scalar ridge fields (absolute Omega, D, absolute K proxy, J) at all four h,r combinations. Compare neighboring alpha samples on common complete-square support. There are 13 x 4 x 4 = 208 primary nominal extractions by default. At anchor alpha=0.5,1,2 compare h and r separately, and compare D against D_tri.
2. Fixed-graph area-weight homotopy: at each anchor alpha and h,r, set F_t=D*J^t for t=0,0.125,...,1. The metric and graph stay fixed. t=0 is D; t=1 is abs(Omega)/chart_area, so its ridge geometry should agree with absolute Omega up to floating-point and extraction tolerances. This is an algebraic endpoint control, not new physics. Intermediate t measures the effect of weighting by local area. There are 108 additional nominal weight extractions plus 12 alternate-quadrature extractions. A change of catalogue here cannot be caused by changing the metric.

For positive complete derivative stencils, verify the discrete product identity grad log|Omega|=grad log D + grad log A. Archive componentwise maximum residual and RMS chart-gradient magnitudes. This is a linear finite-difference identity in log fields, not independent evidence; RMS components are chart-dependent and do not by themselves establish dominance or directional causality.

## Ridge extraction and correspondence

Reuse v34 covariant Hessian with graph metric g and Christoffel correction. Solve H_cov v=lambda g v, with metric-unit eigenvectors. Select negative smallest eigenvalue with strength threshold 1e-6 times the 95th percentile spectral magnitude, relative eigengap threshold 1e-3. Find sign crossings of df(v_min) on squares with coherent eigenline orientations. Conservative rejection of ambiguous squares and missing derivative boxes is retained. The piecewise-linear segments form tracks via shared grid edges. Track direction is chosen by increasing endpoint Q (then W); local steps can reverse. Height increments and median chart inclinations are geometric descriptors, not monotonicity certificates. Track IDs are local, not global feature identities. Compare mutual nearest segment midpoints within 1.5 raw grid units, only on the common valid square support; do not cross holes. Adjacent matches are proxies, not certified continuation, topology or bifurcations. Counts are segments, not distinct physical crests; repeated comparisons are not independent samples.

## Exact constraints and finite replay

Authenticate every output manifest from v28 through v34, verify its inherited parent manifest links and v1 source SHA256. Reconstruct the rational root operator and original h=1 boundary-gradient constraints (rank 156, nullity 116) using the v28 factors and v32 archived operator geometry. Reuse the six exact v33 witness directions, checking each against the rational joint constraints. At amplitudes 1e-8 and 1e-6 in both signs, replay the 16 inherited affine cases in rational arithmetic and record exact equality of all nine roots and beta changes. On each anchor alpha and each h, compare normal-boundary changes; the original h=1 bound must remain below 1e-14. Wider h=2 has a different boundary and is NOT automatically locked. Ridge replay uses primary fields at the paired resolutions h1/r1 and h2/r2 at anchors, not every intermediate homotopy sample. Expected full root replay count: 6*2*2*16=384. These are structured energy perturbations, not certified solver-admissible changes.

## Run protocol

Python 3.13 recommended (NumPy and pandas requirements in requirements.txt; inherited scripts included). Use an empty output directory. Parents may be output directories or their sendback ZIPs, as long as each anchor is unique and the manifests match. v1 may be its full sendback ZIP. From the server working directory:

```bash
B=population_geometry_intrinsic_curvature_density_continuous_metric_homotopy_v35_bundle
unzip -q "$B.zip"
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 \
bash "$B/scripts/run_on_server.sh" \
  --parent-v1 population_geometry_v1 \
  --parent-v28 population_geometry_v28 \
  --parent-v29 population_geometry_v29 \
  --parent-v30 population_geometry_v30 \
  --parent-v31 population_geometry_v31 \
  --parent-v32 population_geometry_v32 \
  --parent-v33 population_geometry_v33 \
  --parent-v34 population_geometry_v34 \
  --out-dir population_geometry_v35 2>&1 | tee population_geometry_v35.log
zip -qr "${B%_bundle}_sendback.zip" population_geometry_v35 population_geometry_v35.log "$B"
```

`--self-test` runs only synthetic geometry tests (v34 tensor and ridge checks, planar area and area weighting endpoints). `--smoke` uses alpha=0.875,1,1.125, h1/r1, one exact witness at 1e-6 both signs. The bundled preflight is explicitly smoke, not full. `--baseline-only` omits all finite witness replays. Default execution writes the full sampled nominal audit and selected finite replays.

## Output interpretation and provenance

`run_report.json` records provenance, scope, sample parameters, exact replay counts and limitations. `scientific_summary.json` indexes numerical results by configuration, including density errors, gradient identity, ridge extraction counts, longest tracks and all persistence comparisons. `SCIENTIFIC_REPORT.md` provides a human-readable summary including the fixed-metric weighting sequence. `csv_dictionary.json` documents each column; raw CSVs cannot be reconstructed from their summaries. `output_sha256.txt` verifies generated outputs, `SOURCE_SHA256.txt` verifies bundled source and preflight. Preflight results remain separate from server results.

| CSV | Scientific use |
|---|---|
| density_cells.csv | Actual signed holonomy, both areas and density estimates, |K|, area factor, cell keys at each sampled alpha. |
| density_summary.csv | Nominal D–K and area-quadrature error summaries; first look at normalization accuracy. |
| log_gradient_attribution.csv | Log-product residual, separate RMS chart gradients. |
| ridge_summary.csv | Extraction counts at each alpha/h/r/field/stage/t/witness/amplitude/sign. |
| nominal_segments.csv | Actual interpolated segment endpoints, lengths, eigenvalues, alignment, local track IDs; includes area-weight and quadrature controls. |
| nominal_tracks.csv | Ordered endpoint and orientation descriptors, lengths, connectivity. |
| persistence_summary.csv | Common support, both counts, matched/unmatched counts, and maximum chart displacement for each paired comparison. |
| matched_segments.csv | Correspondence midpoint coordinates and signed raw W,Q displacement; joins via comparison configuration tags. |
| root_replay.csv | Rational affine root replay validity, exact equality and beta difference. |
| boundary_replay.csv | Boundary normal change by alpha,h,witness,amplitude,sign. |
| exact_witnesses.csv | Exact rational energy coordinates for each inherited perturbation direction. |

## Interpretation and open calls

Classification: `NUMERICAL_DIAGNOSTIC_ONLY`. Metric scaling changes the graph and is not a coordinate reparametrization. The cell-average density is a proxy for intrinsic curvature, not a continuum convergence certificate. The discrete Hessian still depends on stencil, eigenline alignment, thresholds and matching. No full topology certificate, nonlinear reparametrization convergence test, adaptive continuation of births, relocated equilibrium, or solver-admissibility certificate. A vanishing ridge count need not mean zero curvature. Strong D–K agreement and ridge persistence at fixed metric can support attribution to area weighting; they do not prove a unique physical cause. Future recalls: refine alpha/t near abrupt catalogue changes; compare invariant length and orientation on common support; separate true feature events from support/threshold loss; establish physical admissibility independently.
