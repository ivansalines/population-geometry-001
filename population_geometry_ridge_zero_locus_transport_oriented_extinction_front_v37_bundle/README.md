# Population Geometry v37 — Ridge Zero-Locus Transport & Oriented Extinction Front Audit

## Research motivation and genealogy

V29–v32 separated local affine root preservation from graph-frame roll, normal-connection holonomy, and boundary flux. V33–v35 distinguished directional maxima, covariant ridge candidates, curvature density, and integrated cell holonomy. V36 showed that most local losses of a ridge square in the fixed-graph area-weight homotopy are classified as loss of a directional-derivative zero crossing, rather than loss of concavity. V37 follows the sampled zero contour itself and measures the orientation and conditioning of its displacement. The word “extinction” in the title is an open discrimination problem, not an asserted finding.

Ivan's original research prompt (preserved verbatim):

> Zona di cedimento e cicatrice nel calibro. Attraversamento, apertura residua e zona di cedimento. Quando attraversi, il varco non si chiude di colpo ma resta aperto per un tratto tendendo a richiudersi, creando una zona di cedimento privilegiata. Anche quando arriva a chiudersi resta una cicatrice, e se viene spinta bene successivamente tende a farsi attraversare. Da cercare e misurare dentro un calibro.

English working interpretation: after passage, an opening might persist over a finite interval, gradually close, and leave an enhanced susceptibility to a later passage. Distinguish geometric proximity to a zero crossing from a history-dependent scar. This audit introduces a **reversible geometric precursor** (clearance and local backward corner-zero estimate) and a same-state reverse-evaluation null control. It does NOT implement a physical passage, a dynamical opening, a stored material state, or a matched virgin/recovered rechallenge. Those require a stateful evolution and separate experimental design.

## Data and metric

Use authenticated v1 source points (SHA256 checked), parent output manifests v28–v36, and the same eligible 15,117 points. Use the v29 graph divisors and v35 geometry: normalized x=W/sw, y=Q/sq, z=alpha E/se; h is the normal stencil radius and r the Hessian stencil radius in grid units. Alpha is the inverse of the previous energy divisor multiplier. At fixed alpha the graph metric G=I+dz dz^T and its discrete Christoffel correction do not vary with area weight t. W is a discrete winding index; neither Q nor t is physical time. Only complete positive same-component derivative boxes are retained. The frontiers in this audit are derivative-support frontiers (all single-incidence square edges including holes); they are NOT identical to the v32 surface boundary or a physical boundary. No bridging gaps.

## Zero-locus and derivative

Let F_t=D J^t, D=|Omega|/A, J=A/A_chart. For raw covariant Hessian, whiten with Cholesky G=L L^T: a=L^-1 dF, Hwhite=L^-1 Hcov L^-T. Let u be the normalized minimum eigenvector of Hwhite, v its perpendicular, lambda_- < lambda_+. Then S=a.u. At fixed geometry, d_t F=F log J. Since discrete gradient, Hessian and Christoffel correction are linear in F, their t derivatives are calculated by applying the same operators to d_t F, rather than a finite difference in t. In the whitened frame:

    du/dt = v (v^T Hwhite_t u)/(lambda_- - lambda_+)
    S_t = a_t.u + a.(du/dt)

The derivative requires a simple minimum eigenvalue; near degeneracy it is not controlled by this formula. Reuse v36 nominal spectral thresholds, eigenline coherence, sign crossing and degeneracy guards. All square corners share a local sign gauge; do not infer a globally oriented eigenline. Sign changes in u change S, grad S, S_t together, leaving the normal velocity vector unchanged.

Interpolate the two crossed edges linearly. At the chord midpoint, evaluate the bilinear interpolation of S, S_t and the interpolated inverse metric, differentiate bilinear S in normalized chart coordinates, and compute V=-S_t G^-1 grad(S)/(grad(S)^T G^-1 grad(S)). Store midpoint residual: the chord midpoint is not necessarily a zero of the bilinear interpolant. This is a local approximate velocity, not an exact continuum normal velocity. Metric speed is abs(S_t)/sqrt(grad(S)^T G^-1 grad(S)). Raw W,Q velocity units per unit t follow by multiplying by the coordinate divisors. Do not equate any direction with a physical trajectory. Compare predicted and actual crossing displacement only on a common square edge at consecutive samples: for crossing fraction f=S_i/(S_i-S_j), differentiate analytically in t. Report first-order prediction error in normalized chart coordinates. This is a discrete same-edge check, not a feature identity or global transport proof.

Connect segments sharing a crossed edge, only for edges with two incident segments. Record component sizes and bounding boxes at each t; shared square overlap and one-cell axial adjacency to previous components are correspondence proxies. They may confuse close features, miss jumps and cannot certify births, deaths, splits, mergers, or a continuous front. A disappearance can be caused by migration, reaching support boundary, eligibility loss, or unresolved topology.

## Reversible clearance and reopening proxy

For locally aligned corner values r_i, define c=max(min r_i, -max r_i)/max_i |r_i|. Positive c means all corners have the same sign and no bracket; negative c means a strict bracket. It is dimensionless, not an opening width or energetic barrier. Archive cells previously containing a ridge that currently have the exclusive no-crossing status. Record elapsed t from sampled loss, c and the smallest positive local backward corner-zero estimate delta_t=min_{i:r_i/S_ti>0} r_i/S_ti. Missing estimate means no positive finite candidate. This is a first-order estimate to a single corner zero, not guaranteed reappearance of a ridge. Actual forward reappearance is recorded separately when a previously lost square again satisfies the full extractor. No assertion that the same feature returned.

For fixed energy and metric, evaluate three previously visited t values in reverse order and compare gauge-aligned S and full square statuses. Identical results are expected from this memoryless, deterministic field. A nonzero residual here is a numerical/implementation issue, not evidence of physical memory. The required future scar experiment must compare a recovered state to a virgin state under matched present conditions, with an actual state evolution, recovery/closure criterion and identical subsequent forcing; measure opening width, relaxation interval, reopening threshold and history dependence while controlling numerical drift and geometry. No physical scar is established by v37.

## Protocol and scope

Full nominal: alpha=1,1.375,2; h/r=1/1,1/2,2/1,2/2; t grid union of .01 and .025 spacings over [0,1] and .0025 in [.60,.75]. Parent v36 exact count comparisons wherever sampled values coincide. Finite controls: strongest and weakest exact v33 witnesses, +/-1e-8 and +/-1e-6, alpha=1, h/r=1/1 and 2/2, t=.60:.005:.75. Verify rational affine roots in 16 inherited cases for each signed energy perturbation, and original h1 boundary normals. h2 does not inherit the original boundary lock. Full server execution can produce sizable CSVs (hundreds of thousands or more rows); use an empty output directory and adequate memory/disk. Smoke: alpha=1,h1/r1, seven t samples .60:.025:.75, strongest +/-1e-6 only. `--baseline-only` omits witness replay. `--self-test` tests synthetic moving zero, gauge invariance and analytic eigenline derivative, plus inherited tests. Smoke is not full scan.

## Reproduction

Use Python 3.13 recommended, NumPy and pandas per requirements.txt. Parent paths can be directories or sendback ZIPs (unique anchor). All inherited source scripts v27–v36 and new v37 source included. Source manifest SHA256 includes documentation and smoke artifacts. Output manifest verifies generated outputs.

```bash
B=population_geometry_ridge_zero_locus_transport_oriented_extinction_front_v37_bundle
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
  --parent-v35 population_geometry_v35 \
  --parent-v36 population_geometry_v36 \
  --out-dir population_geometry_v37 2>&1 | tee population_geometry_v37.log
zip -qr "${B%_bundle}_sendback.zip" population_geometry_v37 population_geometry_v37.log "$B"
```

## Output guide

- `front_summary.csv`: counts and median velocity/attribution, per state; sample-to-sample loss/gain counts; no physical front speed inferred from counts.
- `zero_segments.csv`: square, chord midpoint, crossed edges, local velocity, field/eigenline terms and interpolation residual; edge IDs index the sorted derivative-node list for each configuration, valid only within that fixed support.
- `edge_prediction.csv`: analytic first-order vs measured displacement along shared edge in the same square, repeated comparisons (an edge can occur twice).
- `square_events.csv`: exclusive local status changes (not track events).
- `track_overlap.csv`: connected components at sampled t and overlap/adjacency to previous components; track IDs reset each sample.
- `reopening_probe.csv`: reversible no-crossing clearance, estimated backward corner-zero threshold and forward reappearance events. Null fields are not applicable.
- `reverse_controls.csv`: deterministic same-state return null controls.
- `parent_count_checks.csv`: exact extractor count reproduction at shared nominal samples.
- `root_replay.csv`, `boundary_replay.csv`: exact inherited root/beta and original boundary checks.
- `run_report.json`, `scientific_summary.json`, `SCIENTIFIC_REPORT.md`, `csv_dictionary.json`: scope, provenance, principal results, column semantics. Preflight results never substitute for full outputs. Output rows and source scripts are needed to reproduce detailed analyses.

Classification: `NUMERICAL_DIAGNOSTIC_ONLY`. No continuous manifold, global ridge topology, physical velocity, history dependence, solver admissibility or continuous threshold certificate. The 116-dimensional exact inherited joint kernel describes algebraic perturbations, not certified physical tangent directions. All comparisons are correlated samples, not independent trials.
