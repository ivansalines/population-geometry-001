# Population Geometry v36 — Covariant Gradient Competition & Ridge Extinction Attribution Audit

## Research question and genealogy

V29–v32 separated local affine root preservation from graph-frame roll, normal-connection holonomy, and boundary flux. V33–v34 extracted directional and covariant height-ridge candidates; v35 compared absolute cell holonomy, intrinsic mean density D=|Omega|/A, and a discrete Gaussian curvature proxy. V35 found strong agreement between D and the Gaussian proxy, but markedly different ridge catalogues for integrated holonomy. Its chart-gradient cross term changed sign as the graph height multiplier alpha increased. A fixed-graph area-weight homotopy also exhibited marked contraction at alpha=1 and initial expansion at alpha=2. This audit asks whether the competition survives a covariant contraction, and which local ridge extraction conditions change along the area-weight homotopy. The motivating observation was: “Le curvature attraversano n e Q dal piccolo al grande e dal basso lievemente verso l’alto.” No universal ridge orientation or physical motion is presumed.

## Data, metric and normalization

Authenticate every output manifest from v28 through v35, check inherited parent manifest links and v1 source SHA256. Use the same 15,117 points (Converged, component 4, branch 0, eligible) and the inherited v29 graph divisors sw,sq,se. Coordinates are x=W/sw, y=Q/sq, z=alpha*E/se; alpha is the reciprocal of the old energy divisor factor. W is a discrete winding index; Q and alpha are not time. For the graph metric G=I+dz dz^T, use the inverse metric on covectors. Reuse v35 midpoint area and normal connection; J=A/chart_area; D=abs(Omega)/A. These are geometric proxies, not independent physical observations. Complete same-component derivative boxes only; no bridge across missing nodes. Positive density, area and absolute holonomy required throughout each derivative stencil.

For u=d log D, v=d log J=d log A, compare chart cosine and metric cosine. The latter is the sum of u^T G^-1 v divided by the product of the square roots of the summed squared metric norms. Every node has equal weight; this is not an intrinsic area integral. Report local negative cross-term fraction and median local cosine separately. Cholesky whitening (G=L L^T, covector L^-1 u) gives Euclidean components in an orthonormal frame. Local maps at alpha=1,1.375,2 retain raw lower-left cell keys W,Q (cell centers are W+0.5,Q+0.5). No assumption that the aggregated sign change is simultaneous or invariant under a change of sampling measure.

## Hessian attribution and the log/raw distinction

At fixed alpha set F_t=D J^t, 0<=t<=1. Compute covariant Hessian H(f)=D²f-Gamma(df), with graph Christoffel correction Gamma^k_ij=(G^-1 dz)^k Z_ij. The log Hessian obeys H(log F_t)=H(log D)+t H(log J). BUT the height-ridge rule is not generally invariant under taking a logarithm, since the raw Hessian obeys H(F_t)/F_t=H(log F_t)+dlog F_t tensor dlog F_t. In the whitened orthonormal basis the three terms are B, t C, and b b^T, b=u+t v. Compute raw finite-difference gradient and covariant Hessian independently; compare with the reconstructed expression and measure the chain-rule discrepancy. Finite differences do not obey an exact chain rule. Evaluate three Rayleigh contributions along the **direct raw-Hessian minimum eigenline**, not along independently chosen eigenvectors; record the remaining residual. Compare direct raw, log-only and reconstructed extraction counts, and eigenline angle (unsigned principal angle, not signed physical rotation).

## Local extraction and attribution

Reuse v34 ridge condition df(v_min)=0, negative minimum eigenvalue and relative eigengap. In each complete square evaluate the same corner eligibility, sign-alignment of the embedded eigenline, zero ambiguity and two-edge crossing test. Reproduce the final tangent-degeneracy guard. Exclusive status priority: nonnegative minimum eigenvalue at any corner; weak negative eigenvalue below strength threshold; small gap; incoherent line field; ambiguous near-zero directional derivative; no sign crossing; multiple crossings; degenerate tangent; otherwise ridge. Nominal thresholds: strength=1e-6 times the 95th percentile spectral magnitude, gap=1e-3 times local spectral magnitude (with reference floor). Relaxed: 1e-8/1e-5; strict: 1e-4/1e-2. These vary both thresholds together; not an independent single-threshold attribution. Record corner minimum concavity and gap margins, minimum eigenline coherence, sign crossing count and eigenline step angle on transitions. Cross-check direct classification against inherited v34 extractor at t=0,1 (also t=.675 in smoke). **A lost square may mean a ridge moved to an adjacent square; no-crossing is not proof of global extinction.** Priority labels are procedural, not mutually exclusive physical mechanisms. The audit does not track entire features or certify topology.

## Protocol

Nominal alpha: original 13 samples .5:.125:2 plus .025 spacing in [1.25,1.5] and .05 spacing in [1.5,2] to resolve both chart and possible later metric sign changes. All four (normal stencil h, Hessian radius r) combinations. Dense t grid 0:.025:1 at alpha=.5,1,2 and [1.25,1.5]; endpoints at other alphas. The nominal local event table records transitions whenever a square changes between ridge and non-ridge. Selected finite replay: six exact v33 witnesses, ±1e-8 and ±1e-6, alpha=1,2, h=r=1,2, t=0,.5,.625,.75,1. Check 16 inherited affine cases each (384 exact root replays total); verify original h1 boundary normals. h2 has different boundary. Smoke: alpha=1,1.375,2, h=r=1, seven t samples; strongest witness only ±1e-6 at alpha=1 (32 root replays). `--baseline-only` omits witness replay. `--self-test` is synthetic only. No full server execution is claimed by bundled preflight.

## Reproduction

Use Python 3.13 recommended, NumPy/pandas per requirements.txt. All source scripts v27–v36 included. Parents can be directories or sendback ZIPs (unique anchor). The output directory must be empty. From your server working directory:

```bash
B=population_geometry_covariant_gradient_competition_ridge_extinction_attribution_v36_bundle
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
  --out-dir population_geometry_v36 2>&1 | tee population_geometry_v36.log
zip -qr "${B%_bundle}_sendback.zip" population_geometry_v36 population_geometry_v36.log "$B"
```

## Output guide

- `competition_summary.csv`: chart versus metric cross-term, local negative fraction, RMS norms and log-product residuals.
- `local_competition.csv`: spatial maps of the local metric cross term at anchor alphas.
- `ridge_attribution.csv`: full square status counts, threshold and raw/log controls, chain residual, Rayleigh contributions, step changes.
- `square_transitions.csv`: nominal local loss/gain coordinates, endpoint margins and contributions; no feature identity asserted.
- `extractor_checks.csv`: equality of direct classified segment counts with inherited v34 extraction at control points.
- `root_replay.csv`, `boundary_replay.csv`, `exact_witnesses.csv`: rational root replay, boundary normal control and exact perturbative coordinates.
- `scientific_summary.json`: numerical summary plus grouped square transitions, parameters and limitations. `SCIENTIFIC_REPORT.md`: human-readable interpretation tables. `csv_dictionary.json`: every column, conventions, units and keys. `run_report.json`: execution provenance. `output_sha256.txt`: generated results integrity; `SOURCE_SHA256.txt`: source and smoke integrity.

Classification: `NUMERICAL_DIAGNOSTIC_ONLY`. The 116-dimensional exact algebraic joint kernel is inherited, not a physical admissible tangent space. No certification of continuum convergence, topology, true extinction, solver accessibility or a continuous critical alpha/t. Alpha modifies the induced graph metric; t modifies the observable on a fixed metric. These are not physical time evolutions. Repeated comparisons are not independent statistical samples.
