# Population Geometry v24 — Angular Contraction & Oriented Proportion Persistence Audit

Classification: `NUMERICAL_DIAGNOSTIC_ONLY`.

## Question
Does contraction of the root-correction triangle preserve its proportions, its orientation in the four-component pair-role space, both, or neither? Do not assume a preferred angle or periodicity. The 3–4–5 comparison is illustrative only.

## Inputs and run
Python 3 (tested with Python 3.13), NumPy, Pandas. The complete v22 and v23 output manifests are authenticated before use; each required file is read by its manifest entry, and the v23 parent v22 hash must match. Parent arguments may be output directories or sendback ZIPs. No new solver run is needed. The output directory must be empty.

```bash
cd /nfs-mount
B=population_geometry_angular_contraction_oriented_proportion_persistence_v24_bundle
unzip -q "$B.zip"
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 \
bash "$B/scripts/run_on_server.sh" \
  --parent-v22 population_geometry_v22 \
  --parent-v23 population_geometry_v23 \
  --out-dir population_geometry_v24 2>&1 | tee population_geometry_v24.log
zip -r "${B%_bundle}_sendback.zip" population_geometry_v24 population_geometry_v24.log "$B"
```

## Method
For each of 320 projection cases, reconstruct e=Q_actual-Q_frozen and t=Q_post-Q_frozen from the four pair-role coordinates. Replay the parent vectors, signs, norms and scalar alignment. With u=e/||e||, v=t/||t||, set g1=u.v and g2=||u-g1*v||. The oriented angle is atan2(g2,g1), the acute angle atan2(g2,abs(g1)). The unit-circle identity is screened; the orthogonal direction is normalized separately. The signed parallel direction is sign(g1)*v. Nonfinite, zero or undefined directions fail closed (no such cases in the current population).

The plane spanned by v and the unit orthogonal direction is a two-dimensional subspace of the pair-role coordinate space. Principal angles come from the singular values of the cross-Gram matrix between two orthonormal plane bases. These are unoriented plane comparisons. Signed vector angles use the numerically stable half-angle expression 2 atan2(||a-b||,||a+b||) for unit vectors. Verify the angular triangle inequality for the change in oriented angle. The error and commutator vectors are compared separately; identical acute angles do not imply identical planes or vector directions.

Matched comparisons: all 10 normalization pairs for each of 64 configurations; all six stride pairs for each center, method and variant; adjacent centers for each stride, method and variant; and three-point versus five-point at fixed center, stride and variant. No interpolation between centers. Comparison across centers identifies pair roles, not the same physical pair. The stride-2/stride-8 slice is separately exported for convenient inspection, not an independent experiment.

The parent one-step Newton estimate gives a second angle estimate without the projected target zero as an input; compare to the actual angular geometry and retain errors and knot counts. This reuses the parent numerical predictions and full projected profiles, not an independent solver prediction. The local/path error split is inherited. No claim of physical motion, physical angle, or solver admissibility. All coordinates and metric are those of raw Q pair-role space. Normalization variants alter the projection, not the comparison metric. The five variants and eight stencils are correlated. No statistical independence or periodicity is inferred.

## Outputs
- `oriented_proportions.csv`: 320 cases, signed and folded proportions, unit vectors, parent Newton comparison, local/path split and capacity.
- `matched_angular_geometry.csv`: all 1,560 matched comparisons; direction angles, principal angles, sign reversals, absolute norm ratios and shape distances.
- `center_angular_summary.csv`: center summaries (40 correlated cases each).
- `normalization_spans.csv`: range across five variants per fixed center, stride and method.
- `matched_comparison_summary.csv`: grouped comparison summaries.
- `stride2_stride8_geometry.csv`: explicit matched stride slice, including ambient direction and plane comparisons.
- `kappa_postselection.csv`: unchanged byte copy from v23.
- `run_report.json`, `output_sha256.txt`: parent provenance, checks, limitations and output manifest.

The included preflight was run against real server sendbacks. Self-tests include a 3–4–5 triangle, sign reflection, distinct planes with identical proportions, and stable vector angles. The script and all preflight artifacts are covered by `SOURCE_SHA256.txt`.
