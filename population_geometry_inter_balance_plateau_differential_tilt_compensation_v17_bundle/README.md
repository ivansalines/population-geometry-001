# Population Geometry v17 — Inter-Balance Plateau & Differential Tilt Compensation Audit

Classification: NUMERICAL_DIAGNOSTIC_ONLY. No new solver integrations.

## Method
Authenticate every output entry of parents v8, v13 and v16 and verify their shared genealogy. Preserve every one of the 1,155 closed v16 lobes, including rejected rows with explicit status. Select exactly one isolated sign-changing P=L+R zero per pair, separated by more than 1e-8 Q, both present in the eligible v16 cusp table. Reconstruct the parent profile from v13 active subcells and calculate analytic slopes directly from the v8 primitive sample differences. In each inter-balance subcell check opposed halves, common orientation, coherent magnitude order, overlap identity at quarter points, gap derivative consistency, growth of the earlier absolute residual and shrinkage of the later one. Require derivative replay relative to the maximum absolute lobe slope within 1e-7. The result is conditional on nominal piecewise affine interpolation and those eligibility checks, not a physical or interval-arithmetic certificate.

For q1<q2 let G=abs(abs(D_j)-abs(D_i)), D=R-L, and w1,w2 be the magnitudes of the derivatives of the earlier and later residuals. Twice the internal slope equals R=G'-w1+w2. Width-weighted local compensation is 1-integral(abs(R))/integral(abs(G')+w1+w2); net compensation replaces the numerator by abs(integral(R)). The difference distinguishes pointwise cancellation from cancellation across subcells. Zero denominators are missing. Endpoint height difference is reconstructed by integrating R/2. Hypothetical endpoint-tie additive tilt equals minus the mean internal slope; it is not a full profile or solver perturbation, and does not guarantee a maximum or flat interior for mixed profiles. Relative slopes use the larger absolute adjacent exterior slope (floor 1e-30). The screened monotonic classes use 1e-8 times the maximum absolute lobe slope; FLAT_SCREENED does not assert exact flatness. Near-peak widths use exact affine superlevel measure at 99.9% and 99% of maximum height, not uncertainty. Peak hull uses tied knots within 1e-10 relative height, not necessarily a connected maximum set. Q50 is replayed by exact affine area integration and bisection. Matched families inherit v16 correspondence, with all-eight eligibility separately flagged. Qpeak is the inherited single exported peak representative, sensitive to ties. Hull overlap length zero does not distinguish point intersection from disjoint sets. No extrapolation, no physical time, density, curvature or stability inference. Stencils and overlapping compositions are correlated, and repeated pairs can represent identical primitives. Kappa is copied byte-for-byte, postselection only.

## Execution
From the directory containing the parent outputs (directories or original sendback ZIPs):

```bash
B=population_geometry_inter_balance_plateau_differential_tilt_compensation_v17_bundle
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 \
 bash "$B/scripts/run_on_server.sh" \
 --parent-v8 population_geometry_v8 --parent-v13 population_geometry_v13 \
 --parent-v16 population_geometry_v16 --out-dir population_geometry_v17 \
 2>&1 | tee population_geometry_v17.log
```

Output directory must be empty. `--self-test` runs synthetic tests only. The local preflight is a complete replay of the archived server outputs, with no new solver data. Source and preflight manifest is verified by launcher; each run writes its own output manifest. `parent_reference.py` and `primitive_reference_v15.py` are the actual imported implementations, included for executable genealogy. Original inputs remain in authenticated parent outputs.

## Outputs
- `inter_balance_lobes.csv`: all parent lobes, eligibility, ordered balance locations, local/net compensation, slope and height ranges, near-peak measures, median and peak hull.
- `tilt_subcells.csv.gz`: per-cell primitive derivative budget and observed slope.
- `matched_tilt_persistence.csv`: all 125 inherited families, eligible count, monotone reversal, peak endpoint selection and Q50/peak ranges.
- `center_tilt_summary.csv`: coverage and medians by center, eligible subset only.
- `kappa_postselection.csv`, `run_report.json`, `output_sha256.txt`.

## Sendback
```bash
zip -r "${B%_bundle}_sendback.zip" population_geometry_v17 population_geometry_v17.log "$B"
```
