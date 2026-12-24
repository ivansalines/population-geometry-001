# Population Geometry v25 — Signed Radial Persistence & Intermediate Scale Cancellation Audit

Classification: `NUMERICAL_DIAGNOSTIC_ONLY`.

## Purpose
Distinguish a signed radial inversion from a contraction of the entire correction vector. Audit the fixed direction `v=(-5,9,-5,1)/sqrt(132)` in ordered four-pair roles, using the authenticated v22, v23 and v24 width-eight outputs. No new solver run, physical time, or intermediate stencil is inferred. All 320 inherited variants are retained; kappa is copied byte-for-byte, postselection only.

## Methods
- `e=actual-frozen`, `t=post-frozen`; `r=v.T@e`, `ec=(I-vv.T)@e`. Verify vector replay, orthogonality and norm budget. Compare all six stride pairs in each center/method/variant. Report signed sequences and the h4 minimum test against h2 and h8, not a continuous minimum.
- Frozen displacement `f=F-x` has equivalent forcing `g0=s0*f`, where `s0` is the collective effective secant. Local Newton displacement is `g/s`, with `g=-projected_value_original`, `s=projected_slope_original`. Symmetric exact split of `g/s-g0/s0`: `A=(g-g0)*(1/s+1/s0)/2`, `B=(g+g0)*(1/s-1/s0)/2`. Add inherited path remainder to obtain e. These attribution choices are not causal. Signed radial and complementary cancellation indices are `1-norm(sum)/sum(norm(terms))` (absolute value for scalar); tiny negative roundoff is retained. Shift cancellation separately compares actual and frozen displacements.
- Rank-one affine surrogate: factor inherited projector `K=a b^T` using pivot K22, `a=K[:,1]/K[1,1]`, `b=K[1,:]` (zero-based array indexing). Let `beta=b@s0`, `sbar=mean(s0)`. If original profiles are affine with slopes s0 over the relevant region, projected slope is `sp=s0-K@s0`, projected forcing difference is `(x-Qstar)*(K@s0)`, and `e_aff=(beta/sbar)*m`, `m=a*(F-Qstar)*sbar/sp`. This prediction uses inherited original equilibria, frozen estimate, anchor, projector and slopes, not projected roots. Audit compatibility with actual local slope, forcing and path data (relative slope defect <1e-8, forcing defect in Q <1e-10, path norm <1e-10). This is a diagnostic screen, not proof of global affine behavior. Compare every prediction including incompatible cases. Mode units Q, beta/sbar dimensionless; factor gauge fixed by K22. No causal inference.
- Chord minimum and radial-zero residual refer ONLY to the straight segment in vector space connecting two observed discrete errors; not to a real stencil continuation. No physical crossing inferred. A radial sign flip need not cancel the full vector.
- Direction holdout: exclude one stride, average the three sign-folded unit directions from other strides and compare with the observed sign-folded held direction. The held sign is used only for evaluation; no sign or amplitude is predicted. Correlated stencils/normalizations; not independent validation.

## Outputs
`signed_radial_geometry.csv` (vector and scalar budgets), `local_response_component_budget.csv` (each primitive), `matched_scale_geometry.csv` (all stride comparisons including chord diagnostics), `scale_cancellation_triplets.csv` (sign sequences/minima), `radial_direction_holdout.csv`, `center_stride_summary.csv`, `center_radial_summary.csv`, `scale_comparison_summary.csv`, `holdout_summary.csv`, `affine_rank_one_factorization.csv`, `affine_factor_summary.csv`, `kappa_postselection.csv`, `run_report.json`, `output_sha256.txt`. The `preflight` directory contains the full real-data run and log. `requirements.txt` lists dependencies.

## Execute
From the parent output directory, after extracting this archive:

```bash
B=population_geometry_signed_radial_persistence_intermediate_scale_cancellation_v25_bundle
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash "$B/scripts/run_on_server.sh" \
  --parent-v22 population_geometry_v22 --parent-v23 population_geometry_v23 \
  --parent-v24 population_geometry_v24 --out-dir population_geometry_v25 \
  2>&1 | tee population_geometry_v25.log
zip -r "${B%_bundle}_sendback.zip" population_geometry_v25 population_geometry_v25.log "$B"
```

Parent arguments also accept sendback ZIPs. Output directory must be empty. Launcher verifies source manifest, then runs the self-test and audit. All authenticated parent output hashes are checked, and parent manifest links are cross-checked. No external packages beyond NumPy/Pandas. No special angle, ratio or kappa is privileged.
