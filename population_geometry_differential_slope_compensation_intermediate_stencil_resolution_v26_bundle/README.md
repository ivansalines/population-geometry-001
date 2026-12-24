# Population Geometry v26 — Differential Slope Compensation & Intermediate Stencil Resolution Audit

## Scope
Rebuild unit-winding mixed curvature fields from archived v1 energy samples, with the original v3 arithmetic and full rectangular support. No new solver run. The 50 historical compositions in v18 (widths 4–8) are tested at all integer Q strides 1–8 and both three- and five-point methods. Five-point estimates use Richardson combination `(4*J_h-J_2h)/3`; the largest required energy radius is 16. The v3 arithmetic screen is inherited for collective crossings only, not a bound on solver/discretization error. Pair roots are nominal isolated sign crossings on contiguous piecewise affine segments; tangencies and zero intervals are not certified. No extrapolation across gaps. The common-support flag checks the floor/ceil samples of every collective and pair root in the intersection of all 16 configurations. It does not assert identical complete profile supports.

## Inputs and genealogy
`--parent-v1` accepts the extracted v1 output directory or `population_geometry_v1_full_sendback.zip`. `--parent-v2`, `--parent-v18`, `--parent-v25` accept output directories or sendback ZIPs. The retained v3 loader verifies v1 energy and component files against the v1 report, and v2 report and stencil fields against the v2 manifest, and checks their lineage. All v18 and v25 output manifest entries are verified. No v1 original per-winding CSVs are required: archived v1 energy values are used. Historic collective and pair roots, segment identifiers and support endpoints are replayed against v18; all 320 historic width-8 projected error vectors, normalized beta values and affine classifications are replayed against v25. The replay tolerance is 1e-7 Q (or dimensionless beta), with actual maxima exported. A failed replay aborts the audit. Original v3 and parent reference source is included.

## Definitions
For width 8 only, let `w=(-5,9,-5,1)`, `v=w/sqrt(132)`, `K0=v v^T`. Pair roles are ordered inner to outer. The same five projection variants as v25 are used. For a normalized variant let S be the diagonal centered secant slopes divided by their mean, and K=S K0 S^-1 (raw: S=I). This is a different intervention, not an invariant coordinate change of the raw projection. Set `a=K[:,2]/K[2,2]`, `b=K[2,:]` (one-based notation). Original effective slopes s0 use the collective root Q* and individual roots; `beta=b^T s0`. With `u_i=s0_i/(mean(s0)*S_ii)`, the three contrasts A=5(u2-u1), B=-4(u3-u2), C=u4-u3 obey `beta/mean(s0) = (9 S_22/132)(A+B+C)`. The cancellation index `1-|sum|/sum(abs)` is a diagnostic relative to this basis, not causal attribution. If all contrasts vanish it is undefined. Frozen root vector F uses the original effective slopes and projected forcing at Q*. Projected roots are independently found on the full nominal projected profile. The rank-one affine reconstruction is `e_aff=(beta/mean(s0))*m`, `m_i=a_i*(F_i-Q*)*mean(s0)/(s0_i-(K s0)_i)`. Its compatibility screen uses the actual local slope, forcing and path remainder, retrospectively; this is not blind prediction. The inherited criteria are slope defect <1e-8, forcing and path defects <1e-10 Q. Root direction uses the fixed algebraic v, not physical space. Adjacent integer steps are compared directly; no continuous zero crossing inferred. Widths 4–7 report pair-root spreads only; the four-role factorization is not generalized to those widths.

## Run
```
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash scripts/run_on_server.sh \
  --parent-v1 population_geometry_v1 --parent-v2 population_geometry_v2 \
  --parent-v18 population_geometry_v18 --parent-v25 population_geometry_v25 \
  --out-dir population_geometry_v26
```
Use absolute paths if needed. Output directory must be empty. `--self-test` runs analytic identity checks. Launcher verifies source and included preflight hashes before executing. The preflight uses actual archived v1/v2/v18/v25 sendbacks; the same calculation is run on the server. Dependencies listed in requirements.txt.

## Outputs
- `rebuilt_unit_fields.csv.gz`: every rebuilt unit-winding stencil value and inherited arithmetic screen.
- `windows.csv`, `pair_root_inventory.csv`, `width_summary.csv`: support, candidate counts, root positions, order and spread at all widths.
- `slope_compensation.csv`: per-variant contrast budget, beta, reconstructed mode, actual projected roots, affine defects, signed error components and historical replay errors.
- `adjacent_integer_scales.csv`, `center_stride_summary.csv`: integer-step comparisons and summaries.
- `historical_replay.csv`: collective and pair root checks.
- `kappa_postselection.csv`: unchanged v25 table; `kappa_new_postselection.csv`: same formulas evaluated after the new root selection, never used to select roots.
- `run_report.json`, `output_sha256.txt`: provenance, counts, replay tolerances and limitations.

Classification: NUMERICAL_DIAGNOSTIC_ONLY. No physical time, solver admissibility, independent samples, periodicity or universal scaling law claimed. The stencil scale is discrete and is not a dynamical coordinate.
