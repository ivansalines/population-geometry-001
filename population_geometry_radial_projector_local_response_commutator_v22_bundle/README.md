# Population Geometry v22 — Radial Projector & Local Response Commutator Audit

Classification: NUMERICAL_DIAGNOSTIC_ONLY.

## Purpose
Distinguish spectral capacity from the realized action of a rank-one radial residual projector and a diagonal local response. Audit the signed coupling, orientation, anchor dependence, slope estimation, and finite projection root replay. All data are inherited nominal piecewise-affine parameter-space primitives, not physical trajectories.

## Reproduction
From the working directory containing the parent outputs (or their sendback ZIP archives):

```bash
B=population_geometry_radial_projector_local_response_commutator_v22_bundle
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash "$B/scripts/run_on_server.sh" \
 --parent-v8 population_geometry_v8 --parent-v18 population_geometry_v18 \
 --parent-v21 population_geometry_v21 --out-dir population_geometry_v22 \
 2>&1 | tee population_geometry_v22.log
zip -r "${B%_bundle}_sendback.zip" population_geometry_v22 population_geometry_v22.log "$B"
```
Output directory must be empty. Parent directory and ZIP input forms are both supported. All parent manifest entries are verified and the direct v8/v18 ancestry of v21 is checked. `--self-test` runs synthetic tests only. Preflight uses the real parent sendbacks; no original solver rerun is necessary.

## Definitions and tests
`w=(-5,9,-5,1)`, `v=w/||w||`, `K=vv^T`, `Pi=I-K`. For effective slopes `s_i=P_i(A)/(A-Q_i)`, `B=diag(mean(s)/s_i)`; then `u=Q-A=-B P(A)/mean(s)`. Centered differences with half-width 1,2,4,8 Q are tested separately, without fitting the known individual roots (mean/median anchors nevertheless use roots). Five anchors: collective, mean, median, collective minus/plus 2 Q. Reference mean is arithmetic. Changing reference scalar rescales B and its norm, but cancels exactly in the dimensional action C P / reference_slope, provided the reference is nonzero.

`C=KB-BK=v b^T-b v^T`, `b=Pi B v`; spectral capacity `||b||`. Into-residual action `K B Pi P / mean(s)` and back-to-radial action `Pi B K P / mean(s)` are orthogonal; their difference is `C P / mean(s)`. The signed contribution to the root residual D from the former is `-w^T into`, replaying v21 response. Utilization is `||C P||/(||C|| ||P||)`. Plane angle is unsigned (principal angle between b lines; v is common), signed cosine retained. Rank screen max(1e-14,1e-10*capacity). Frobenius or squared vector norms are algebraic, not physical energies.

Projection replay: `S=diag(scale/mean(scale))` for raw or centered slope normalization, `Ks=S K S^-1`. Same numerical Euclidean K in normalized coordinates corresponds to a different raw-coordinate projector; `Cs=[Ks,B]=S C S^-1`. Norm in the transported metric `||S^-1 Cs S||_2` equals original spectral capacity. This is a similarity identity, not proof of invariance of an intervention. Compare actual roots of `(I-Ks)P(Q)` against frozen-response `x+B Ks P(A)/mean(s)` and post-projection `x-Ks(x-A)`. Their difference is `-Cs P(A)/mean(s)`. This is exact only for the frozen-response comparison; actual zero relocation is independently replayed against v21. The post-projected vector is an algebraic comparator, not the roots of a modified primitive. All reported errors are numerical, not solver uncertainty.

Profile action: fix the collective-anchor response and integrate squared action exactly over the original root envelope using affine knots. The norm fractions measure into/back channel action; no physical time or physical energy is implied.

## Outputs
- `commutator_action.csv`: capacity, realized action, orthogonal components, utilization, rank, slopes and plane orientation.
- `commutator_matrices.csv`: full B and C matrices and action vector for each anchor/response.
- `projection_root_replay.csv`: original/projected roots, frozen and post-projected estimates, errors and commutator difference.
- `projection_order_budget.csv`: norm budgets and full raw-coordinate projector and commutator per normalization.
- `profile_action.csv`: integrated RMS action and channel fractions.
- `commutator_summary.csv`, `projection_order_summary.csv`: grouped medians.
- `run_report.json`, `output_sha256.txt`, unchanged `kappa_postselection.csv`.

## Limitations
Width 8 only, 64 inherited root-bearing windows, correlated stencils and windows. Isolated sign crossings do not exclude tangencies or zero intervals. Effective slopes are truth-conditioned; centered slopes are local diagnostics on inherited support. Frozen response is not a nonlinear root prediction. Projection is not demonstrated solver-admissible. No causal inference or extrapolation. Kappa remains postselection only. Full source and local preflight are included.
