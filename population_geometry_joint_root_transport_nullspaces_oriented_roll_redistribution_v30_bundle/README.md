# Population Geometry v30 — Joint Root–Transport Nullspaces & Oriented Roll Redistribution Audit

Classification: `NUMERICAL_DIAGNOSTIC_ONLY`.

## Run
Python 3.10+; NumPy and pandas. Run in the population workspace with v1, v28, v29 output directories (or their sendback ZIPs). No solver execution needed. The output directory must be empty. `--self-test`, `--structure-only` and `--matrix-only` are optional preflight stages; the last computes actual authenticated matrices but skips nonlinear witness replay. Use a separate output directory for each preflight.

```bash
B=population_geometry_joint_root_transport_nullspaces_oriented_roll_redistribution_v30_bundle
unzip -q "$B.zip"
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash "$B/scripts/run_on_server.sh" \
 --parent-v1 population_geometry_v1 --parent-v28 population_geometry_v28 \
 --parent-v29 population_geometry_v29 --out-dir population_geometry_v30 \
 2>&1 | tee population_geometry_v30.log
zip -qr "${B%_bundle}_sendback.zip" population_geometry_v30 population_geometry_v30.log "$B"
```

## Genealogy and design
All v28 and v29 output manifest entries are verified, the v29 parent manifest must match v28, and the original v1 point archive must match the archived SHA256. The v27, v28 and v29 reference scripts are retained unmodified. The source manifest covers all executable sources, requirements, README and retained preflight outputs. The filtered population is the same 15,117 eligible Converged points, component 4, branch 0. No gaps are bridged. The perturbation coordinates are the 272 inherited numerator support energies. Kappa tables are copied unchanged.

P preserves all raw affine profiles. L preserves only the nine actual affine roots in each of 16 cases. For an exact nominal root r in a cell c, the linear row is y+(r-c)s. The projected rows use the inherited raw projector I-ww^T/132. Exact rational elimination computes rank and nesting, including the distinction between root-only and profile constraints. Preservation is finite and exact when slopes remain nonzero and the inherited cell remains valid. The exact replay also checks the inherited frozen roots/cell conditions; any invalid configuration is reported rather than silently discarded. The eight extra root-only directions are a Euclidean orthogonal complement to the profile kernel, not new physical state variables.

## Transport operator and endpoint separation
At fixed W, the tangent is proportional to (0,a,b), with a=1/sq and b=central_Q(E)/se. The transverse graph derivative is (1/sw,0,c), c=central_W(E)/se. In the oriented frame (e_W,t cross e_W), its projected posture angle is alpha=atan(-sw*c*a/hypot(a,b)). Minimal tangent rotation preserves e_W, so the signed roll is the wrapped difference of consecutive alpha. Analytic differentiation gives T= D roll on all affected edges. The formula is checked against the actual v29 archived rolls and against the independent minimal-rotation implementation. The full affected support is reconstructed from the original eligible edges and perturbation stencil. All contiguous components of the complete edge set are retained in the endpoint partition, including unaffected edges as zeros. B sums T within each component; R subtracts the component mean. Compressed zero-edge tails preserve the full residual Gram matrix exactly up to floating arithmetic. Thus T^T T = R^T R + B_scaled^T B_scaled, where B_scaled divides each sum by sqrt(component length). B is also checked against the endpoint-alpha derivative. Endpoint gradient and full local frame gradient rows are rational structural controls. A zero endpoint row support proves exact endpoint conservation on the chosen coordinate support, independent of P. Full frame-gradient conservation is sufficient but stronger than roll conservation.

For each of three energy scale denominators (0.5x,1x,2x) and their stacked operators, compute SVD on orthonormal Euclidean bases of ker(P) and ker(L). Sweep relative thresholds 1e-6 to 1e-12 referenced to the largest roll singular value with absolute floor 1e-15. Endpoint and redistribution ranks use the same reference. Compute roll rank inside the numerical endpoint-null space. Record smallest retained/largest discarded singular values of constraint matrices; if root-only basis is not numerically resolved, report and skip it rather than invent a rank. The independent forward elementary mixed W,Q difference operator uses only complete cells, and its restricted ranks are exact. No physical metric or solver admissibility is inferred.

## Witnesses and nonlinear checks
Select strongest and weakest roll directions, an endpoint-null roll-active direction, and a near-null direction if one exists. Select a root-only profile-active witness in the additional orthogonal complement. Exact rationalization of free coordinates and pivot back-substitution enforce the selected exact constraints; the Euclidean stratum alignment is approximate. Include exact endpoint-frame-fixed and (if it exists) full-frame-silent witnesses. Replay the historical v29 profile-null witness. Two-sided energy amplitudes 1e-10, 1e-8, 1e-6 are new choices, not physical perturbation bounds. For each witness and amplitude replay all 16 cases, check all nine roots exactly, report beta, valid/invalid cell, finite-difference roll vs analytic derivative, signed edge redistribution, endpoint totals, even response and mixed differences. Near-null responses are not interpreted below the numerical floor.

## Output files
- `structural_report.json`, `constraint_bases.csv`, `rank_sweep.csv`, `singular_values.csv`, `mixed_geometry_rank.csv`: exact structure and numerical response spectra.
- `component_endpoint_geometry.csv`, `parent_roll_reproduction.csv`: support, telescoping and independent reference checks.
- `operators.npz`: coordinate order, local edge order, mixed cell order, P/L/D/M, three T/B/R matrices and orthonormal constraint kernels. B rows follow `component_endpoint_geometry.csv` within each scale. R rows are local edge rows followed by one compressed tail per component. Scale index 0/1/2 = 0.5/1/2.
- `exact_witnesses.csv`, `root_replay.csv`, `witness_transport_summary.csv`, `witness_edge_response.csv`: rational witnesses and full signed finite replay.
- `kappa_postselection.csv`, `kappa_new_postselection.csv`, `run_report.json`, `output_sha256.txt`: unchanged kappa references and run provenance.

## Local preflight
Authenticated real matrix-only preflight; see retained preflight log and tables. Exact ranks P=96, L=88, P+all local frame gradients=272. All endpoint gradient rows vanish on the support. All three individual roll operators and stacked operator have full numerical column rank on both kernels across the threshold sweep. Independent mixed differences have full exact restricted rank on both kernels. These are first-order numerical findings on a finite population, not a global uniqueness theorem or physical torsion. Full nonlinear signed witness replay is delegated to the server.
