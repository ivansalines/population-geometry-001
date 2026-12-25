# Population Geometry v32 — Boundary Holonomy Flux & Interior Curvature Redistribution Audit

## Scope and reproducibility
Classification: NUMERICAL_DIAGNOSTIC_ONLY. Rebuilds the v31 cell complex on the authenticated eligible Converged component 4, branch 0, of the original v1 point table (15,117 points). Requires original v1 and v28, v29, v30, v31 output directories (or their sendback ZIPs); verifies parent output manifests and their genealogy plus the original point hash. No solver run and no physical time interpretation of Q. All scripts inherited from v27–v31 are included. Dependencies in requirements.txt; Python 3.13 recommended.

```bash
B=population_geometry_boundary_holonomy_flux_interior_curvature_redistribution_v32_bundle
unzip -q "$B.zip"
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash "$B/scripts/run_on_server.sh" \
  --parent-v1 population_geometry_v1 --parent-v28 population_geometry_v28 \
  --parent-v29 population_geometry_v29 --parent-v30 population_geometry_v30 \
  --parent-v31 population_geometry_v31 --out-dir population_geometry_v32 \
  2>&1 | tee population_geometry_v32.log
zip -qr "${B%_bundle}_sendback.zip" population_geometry_v32 population_geometry_v32.log "$B"
```

Output directory must be empty. `--self-test` runs synthetic tests only. `--matrix-only` skips finite witness replays. `--smoke` runs one locked witness at the largest amplitude; **not** a production run. The bundled preflight is a local smoke run, not the full server replay; its selected outputs and separate SHA256 manifest are provided.

## Geometry and constraints
Cells are oriented W then Q (counterclockwise in the W,Q chart); shared edges cancel exactly. Components use edge adjacency, not vertex adjacency; holes retain their oriented edges. B is the derivative of the sum of oriented boundary edge phases per connected component, evaluated independently from the cell-area differential H using spherical triangles with fixed north-pole reference. Also compare minimal normal rotation edge phases; equality is modulo 2 pi. The reference-dependent individual edge area contributions are not physical fluxes. The component sum includes all holes, not an independent holonomy for each separate boundary loop. R subtracts the mean component flux over its affected cells; this is a chosen Euclidean decomposition, not a physical projector. Unaffected cells are retained for baseline topology, not bridged across gaps.

L and P are the inherited exact rational root and full-profile constraints on 272 coordinates. G contains both restricted central-gradient rows at all potentially affected boundary nodes. Rank of G and joint ranks are exact. G=0 preserves every boundary normal exactly at finite amplitude, which is sufficient for component flux invariance and stronger than zero flux. B's numerical kernel only preserves flux to first order; rationalized witnesses there satisfy L exactly but need not satisfy B exactly. SVD rank thresholds reference the largest singular value of H on the same input space, with absolute floor 1e-15. Stacked scales test sensitivity, not physical independence. Replay all nine inherited affine roots and beta for every valid case, positive/negative amplitudes 1e-10, 1e-8, 1e-6. No certificate of solver admissibility.

## Directional curvature observation
User observation: curvature crosses increasing n/W and Q, rising slightly from below. Separate scalar strength from spatial contour orientation and energy elevation. Matched neighboring cell differences are computed separately for |holonomy| and |Gaussian curvature proxy| with no interpolation. At cells possessing both forward neighbors, normalized derivatives are dW and dQ (coordinate scales inherited from v29); gradient angle is atan2(dW,dQ). Local contour tangent points toward increasing Q, with angle atan2(-dQ sign(dW), |dW|), undefined if dW=0. Positive angle means upward toward increasing W on normalized (Q,W) chart. This is a local isoline approximation, not a tracked ridge, trajectory, or invariant under rescaling. Graph slopes are averaged normalized energy derivatives at four corners. Gaussian curvature is a finite-difference proxy. Distinguish this observation from signed curvature orientation and physical torsion. Report all three energy scales.

## Outputs
- exact_spaces, component_geometry, boundary_edges: exact constraint dimensions and topology.
- boundary_controls: direct transport/area/derivative consistency and nominal flux.
- rank_sweep, singular_values, operators.npz: H, B, R, edge derivative D (north-reference convention), basis matrices, component and cell indices.
- directional_trends, directional_cells, contour_summary: matched scalar increments and local normalized contour angle, energy slopes.
- exact_witnesses, root_replay, witness_flux_summary, witness_cell_response, witness_boundary_response: finite perturbations, exact boundary lock, component flux and interior redistribution.
- kappa postselection files copied unchanged; run_report.json and output_sha256.txt.

Synthetic selftest: saddle graph with a removed cell (hole), oriented boundary, independent edge transport, analytic derivative versus finite difference. Local smoke: original data, one strong exact-locked direction, 32 root replays. Full production replay remains for server.
